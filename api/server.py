#!/usr/bin/env python3
"""Asynchronous job API around NVIDIA ArtiFixer, for HPE MLIS custom packaged models.

Each job runs ArtiFixer's two documented steps in a background worker:
  1. python -m data_processing.prepare_colmap_artifixer_inputs   (3DGRUT, renders, captions)
  2. python -m model_eval.run_inference                         (the diffusion model)

All state lives on the PVC under <data-root>/jobs/<id>/ (job.json, job.log, prep/, output/),
so jobs survive pod restarts. One worker per data root, guarded by a file lock, runs one job
at a time.

Endpoints:
  PUT    /scenes/{name}            upload a COLMAP scene as .tar/.tar.gz/.zip (small scenes)
  GET    /scenes                   list uploaded scenes
  POST   /jobs                     submit a job -> 202 {"id": ...}
  GET    /jobs                     list jobs, newest first
  GET    /jobs/{id}                status, error, outputs
  GET    /jobs/{id}/log            tail of the job's log
  GET    /jobs/{id}/files          list output files
  GET    /jobs/{id}/files/{path}   download one output file
  DELETE /jobs/{id}                cancel a queued/running job, or delete a finished one
  GET    /healthz, /metrics
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import zipfile
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest
from prometheus_client.core import GaugeMetricFamily
from pydantic import BaseModel, Field

log = logging.getLogger("artifixer-api")

PROFILES = {
    # Distilled Wan 1.3B settings from ArtiFixer's docs/inference.md.
    "1.3b": {
        "model_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "inference_args": [
            "--inference_pipeline", "kv_cache", "--num_inference_steps", "4",
            "--frames_per_block", "7", "--local_attn_size", "21", "--sink_size", "7",
            "--camera_pose_alignment", "mean",
        ],
        "num_views": None,  # ArtiFixer's default: up to 12 reference views
    },
    # Wan 14B on one 80 GB GPU: 6 reference views (~79 GB at 960x544) instead of 12 (~89 GB).
    "14b": {
        "model_id": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "inference_args": ["--camera_pose_alignment", "mean", "--vae_tiling"],
        "num_views": 6,
    },
}

STATES = ("queued", "preparing", "inferring", "succeeded", "failed", "cancelled")
ACTIVE = {"queued", "preparing", "inferring"}
RUNNING = {"preparing", "inferring"}
JOB_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
STOPPED, CANCELLED = "stopped", "cancelled"  # Worker._exec results other than an exit code


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=sorted(PROFILES), default=env("ARTIFIXER_PROFILE", "1.3b"))
    p.add_argument("--data-root", type=Path, default=env("ARTIFIXER_DATA_ROOT", "/data"),
                   help="PVC mount holding checkpoints, the HF cache, scenes and jobs (must be writable)")
    p.add_argument("--repo-dir", type=Path, default=env("ARTIFIXER_REPO_DIR", "/workspace/artifixer"))
    p.add_argument("--checkpoint", type=Path, default=env("ARTIFIXER_CHECKPOINT"),
                   help="default: <data-root>/artifixer-checkpoints/artifixer-<profile>.pt")
    p.add_argument("--model-id", default=env("ARTIFIXER_MODEL_ID"), help="default: the profile's Wan base model")
    p.add_argument("--captioner", default=env("ARTIFIXER_CAPTIONER", "Qwen/Qwen3-VL-4B-Instruct"),
                   help="ArtiFixer's own default, Qwen3-VL-30B-A3B, needs ~60 GB of GPU memory")
    p.add_argument("--max-attempts", type=int, default=2, help="runs per job when the pod dies mid-job")
    p.add_argument("--max-upload-gb", type=float, default=20)
    p.add_argument("--port", type=int, default=int(env("PORT", "8080")))
    args = p.parse_args(argv)
    args.data_root = args.data_root.resolve()
    args.checkpoint = args.checkpoint or args.data_root / "artifixer-checkpoints" / f"artifixer-{args.profile}.pt"
    args.model_id = args.model_id or PROFILES[args.profile]["model_id"]
    return args


# --------------------------------------------------------------------------- helpers


def under(root: Path, rel: str) -> Path:
    """Resolve a client-supplied path and refuse anything outside root."""
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(400, f"path must stay inside the data root: {rel}")
    return path


def colmap_problem(scene: Path) -> str | None:
    """Check the layout prepare_colmap_artifixer_inputs accepts; return what is wrong, if anything."""
    if not scene.is_dir():
        return "not a directory"
    if not any((scene / s).is_dir() for s in ("sparse/0", "colmap/sparse/0")):
        return "missing sparse/0/ (or colmap/sparse/0/) with cameras.bin, images.bin, points3D.bin"
    if not ((scene / "images").is_dir() or any(p.is_dir() and p.name.startswith("images_") for p in scene.iterdir())):
        return "missing images/ (or a single images_<factor>/)"
    return None


def install_scene(archive: Path, dest: Path) -> None:
    """Unpack a .tar/.tar.gz/.zip of a COLMAP scene folder into dest, replacing it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}.{secrets.token_hex(4)}"
    try:
        if tarfile.is_tarfile(archive):
            with tarfile.open(archive) as tar:
                tar.extractall(staging, filter="data")  # refuses absolute paths, "..", devices
        elif zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(staging)  # zipfile drops absolute paths and ".."
        else:
            raise HTTPException(415, "send the COLMAP scene folder as .tar, .tar.gz or .zip")
        entries = [p for p in staging.iterdir() if not p.name.startswith(".") and p.name != "__MACOSX"]
        root = entries[0] if len(entries) == 1 and entries[0].is_dir() else staging
        if problem := colmap_problem(root):
            raise HTTPException(422, f"archive is not a COLMAP scene: {problem}")
        if dest.exists():
            shutil.rmtree(dest)
        root.rename(dest)
    except (tarfile.TarError, zipfile.BadZipFile) as e:
        raise HTTPException(400, f"could not unpack the archive: {e}") from e
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def collect_outputs(out: Path) -> dict:
    files = [p for p in out.rglob("*") if p.is_file()] if out.exists() else []
    return {
        "videos": sorted(str(p.relative_to(out)) for p in files if p.suffix == ".mp4"),
        "png_frames": sum(p.suffix == ".png" for p in files),
    }


# --------------------------------------------------------------------------- job store


class Store:
    """Job records as JSON files on the PVC, so every pod and every restart sees the same state."""

    def __init__(self, data_root: Path):
        self.root = data_root / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)

    def dir(self, job_id: str) -> Path:
        return self.root / job_id

    def load(self, job_id: str) -> dict | None:
        if not JOB_ID_RE.match(job_id):
            return None
        try:
            return json.loads((self.dir(job_id) / "job.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def save(self, job: dict) -> None:
        job["updated_at"] = now()
        path = self.dir(job["id"]) / "job.json"
        tmp = path.with_name(f".job.{secrets.token_hex(4)}.tmp")
        tmp.write_text(json.dumps(job, indent=2))
        os.replace(tmp, path)  # atomic: readers see the old or the new record, never half of one

    def all(self) -> list[dict]:
        """All jobs, oldest first (ids start with a UTC timestamp)."""
        jobs = (self.load(p.name) for p in self.root.iterdir() if p.is_dir())
        return sorted((j for j in jobs if j), key=lambda j: j["id"])

    def cancel_requested(self, job_id: str) -> bool:
        # A marker file rather than a field in job.json, so the API never races the worker's writes.
        return (self.dir(job_id) / "cancel").exists()


class JobMetrics:
    """Prometheus gauge of jobs by status, read from the PVC on each scrape."""

    def __init__(self, store: Store):
        self.store = store

    def collect(self):
        counts = Counter(j["status"] for j in self.store.all())
        gauge = GaugeMetricFamily("artifixer_jobs", "ArtiFixer jobs by status", labels=["status"])
        for state in STATES:
            gauge.add_metric([state], counts.get(state, 0))
        yield gauge


# --------------------------------------------------------------------------- worker


class Worker:
    """Runs queued jobs one at a time, in a background thread."""

    def __init__(self, cfg: argparse.Namespace, store: Store):
        self.cfg, self.store = cfg, store
        self.state = "starting"
        self._stop = threading.Event()
        self._lock_file = None
        self._thread = threading.Thread(target=self._loop, name="worker", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=60)

    def _loop(self) -> None:
        if not self._acquire_lock():
            return
        self._recover()
        self.state = "running"
        while not self._stop.is_set():
            job = next((j for j in self.store.all() if j["status"] == "queued"), None)
            if job is None:
                self._stop.wait(3)
                continue
            try:
                self._run(job)
            except Exception as e:  # one bad job must not stop the queue
                log.exception("job %s failed inside the worker", job["id"])
                self._finish(job, "failed", f"internal error: {e}")

    def _acquire_lock(self) -> bool:
        """Only one pod runs jobs from this data root, e.g. while Knative rolls out a new revision."""
        self._lock_file = open(self.store.root / ".worker.lock", "w")
        self.state = "waiting-for-lock"
        while not self._stop.is_set():
            try:
                fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                self._stop.wait(5)
            except OSError as e:  # storage without lock support
                log.warning("file locking unavailable (%s); keep the deployment at exactly one replica", e)
                return True
        return False

    def _recover(self) -> None:
        """Jobs still marked running belong to a pod that died: run them again, or give up."""
        for job in self.store.all():
            if job["status"] not in RUNNING:
                continue
            if job["attempts"] >= self.cfg.max_attempts:
                self._finish(job, "failed", f"the pod stopped during {job['stage']} {job['attempts']} time(s)")
            else:
                log.info("requeueing job %s, interrupted by a pod restart", job["id"])
                job.update(status="queued", stage=None)
                self.store.save(job)

    def _run(self, job: dict) -> None:
        job_id, req, cfg = job["id"], job["request"], self.cfg
        jd = self.store.dir(job_id)
        if self.store.cancel_requested(job_id):
            return self._finish(job, "cancelled")
        job.update(status="preparing", stage="prepare", started_at=now(), finished_at=None,
                   error=None, attempts=job["attempts"] + 1)
        self.store.save(job)
        for d in ("prep", "output"):  # start clean when retrying
            shutil.rmtree(jd / d, ignore_errors=True)

        scene = cfg.data_root / req["scene_path"]
        scene_root = jd / "prep" / scene.name  # ArtiFixer names its outputs after this folder
        prep = [sys.executable, "-m", "data_processing.prepare_colmap_artifixer_inputs",
                "--colmap_dir", str(scene), "--output_root", str(scene_root),
                "--captioning_model_id", cfg.captioner]
        if (jd / "selected_images.txt").exists():
            prep += ["--selected_image_names_file", str(jd / "selected_images.txt")]
        if req.get("trajectory_path"):
            prep += ["--trajectory_path", str(cfg.data_root / req["trajectory_path"])]
        if not self._ok(job, self._exec(job, prep), "data preparation"):
            return
        split = scene_root / "split.json"
        if not split.exists():
            return self._finish(job, "failed", f"data preparation did not write {split.name}; see the log")

        job.update(status="inferring", stage="inference")
        self.store.save(job)
        profile = PROFILES[cfg.profile]
        infer = [sys.executable, "-m", "model_eval.run_inference",
                 "--evalset", "reconstructed_colmap",
                 "--checkpoint", str(cfg.checkpoint), "--model_id", cfg.model_id,
                 "--save_dir", str(jd / "output"), "--render_name", f"{scene.name}-{cfg.profile}",
                 "--split_path", str(split), "--render_trajectory", req["render_trajectory"],
                 *profile["inference_args"], "--seed", str(req["seed"])]
        if num_views := req.get("num_views") or profile["num_views"]:
            infer += ["--num_views", str(num_views)]
        if not self._ok(job, self._exec(job, infer), "inference"):
            return

        outputs = collect_outputs(jd / "output")
        if not outputs["videos"] and not outputs["png_frames"]:
            return self._finish(job, "failed", "inference finished but wrote no videos or frames; see the log")
        job["outputs"] = outputs
        self._finish(job, "succeeded")

    def _exec(self, job: dict, cmd: list[str]) -> int | str:
        """Run one step, appending its output to job.log. Returns the exit code, STOPPED or CANCELLED."""
        with open(self.store.dir(job["id"]) / "job.log", "ab") as logf:
            logf.write(f"\n[{now()}] $ {shlex.join(cmd)}\n".encode())
            logf.flush()
            proc = subprocess.Popen(cmd, cwd=self.cfg.repo_dir, stdin=subprocess.DEVNULL, stdout=logf,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                try:
                    rc = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if self._stop.is_set():
                        self._kill(proc)
                        return STOPPED
                    if self.store.cancel_requested(job["id"]):
                        self._kill(proc)
                        return CANCELLED
                    continue
                logf.write(f"[{now()}] exit code {rc}\n".encode())
                return rc

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        for sig, grace in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
            try:
                os.killpg(proc.pid, sig)  # the whole process group: the step and anything it spawned
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=grace)
                return
            except subprocess.TimeoutExpired:
                pass

    def _ok(self, job: dict, rc: int | str, step: str) -> bool:
        if rc == 0:
            return True
        if rc == STOPPED:  # the pod is shutting down: not the job's fault, so the retry is free
            job.update(status="queued", stage=None, attempts=job["attempts"] - 1)
            self.store.save(job)
        elif rc == CANCELLED:
            self._finish(job, "cancelled")
        else:
            why = f"exit code {rc}"
            if rc < 0:
                why = f"killed by signal {-rc}" + (" (usually out of memory)" if rc == -signal.SIGKILL else "")
            self._finish(job, "failed", f"{step} failed: {why}; see /jobs/{job['id']}/log")
        return False

    def _finish(self, job: dict, status: str, error: str | None = None) -> None:
        job.update(status=status, error=error, finished_at=now())
        self.store.save(job)
        log.info("job %s %s%s", job["id"], status, f": {error}" if error else "")


# --------------------------------------------------------------------------- API


class JobRequest(BaseModel):
    scene_path: str = Field(description="COLMAP scene folder, relative to the data root, e.g. scenes/my_capture")
    render_trajectory: Literal["val_frames", "all_frames", "trajectory"] = "all_frames"
    trajectory_path: str | None = Field(None, description="transforms-style JSON on the PVC; for render_trajectory=trajectory")
    selected_image_names: list[str] | None = Field(None, description="source images to keep; the rest become target views")
    num_views: int | None = Field(None, ge=1, le=32, description="reference views; default depends on the profile")
    seed: int = 42
    label: str | None = Field(None, max_length=200)


def create_app(cfg: argparse.Namespace) -> FastAPI:
    store = Store(cfg.data_root)
    worker = Worker(cfg, store)
    REGISTRY.register(JobMetrics(store))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        worker.start()
        yield
        await run_in_threadpool(worker.stop)  # kills a running step; that job is requeued

    app = FastAPI(title="ArtiFixer job API", version="0.1.0", lifespan=lifespan)

    def job_or_404(job_id: str) -> dict:
        job = store.load(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "profile": cfg.profile, "worker": worker.state,
                "checkpoint_present": cfg.checkpoint.exists()}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

    @app.get("/scenes")
    def list_scenes():
        root = cfg.data_root / "scenes"
        return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) if root.exists() else []

    @app.put("/scenes/{name}", status_code=201)
    async def upload_scene(name: str, request: Request, overwrite: bool = False):
        if not NAME_RE.match(name):
            raise HTTPException(400, "scene name: letters, digits, '.', '_' or '-', at most 64 characters")
        rel = f"scenes/{name}"
        dest = cfg.data_root / rel
        if dest.exists():
            if not overwrite:
                raise HTTPException(409, "scene already exists; add ?overwrite=true to replace it")
            if any(j["status"] in ACTIVE and j["request"]["scene_path"] == rel for j in store.all()):
                raise HTTPException(409, "a queued or running job uses this scene")
        uploads = cfg.data_root / "uploads"
        uploads.mkdir(exist_ok=True)
        tmp = uploads / f"{name}.{secrets.token_hex(4)}.part"
        limit, size = int(cfg.max_upload_gb * 2**30), 0
        try:
            with open(tmp, "wb") as f:  # stream to the PVC, not to the container's small ephemeral disk
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"upload over {cfg.max_upload_gb} GB; copy large scenes to the PVC instead")
                    f.write(chunk)
            if size == 0:
                raise HTTPException(400, "empty request body")
            await run_in_threadpool(install_scene, tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        return {"scene_path": rel}

    @app.post("/jobs", status_code=202)
    def submit(req: JobRequest):
        if not cfg.checkpoint.exists():
            raise HTTPException(503, f"checkpoint not found at {cfg.checkpoint}; run the prefetch job first")
        scene = under(cfg.data_root, req.scene_path)
        if problem := colmap_problem(scene):
            raise HTTPException(422, f"{req.scene_path}: {problem}")
        request = req.model_dump(exclude={"selected_image_names"})
        request["scene_path"] = str(scene.relative_to(cfg.data_root))
        if req.trajectory_path:
            trajectory = under(cfg.data_root, req.trajectory_path)
            if not trajectory.is_file():
                raise HTTPException(422, f"trajectory_path not found: {req.trajectory_path}")
            request["trajectory_path"] = str(trajectory.relative_to(cfg.data_root))
        elif req.render_trajectory == "trajectory":
            raise HTTPException(422, "render_trajectory=trajectory needs trajectory_path")
        names = req.selected_image_names
        if names is not None and (not names or any(not n or "/" in n or n in (".", "..") for n in names)):
            raise HTTPException(422, "selected_image_names must be a non-empty list of plain file names")

        job_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        jd = store.dir(job_id)
        jd.mkdir()
        if names:
            (jd / "selected_images.txt").write_text("\n".join(names) + "\n")
            request["selected_image_count"] = len(names)
        job = {"id": job_id, "label": req.label, "status": "queued", "stage": None, "attempts": 0,
               "profile": cfg.profile, "created_at": now(), "started_at": None, "finished_at": None,
               "error": None, "outputs": None, "request": request}
        store.save(job)
        return {"id": job_id, "status": "queued", "url": f"/jobs/{job_id}"}

    @app.get("/jobs")
    def list_jobs(status: str | None = None, limit: int = Query(100, ge=1, le=1000)):
        jobs = [j for j in store.all() if status is None or j["status"] == status]
        keys = ("id", "label", "status", "stage", "created_at", "finished_at", "error")
        return [{k: j.get(k) for k in keys} for j in reversed(jobs[-limit:])]

    @app.get("/jobs/{job_id}")
    def job_status(job_id: str):
        job = job_or_404(job_id)
        job["cancel_requested"] = store.cancel_requested(job_id)
        if job["status"] == "queued":
            queued = [j["id"] for j in store.all() if j["status"] == "queued"]
            job["queue_position"] = queued.index(job_id) + 1 if job_id in queued else None
        return job

    @app.get("/jobs/{job_id}/log", response_class=PlainTextResponse)
    def job_log(job_id: str, lines: int = Query(200, ge=1, le=5000)):
        job_or_404(job_id)
        path = store.dir(job_id) / "job.log"
        if not path.exists():
            return ""
        with open(path, "rb") as f:
            f.seek(max(0, path.stat().st_size - 2_000_000))
            text = f.read().decode(errors="replace")
        # Keep what a terminal would show for progress bars that redraw with "\r".
        shown = [line.rsplit("\r", 1)[-1] for line in text.split("\n")]
        return "\n".join(shown[-lines:])

    @app.get("/jobs/{job_id}/files")
    def list_files(job_id: str):
        job_or_404(job_id)
        out = store.dir(job_id) / "output"
        if not out.exists():
            return []
        files = sorted(p for p in out.rglob("*") if p.is_file())
        return [{"path": str(p.relative_to(out)), "bytes": p.stat().st_size} for p in files[:10000]]

    @app.get("/jobs/{job_id}/files/{path:path}")
    def get_file(job_id: str, path: str):
        job_or_404(job_id)
        out = (store.dir(job_id) / "output").resolve()
        target = (out / path).resolve()
        if not target.is_relative_to(out) or not target.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(target)

    @app.delete("/jobs/{job_id}")
    def cancel_or_delete(job_id: str):
        job = job_or_404(job_id)
        if job["status"] in ACTIVE:
            (store.dir(job_id) / "cancel").touch()  # the worker stops it within a few seconds
            return {"id": job_id, "status": job["status"], "cancel_requested": True}
        shutil.rmtree(store.dir(job_id))
        return {"id": job_id, "deleted": True}

    return app


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = parse_args(argv)
    probe = cfg.data_root / f".write-test-{secrets.token_hex(4)}"
    try:
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        sys.exit(f"data root {cfg.data_root} is not writable ({e}). Mount the PVC there read-write "
                 "(readOnly=false on the MLIS pvc:// URL).")
    if not (cfg.repo_dir / "model_eval").is_dir():
        sys.exit(f"ArtiFixer source not found in {cfg.repo_dir}")
    os.environ.setdefault("HF_HOME", str(cfg.data_root / ".cache" / "huggingface"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not cfg.checkpoint.exists():
        log.warning("checkpoint %s is missing; jobs are refused until it exists", cfg.checkpoint)
    log.info("profile=%s checkpoint=%s model_id=%s captioner=%s data_root=%s",
             cfg.profile, cfg.checkpoint, cfg.model_id, cfg.captioner, cfg.data_root)
    uvicorn.run(create_app(cfg), host="0.0.0.0", port=cfg.port)


if __name__ == "__main__":
    main()
