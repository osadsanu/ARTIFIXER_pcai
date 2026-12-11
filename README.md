# ArtiFixer on HPE PCAI (MLIS)

An asynchronous HTTP API around NVIDIA ArtiFixer, deployed as an MLIS custom packaged model.
A client uploads or points to a COLMAP scene, submits a job, polls it, and downloads the corrected
videos and frames. Each job runs ArtiFixer's data preparation (3DGRUT, renders, captions) and then
inference, which takes minutes, so requests never wait for the result.

| File | Purpose |
|---|---|
| `Dockerfile` | NVIDIA's ArtiFixer image + ArtiFixer source + FFmpeg + the API |
| `api/server.py` | FastAPI job server on port 8080, with state on the PVC |
| `deploy/k8s/pvc.yaml` | Volume for checkpoints, model cache, scenes and outputs |
| `deploy/k8s/prefetch-job.yaml` | One-off Job that downloads the weights onto the PVC |
| `deploy/mlis.sh` | The `aioli` commands: login, register, deploy, status, token, update, undeploy |

## 1. Build and push the image

### With GitHub Actions

[.github/workflows/docker-image.yml](.github/workflows/docker-image.yml) builds the image and pushes it to
GitHub Container Registry on every push to `main` that touches the image, and on every `v*` tag.
You can also start it by hand from the Actions tab. Pull requests build the image without pushing it.

| Event | Image |
|---|---|
| push to `main` | `ghcr.io/<owner>/artifixer-api:cuda12` |
| tag `v0.1.0` | `ghcr.io/<owner>/artifixer-api:0.1.0-cuda12` |
| any push | `ghcr.io/<owner>/artifixer-api:sha-<commit>-cuda12` |

Use a version or `sha-` tag for `IMAGE` in MLIS, so a redeploy never picks up a different build.
Only the CUDA 12 x86_64 variant is enabled. Uncomment the `cuda13` or `cuda13-arm64` lines in the
workflow's matrix for Blackwell or Grace GPUs.

New GHCR packages are private. For PCAI to pull the image, either make the package public in its settings,
or ask the PCAI admin to add a `ghcr.io` pull secret to the namespace, using a token with `read:packages`.

### By hand

```bash
export IMAGE=<registry your PCAI cluster can pull from>/artifixer-api:0.1.0
docker build -t "$IMAGE" .
docker push "$IMAGE"
```

The default base image is CUDA 12 on x86_64 (H100, A100, L40S). For other GPUs, change the base:

```bash
# Blackwell, x86_64
docker build --build-arg ARTIFIXER_IMAGE=ghcr.io/nv-tlabs/artifixer:cuda13-ffmpeg-free-20261021-5b1bb939 -t "$IMAGE" .
# GB200 / GB300, arm64
docker build --platform linux/arm64 \
  --build-arg ARTIFIXER_IMAGE=ghcr.io/nv-tlabs/artifixer:cuda13-aarch64-ffmpeg-free-20261021-5b1bb939 -t "$IMAGE" .
```

## 2. Create the PVC and download the weights

```bash
export NAMESPACE=<your PCAI project namespace>
kubectl -n "$NAMESPACE" apply -f deploy/k8s/pvc.yaml
sed "s|ARTIFIXER_API_IMAGE|$IMAGE|" deploy/k8s/prefetch-job.yaml | kubectl -n "$NAMESPACE" apply -f -
kubectl -n "$NAMESPACE" logs -f job/artifixer-prefetch
```

For the 14B model, also replace `value: "1.3b"` with `value: "14b"` in the Job, and size the PVC at about 500Gi.

The Job downloads the ArtiFixer checkpoint, the Wan base model and the Qwen3-VL-4B captioner.
Anything it misses, such as the scale-estimation model, is downloaded into the same cache during the first job.
So the pod needs access to huggingface.co, or a mirror set with `HF_ENDPOINT`, at least once.

## 3. Register and deploy with aioli

```bash
export AIOLI_CONTROLLER=https://<your MLIS controller>
export AIOLI_USER=<your user name>
./deploy/mlis.sh login
./deploy/mlis.sh register     # packaged model
./deploy/mlis.sh deploy       # deployment, exactly 1 replica
./deploy/mlis.sh status       # wait for Ready, then copy the endpoint URL
./deploy/mlis.sh token        # only if the deployment requires authentication
```

Add `PROFILE=14b` to `register` and `deploy` to use the 14B model on an 80 GB GPU.
With the defaults, the script runs:

```bash
aioli model create artifixer-1-3b --modelformat custom \
  --image "$IMAGE" \
  --url "pvc://artifixer-data?containerPath=/data&readOnly=false" \
  --arg=--profile=1.3b --arg=--data-root=/data \
  --requests-cpu=8 --limits-cpu=8 --requests-memory=64Gi --limits-memory=64Gi \
  --requests-gpu=1 --limits-gpu=1 \
  --description "ArtiFixer async job API (1.3b)"

aioli deployment create artifixer-1-3b --model artifixer-1-3b --namespace "$NAMESPACE" \
  --autoscaling-min-replicas 1 --autoscaling-max-replicas 1

aioli deployment show artifixer-1-3b
aioli token create artifixer-1-3b --description "artifixer client"
```

The script picks `--modelformat` or `--format`, depending on which one your CLI version accepts.
Lines marked `check` in `deploy/mlis.sh` use flags that may differ between MLIS releases.
If one is rejected, run `aioli <command> --help` and fix that line.

## 4. Use the API

```bash
export URL=<endpoint from step 3>
AUTH="Authorization: Bearer <token>"       # omit if authentication is off

# Small scene: upload a .tar.gz or .zip of the folder that holds images/ and sparse/0/.
tar -czf my_capture.tar.gz my_capture
curl -H "$AUTH" -X PUT --data-binary @my_capture.tar.gz "$URL/scenes/my_capture"
# Large scene: copy it onto the PVC under scenes/<name>, e.g. from a notebook that mounts artifixer-data.

curl -H "$AUTH" -H 'content-type: application/json' -d '{"scene_path": "scenes/my_capture"}' "$URL/jobs"
curl -H "$AUTH" "$URL/jobs/<id>"                    # queued -> preparing -> inferring -> succeeded
curl -H "$AUTH" "$URL/jobs/<id>/log?lines=50"
curl -H "$AUTH" "$URL/jobs/<id>/files"
curl -H "$AUTH" -O "$URL/jobs/<id>/files/my_capture/videos/<name>.mp4"
curl -H "$AUTH" -X DELETE "$URL/jobs/<id>"          # cancel, or delete a finished job
```

Interactive API docs are served at `$URL/docs`. Job fields:

| Field | Default | Meaning |
|---|---|---|
| `scene_path` | required | COLMAP folder relative to the PVC root |
| `render_trajectory` | `all_frames` | `val_frames`, `all_frames` or `trajectory` |
| `trajectory_path` | none | Camera path JSON on the PVC, for `trajectory` |
| `selected_image_names` | none | Source images to keep; the others become target views |
| `num_views` | profile | Reference views (14B profile: 6, to fit 80 GB) |
| `seed` | 42 | Sampling seed |
| `label` | none | Free text |

## Limits and known risks

- **One job at a time.** One pod runs the queue. For parallel jobs across GPUs, move to a Helm
  chart with a queue that starts one Kubernetes Job per scene.
- **Request timeout.** API calls return immediately. Uploads are still subject to Knative's
  request timeout (300 s by default), so copy large scenes to the PVC instead of uploading them.
- **Shared memory.** NVIDIA runs the container with `--ipc=host`; pods get 64 MB of `/dev/shm`
  by default. If a step crashes with a bus error or a shared-memory error, the pod needs a bigger
  `/dev/shm`, which an MLIS deployment may not let you set.
- **14B on several GPUs** (`--context_parallel_size`) is not wired in: ArtiFixer documents no
  multi-GPU launch command.
- **License.** The ArtiFixer weights are under NVIDIA's noncommercial license.
