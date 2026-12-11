#!/usr/bin/env bash
# Register and deploy the ArtiFixer job API on HPE MLIS with the aioli CLI.
#
#   ./deploy/mlis.sh login       log in to the MLIS controller
#   ./deploy/mlis.sh register    create the packaged model (image + PVC + resources)
#   ./deploy/mlis.sh deploy      create the deployment (exactly 1 replica)
#   ./deploy/mlis.sh status      show state and endpoint URL
#   ./deploy/mlis.sh token       create an access token for clients
#   ./deploy/mlis.sh update      point the model at a new IMAGE and roll the deployment
#   ./deploy/mlis.sh undeploy    delete the deployment and the packaged model
#
# Lines marked "check" use flags I could not confirm for every MLIS release. If one is
# rejected, run `aioli <command> --help` and adjust only that line.
set -euo pipefail

: "${AIOLI_CONTROLLER:?Set AIOLI_CONTROLLER to the MLIS controller URL}"
export AIOLI_CONTROLLER

PROFILE="${PROFILE:-1.3b}"                    # 1.3b or 14b
MODEL="${MODEL:-artifixer-${PROFILE/./-}}"    # artifixer-1-3b or artifixer-14b
DEPLOYMENT="${DEPLOYMENT:-$MODEL}"
PVC="${PVC:-artifixer-data}"

case "$PROFILE" in
  1.3b) CPU=8;  MEMORY=64Gi;  GPU=1 ;;   # a GPU with 24 GB or more
  14b)  CPU=16; MEMORY=160Gi; GPU=1 ;;   # one 80 GB GPU; the FP32 checkpoint is 67.6 GB in host RAM
  *) echo "PROFILE must be 1.3b or 14b" >&2; exit 1 ;;
esac

need() { if [ -z "${!1:-}" ]; then echo "Set $1 ($2)" >&2; exit 1; fi; }

login() {
  need AIOLI_USER "your MLIS / PCAI user name"
  aioli user login "$AIOLI_USER"                       # prompts for the password (check)
}

register() {
  need IMAGE "e.g. registry.example.com/artifixer/artifixer-api:0.1.0"
  # Older CLI builds name the format flag --modelformat, newer ones --format.
  local fmt=--format
  if aioli model create --help 2>&1 | grep -- '--modelformat' >/dev/null; then fmt=--modelformat; fi

  # The whole PVC is mounted read-write at /data: checkpoints, HF cache, scenes, job outputs.
  aioli model create "$MODEL" \
    "$fmt" custom \
    --image "$IMAGE" \
    --url "pvc://${PVC}?containerPath=/data&readOnly=false" \
    --arg="--profile=${PROFILE}" \
    --arg="--data-root=/data" \
    --requests-cpu="$CPU" --limits-cpu="$CPU" \
    --requests-memory="$MEMORY" --limits-memory="$MEMORY" \
    --requests-gpu="$GPU" --limits-gpu="$GPU" \
    --description "ArtiFixer async job API (${PROFILE})"
}

deploy() {
  need NAMESPACE "the PCAI project namespace that holds the PVC"
  # min = max = 1: one pod owns the job queue, and Knative never scales it to zero mid-job.
  # To require a token on the endpoint, add the authentication flag listed by
  # `aioli deployment create --help` (check), then use `./deploy/mlis.sh token`.
  aioli deployment create "$DEPLOYMENT" \
    --model "$MODEL" \
    --namespace "$NAMESPACE" \
    --autoscaling-min-replicas 1 \
    --autoscaling-max-replicas 1
}

status() {
  aioli deployment show "$DEPLOYMENT"
}

token() {
  aioli token create "$DEPLOYMENT" --description "artifixer client"
}

update() {
  need IMAGE "the new image tag"
  aioli model update "$MODEL" --image "$IMAGE"          # check
  aioli deployment update "$DEPLOYMENT" --model "$MODEL"
}

undeploy() {
  aioli deployment delete "$DEPLOYMENT"                 # check
  aioli model delete "$MODEL"                           # check
}

case "${1:-}" in
  login|register|deploy|status|token|update|undeploy) "$1" ;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
