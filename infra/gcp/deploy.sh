#!/usr/bin/env bash
# Owner-run deployment to the dedicated project. Each command checks the target first.
#
#   bootstrap      create the Terraform state bucket and enable the two APIs Terraform needs
#   plan [IMAGE]   write a plan; without IMAGE only the storage, registry, budget and identities
#   apply          apply the saved plan
#   build          build the image with Cloud Build and print its digest reference
#   publish V      upload artifact V, migrate the database and activate V
#   operate ARGS   run an operator command in the cloud, for example: operate rollback
#   destroy-plan   write a plan that removes everything Terraform manages
#   inventory      list what still exists
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
export CLOUDSDK_CONFIG="${CLOUDSDK_CONFIG:-$HOME/.config/gcloud-catalog-search}"
export GOOGLE_APPLICATION_CREDENTIALS="$CLOUDSDK_CONFIG/application_default_credentials.json"
"$HERE/guard.sh"
# shellcheck source=/dev/null
source "$HERE/dev.env"
export CLOUDSDK_CORE_PROJECT="$GCP_PROJECT_ID" TF_IN_AUTOMATION=1
export TF_VAR_project_id="$GCP_PROJECT_ID" TF_VAR_billing_account="$GCP_BILLING_ACCOUNT"
export TF_VAR_region="$GCP_REGION" TF_VAR_budget_eur="$GCP_BUDGET_EUR" TF_VAR_invoker="$GCP_ACCOUNT"
STATE_BUCKET="$GCP_PROJECT_ID-tfstate"
PLAN="$HERE/terraform/release.tfplan"

tf() { terraform -chdir="$HERE/terraform" "$@"; }
init() { tf init -input=false -reconfigure -backend-config="bucket=$STATE_BUCKET" >/dev/null; }
operate() {
  local args
  args="$(IFS=,; echo "$*")"
  gcloud run jobs execute catalog-operator --region="$GCP_REGION" --args="$args" --wait
}

command="${1:-}"
shift || true
case "$command" in
  bootstrap)
    gcloud services enable cloudresourcemanager.googleapis.com serviceusage.googleapis.com \
      storage.googleapis.com
    gcloud storage buckets describe "gs://$STATE_BUCKET" >/dev/null 2>&1 ||
      gcloud storage buckets create "gs://$STATE_BUCKET" --location="$GCP_REGION" \
        --uniform-bucket-level-access --public-access-prevention
    ;;
  plan)
    init
    tf plan -input=false -var="image=${1:-}" -out="$PLAN"
    ;;
  destroy-plan)
    init
    tf plan -input=false -destroy -out="$PLAN"
    ;;
  apply)
    [[ -f "$PLAN" ]] || { echo "No saved plan. Run plan first and read it." >&2; exit 1; }
    tf apply -input=false "$PLAN"
    rm -f "$PLAN"
    ;;
  build)
    image="$GCP_REGION-docker.pkg.dev/$GCP_PROJECT_ID/catalog-search/service"
    tag="$(git -C "$ROOT" rev-parse --short=12 HEAD)"
    gcloud builds submit "$ROOT" --region="$GCP_REGION" --tag="$image:$tag" --timeout=30m >&2
    digest="$(gcloud artifacts docker images describe "$image:$tag" \
      --format='value(image_summary.digest)')"
    echo "$image@$digest"
    ;;
  publish)
    version="${1:?usage: publish VERSION}"
    # metadata.json goes last, so a partial upload is never a loadable artifact.
    source_dir="$ROOT/artifacts/index-$version"
    target="gs://$GCP_PROJECT_ID-artifacts/index-$version"
    find "$source_dir" -type f ! -name metadata.json -print0 |
      xargs -0 -I{} gcloud storage cp {} "$target/"
    gcloud storage cp "$source_dir/metadata.json" "$target/"
    operate migrate
    operate promote "$version"
    ;;
  operate)
    operate "$@"
    ;;
  inventory)
    gcloud run services list
    gcloud run jobs list
    gcloud sql instances list
    gcloud artifacts repositories list
    gcloud storage buckets list --format='value(name)'
    gcloud secrets list
    ;;
  *)
    sed -n '2,13p' "$0" >&2
    exit 2
    ;;
esac
