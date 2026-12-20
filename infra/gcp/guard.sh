#!/usr/bin/env bash
# Refuse any gcloud or Terraform action unless the isolated configuration, account, project and
# billing account are exactly the ones in dev.env. Read-only.
#
# Usage: CLOUDSDK_CONFIG=~/.config/gcloud-catalog-search infra/gcp/guard.sh
set -euo pipefail

fail() { echo "gcp-guard: REFUSED: $*" >&2; exit 1; }

ENV_FILE="${GCP_ENV_FILE:-$(dirname "$0")/dev.env}"
[[ -f "$ENV_FILE" ]] || fail "$ENV_FILE is missing; copy dev.env.example"
# shellcheck source=/dev/null
source "$ENV_FILE"
for name in GCP_ACCOUNT GCP_PROJECT_ID GCP_PROJECT_NUMBER GCP_BILLING_ACCOUNT; do
  [[ -n "${!name:-}" ]] || fail "$name is empty in $ENV_FILE"
done

# The default gcloud directory on a developer machine can hold credentials for other employers.
[[ "$(basename "${CLOUDSDK_CONFIG:-}")" == "gcloud-catalog-search" ]] \
  || fail "CLOUDSDK_CONFIG must point to the gcloud-catalog-search directory"
[[ "${GOOGLE_APPLICATION_CREDENTIALS:-}" == "$CLOUDSDK_CONFIG/application_default_credentials.json" ]] \
  || fail "GOOGLE_APPLICATION_CREDENTIALS must be the ADC file inside CLOUDSDK_CONFIG"
[[ -f "$GOOGLE_APPLICATION_CREDENTIALS" ]] || fail "run: gcloud auth application-default login"

account="$(gcloud config get account 2>/dev/null || true)"
[[ "$account" == "$GCP_ACCOUNT" ]] || fail "active gcloud account is not GCP_ACCOUNT"

# The ADC file does not name its account, so ask Google. The token travels in the POST body only.
adc_email="$(gcloud auth application-default print-access-token 2>/dev/null \
  | { IFS= read -r token || true; printf 'access_token=%s' "${token:-}"; } \
  | curl -sS --fail --max-time 20 -X POST --data-binary @- \
      https://oauth2.googleapis.com/tokeninfo 2>/dev/null \
  | sed -n 's/.*"email": *"\([^"]*\)".*/\1/p' | head -n 1 || true)"
[[ "$adc_email" == "$GCP_ACCOUNT" ]] || fail "application default credentials are not GCP_ACCOUNT"

number="$(gcloud projects describe "$GCP_PROJECT_ID" --format='value(projectNumber)' 2>/dev/null || true)"
[[ "$number" == "$GCP_PROJECT_NUMBER" ]] || fail "project not found or project number mismatch"

billing="$(gcloud billing projects describe "$GCP_PROJECT_ID" \
  --format='value(billingAccountName)' 2>/dev/null || true)"
[[ "$billing" == "billingAccounts/$GCP_BILLING_ACCOUNT" ]] || fail "project billing account mismatch"

echo "gcp-guard: OK project=$GCP_PROJECT_ID"
