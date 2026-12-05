#!/usr/bin/env bash
# One-time GCP setup for the CI/CD pipeline. Safe to re-run (existing resources are skipped).
# Usage: scripts/setup_gcp.sh <gcp-project-id> <github-owner/repo>
set -euo pipefail

PROJECT_ID=${1:?project id}
GITHUB_REPO=${2:?github owner/repo}
REGION=${REGION:-us-east4}
AR_REPO=${AR_REPO:-my-repo}
BUCKET=${BUCKET:-${PROJECT_ID}-cicd-models}
SA_NAME=github-cicd
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
POOL=github-pool
PROVIDER=github-provider

# New service accounts take a few seconds to propagate; retry IAM bindings until they stick.
retry() { for i in 1 2 3 4 5 6; do "$@" && return 0; echo "  retrying in 10s..."; sleep 10; done; return 1; }

gcloud config set project "$PROJECT_ID" >/dev/null
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')

echo "==> Enabling APIs"
gcloud services enable storage.googleapis.com artifactregistry.googleapis.com \
  iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com

echo "==> Bucket gs://$BUCKET (private, versioned)"
gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://$BUCKET" --location="$REGION" \
    --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets update "gs://$BUCKET" --versioning >/dev/null

echo "==> Artifact Registry repo $AR_REPO"
gcloud artifacts repositories describe "$AR_REPO" --location="$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$AR_REPO" --repository-format=docker --location="$REGION" \
    --description="CI/CD lab images"

echo "==> Service account $SA_EMAIL (access limited to this bucket and this repo)"
gcloud iam service-accounts describe "$SA_EMAIL" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "$SA_NAME" --display-name="GitHub Actions CI/CD"
retry gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member="serviceAccount:$SA_EMAIL" --role=roles/storage.objectAdmin >/dev/null
retry gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" --location="$REGION" \
  --member="serviceAccount:$SA_EMAIL" --role=roles/artifactregistry.writer >/dev/null

echo "==> Workload Identity Federation (only $GITHUB_REPO can use it)"
gcloud iam workload-identity-pools describe "$POOL" --location=global >/dev/null 2>&1 || \
  gcloud iam workload-identity-pools create "$POOL" --location=global --display-name="GitHub Actions"
gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
  --workload-identity-pool="$POOL" >/dev/null 2>&1 || \
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --display-name="GitHub OIDC" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition="assertion.repository=='${GITHUB_REPO}'"
retry gcloud iam service-accounts add-iam-policy-binding "$SA_EMAIL" \
  --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GITHUB_REPO}" >/dev/null

WIF_PROVIDER="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"

echo
echo "==> GitHub repository variables (Settings > Secrets and variables > Actions > Variables)"
printf '  %-20s %s\n' GCP_PROJECT_ID "$PROJECT_ID" GCS_BUCKET_NAME "$BUCKET" \
  VERSION_FILE_NAME model_version.txt WIF_PROVIDER "$WIF_PROVIDER" WIF_SERVICE_ACCOUNT "$SA_EMAIL"

if command -v gh >/dev/null && [[ "${SET_GH_VARS:-1}" == 1 ]]; then
  echo "==> Setting them with gh"
  gh variable set GCP_PROJECT_ID -R "$GITHUB_REPO" -b "$PROJECT_ID"
  gh variable set GCS_BUCKET_NAME -R "$GITHUB_REPO" -b "$BUCKET"
  gh variable set VERSION_FILE_NAME -R "$GITHUB_REPO" -b model_version.txt
  gh variable set WIF_PROVIDER -R "$GITHUB_REPO" -b "$WIF_PROVIDER"
  gh variable set WIF_SERVICE_ACCOUNT -R "$GITHUB_REPO" -b "$SA_EMAIL"
fi
