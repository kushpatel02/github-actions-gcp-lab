# GitHub Actions + GCP Lab: CI/CD for a Breast Cancer Classifier

A **CI/CD pipeline built with GitHub Actions** that tests, trains, versions, containerizes, and publishes an ML model on **Google Cloud**. Each push to `main` trains a breast-cancer classifier, blocks it if it fails a **quality gate**, stores the versioned model in **Cloud Storage**, builds a **FastAPI serving image**, smoke-tests it, and pushes it to **Artifact Registry**. GitHub authenticates to GCP with **Workload Identity Federation**, so no service-account key is stored anywhere.

Built for the MLOps course (Dr. Ramin Mohammadi, Northeastern University), based on the course's [GitHub Actions + GCP Intermediate Lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Github_Labs/Lab4).

---

## Table of Contents
- [Changes from the Original Lab](#changes-from-the-original-lab)
- [Pipeline](#pipeline)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [GCP Setup (one time)](#gcp-setup-one-time)
- [Running Locally](#running-locally)
- [Running the Pipeline](#running-the-pipeline)
- [Using the Published Image](#using-the-published-image)
- [Testing](#testing)
- [Cleanup](#cleanup)
- [Troubleshooting](#troubleshooting)
- [Screenshots](#screenshots)

---

## Changes from the Original Lab

The original lab trains a Random Forest on Iris in one script, authenticates with a downloaded JSON key, and builds a Docker image whose only job is to **re-run training** when started. This version reworks the **pipeline, the image, and the tests**:

| # | Area | Original lab | This version | What it does |
|---|---|---|---|---|
| 1 | **Authentication** | `GCP_SA_KEY` secret (JSON key) | **Workload Identity Federation** (`google-github-actions/auth` + OIDC, `id-token: write`) | No long-lived key exists. Only this GitHub repo can get short-lived GCP tokens. |
| 2 | **Permissions** | Storage Admin + Artifact Registry Admin on the **project** | `storage.objectAdmin` on **one bucket**, `artifactregistry.writer` on **one repo** | Least privilege: the pipeline can't touch other buckets or delete repos. |
| 3 | **GCP setup** | Clicks in the console | `scripts/setup_gcp.sh` (idempotent) creates the bucket, registry, service account, and WIF pool, then sets the GitHub variables | Setup is repeatable and reviewable. |
| 4 | **Dataset / model** | Iris, bare Random Forest | Wisconsin Breast Cancer, `StandardScaler` + Random Forest, **stratified** split | Matches the earlier course labs; split keeps the class balance. |
| 5 | **Metrics** | Accuracy only, printed | Accuracy, F1, precision, recall, **malignant recall**, ROC-AUC, saved to `metadata.json` | Every model version carries its own evaluation. |
| 6 | **Quality gate** | None (any model is published) | `MIN_ACCURACY` / `MIN_ROC_AUC` thresholds | A weak model fails the job; nothing is uploaded and the version doesn't change. |
| 7 | **Version race** | Read version, write version (two runs can both claim v5) | GCS **generation precondition** (`if_generation_match`) + workflow `concurrency` | A conflicting run fails instead of overwriting another run's version. |
| 8 | **Artifact layout** | `trained_models/model_v5_<timestamp>.joblib` | `trained_models/v5/model.joblib` + `metadata.json` (bucket versioned and private) | Model and its metrics/git SHA are stored together. |
| 9 | **Docker image** | Copies the whole repo, `CMD python train_and_save_model.py` (wrong path; would retrain) | **Serving image**: FastAPI app + baked-in model, non-root user, `HEALTHCHECK`, no GCP libs or training code | The image actually serves the model it was built with. |
| 10 | **API** | None | `/health`, `/model-info`, `/predict` (validated, batch up to 1000) | The published image is usable right away. |
| 11 | **Smoke test** | None | Workflow runs the container and calls `/health` and `/predict` **before pushing** | A broken image never reaches Artifact Registry. |
| 12 | **Version hand-off** | `grep MODEL_VERSION_OUTPUT` on stdout | Script writes to `$GITHUB_OUTPUT` (`steps.train.outputs.model_version`) | The supported way to pass values between steps. |
| 13 | **Image tags** | `:<n>` and `:latest` | `:v<n>`, `:latest`, `:sha-<commit>` | Every image traces back to a model version **and** a commit. |
| 14 | **Workflow structure** | One job, runs on every push | `test` job (matrix py3.11/3.12, `ruff` lint) on PRs and pushes; `train-and-deploy` only on `main` / manual | PRs are checked without deploying anything. |
| 15 | **Test bug** | `test_get_model_version` set the mocked version **after** calling the function (it passed only because `int(MagicMock())` is 1) | Mocks set up before the call, patched where they're used (`src.gcs.storage.Client`) | The tests now fail if the code is wrong. |
| 16 | **Tests** | 7 tests | **23 tests**: data, model, quality gate, GCS versioning/conflicts, full pipeline run, API | All offline; GCP is mocked. |
| 17 | **Run summary** | Read the logs | Metrics table + image URI in the **job summary** | Results show on the workflow run page. |

---

## Pipeline

```
 push / PR to main
        │
        ▼
 ┌──────────────── job: test (Python 3.11 and 3.12) ─────────────┐
 │  checkout → setup-python (pip cache) → install → ruff → pytest │
 └────────────────────────────────────────────────────────────────┘
        │ passes, and event is a push to main (not a PR)
        ▼
 ┌──────────────── job: train-and-deploy ─────────────────────────────────────────────┐
 │  auth (WIF, no key) → train → quality gate ──fail──► job fails, nothing published  │
 │                                   │ pass                                           │
 │                                   ▼                                                │
 │   GCS: trained_models/vN/{model.joblib, metadata.json}, model_version.txt = N      │
 │                                   ▼                                                │
 │   docker build (model baked in) → run + curl /health, /predict → docker push       │
 │                                   ▼                                                │
 │   Artifact Registry: breast-cancer-classifier:{vN, latest, sha-xxxxxxx}            │
 └────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
.
├── .github/workflows/ci-cd.yml   # the CI/CD pipeline
├── Dockerfile                    # serving image (FastAPI + trained model)
├── requirements.txt              # training + tests (includes requirements-serve.txt)
├── requirements-serve.txt        # only what the image needs
├── .env.example                  # local settings template
├── scripts/
│   ├── setup_gcp.sh              # one-time GCP + GitHub variables setup
│   └── sample_request.py         # prints a /predict request body
├── src/
│   ├── config.py                 # env-based settings and thresholds
│   ├── data.py                   # load + stratified split
│   ├── model.py                  # train, evaluate, quality gate
│   ├── gcs.py                    # version file (with precondition), uploads
│   ├── train_and_save_model.py   # pipeline entry point
│   └── serve.py                  # FastAPI app
├── test/                         # pytest suite (GCP mocked)
└── assets/                       # README screenshots
```

---

## Prerequisites

- Python 3.11+ and Docker
- A GCP project with billing enabled, and the `gcloud` CLI logged in (`gcloud auth login`)
- The `gh` CLI (optional; used to set repository variables automatically)

---

## GCP Setup (one time)

```bash
scripts/setup_gcp.sh <your-project-id> <github-user>/<repo-name>
```

It creates (or reuses):

| Resource | Name |
|---|---|
| APIs | Storage, Artifact Registry, IAM, IAM Credentials, STS |
| Bucket (private, versioned) | `<project-id>-cicd-models` |
| Artifact Registry (Docker) | `my-repo` in `us-east4` |
| Service account | `github-cicd@<project-id>.iam.gserviceaccount.com` |
| Workload Identity pool / provider | `github-pool` / `github-provider`, condition `assertion.repository == '<owner>/<repo>'` |

It then sets these **repository variables** (Settings → Secrets and variables → Actions → *Variables*). None of them are secret, which is why there are no repository secrets in this lab:

| Variable | Example |
|---|---|
| `GCP_PROJECT_ID` | `my-project` |
| `GCS_BUCKET_NAME` | `my-project-cicd-models` |
| `VERSION_FILE_NAME` | `model_version.txt` |
| `WIF_PROVIDER` | `projects/123/locations/global/workloadIdentityPools/github-pool/providers/github-provider` |
| `WIF_SERVICE_ACCOUNT` | `github-cicd@my-project.iam.gserviceaccount.com` |

---

## Running Locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train and save to ./model only (no GCP needed)
python -m src.train_and_save_model --local-only

# Or publish a real version to your bucket
cp .env.example .env            # set GCS_BUCKET_NAME
gcloud auth application-default login
python -m src.train_and_save_model

# Serve it
uvicorn src.serve:app --port 8080
python scripts/sample_request.py | curl -s -X POST localhost:8080/predict -H 'Content-Type: application/json' -d @-
```

Raise the gate to see it block a model: `MIN_ACCURACY=0.999 python -m src.train_and_save_model --local-only` exits with `Quality gate failed: accuracy 0.9561 < 0.999`.

---

## Running the Pipeline

Push to `main`, or start it by hand from **Actions → CI/CD → Run workflow**:

```bash
git commit --allow-empty -m "Trigger the pipeline" && git push
```

Each successful run increments the version: the bucket gets `trained_models/v<N>/` and `model_version.txt = N`, and Artifact Registry gets `breast-cancer-classifier:v<N>`, `:latest`, and `:sha-<commit>`. A pull request runs only the `test` job.

---

## Using the Published Image

```bash
gcloud auth configure-docker us-east4-docker.pkg.dev
docker run -p 8080:8080 us-east4-docker.pkg.dev/<project-id>/my-repo/breast-cancer-classifier:latest
curl localhost:8080/health        # {"status":"ok","model_version":N}
curl localhost:8080/model-info    # version, git SHA, metrics
```

`/predict` takes `{"instances": [{<30 feature name>: value, ...}, ...]}` and returns a diagnosis and `probability_malignant` per instance. Missing features return `422`.

---

## Testing

```bash
ruff check .
pytest -v
```

| File | Covers |
|---|---|
| `test_data_and_model.py` | dataset shape, stratified split, metrics, quality gate pass/fail |
| `test_gcs.py` | version read/missing, generation precondition, non-int rejection, conflict error, uploads (`MagicMock` + `patch`) |
| `test_pipeline.py` | full run publishes N+1 and writes `GITHUB_OUTPUT`; failed gate uploads nothing; missing bucket exits |
| `test_serve.py` | `/health`, `/model-info`, `/predict`, missing feature and empty request → 422 |

---

## Cleanup

```bash
gcloud artifacts repositories delete my-repo --location=us-east4
gcloud storage rm -r gs://<project-id>-cicd-models
gcloud iam workload-identity-pools delete github-pool --location=global
gcloud iam service-accounts delete github-cicd@<project-id>.iam.gserviceaccount.com
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `auth` step: *Unable to acquire impersonated credentials* / `iam.serviceAccounts.getAccessToken` denied | The repo name in the WIF condition must match exactly (`owner/repo`, case-sensitive). Re-run `setup_gcp.sh` with the right name. New IAM bindings can take a few minutes. |
| `auth` step: *permissions: id-token* | The job needs `permissions: id-token: write` (already in the workflow). |
| `Quality gate failed` | The model is below `MIN_ACCURACY` / `MIN_ROC_AUC`. This is intended; nothing was published. |
| `VersionConflictError` | Another run updated the version while this one trained. Re-run the workflow. |
| `docker push` denied | Check the service account has `artifactregistry.writer` on `my-repo` and the region is `us-east4`. |
| Local `port is already allocated` | Map another port: `docker run -p 8085:8080 ...`. |

---

## Screenshots

_Added after the first pipeline run._
