# End-to-End MLOps Lab

A local-first demonstration of the MLOps lifecycle: train a model, serialize it, serve it, containerize it, monitor it, detect drift, retrain, and automate testing and image publishing with GitHub Actions.

## MLOps stages and where to find them

| Stage | What happens | Where |
|---|---|---|
| **Training** | Generate synthetic data, fit and evaluate a scikit-learn pipeline | `scripts/train.py`, `app/modeling.py` |
| **Serialization** | Save the fitted pipeline with Joblib, plus training feature statistics | `artifacts/model.joblib`, `artifacts/reference.json` |
| **Serving** | FastAPI REST API (`/predict`, `/health`, `/reload`, `/monitor/batch`) | `app/main.py` |
| **Dockerization** | Image build and multi-service local stack | `Dockerfile`, `compose.yaml` |
| **Monitoring** | Prometheus scrapes service and model metrics | `monitoring/prometheus.yml`, `/metrics` |
| **Drift and retraining** | PSI + KS drift tests, retraining recommendation, candidate vs current evaluation | `app/drift.py`, `scripts/simulate_drift.py`, `scripts/retrain_candidate.py` |
| **CI/CD** | Tests and a container smoke test on every change; image published to GHCR | `.github/workflows/ci.yml`, `.github/workflows/publish-image.yml` |

## 1. Prerequisites

- Docker Desktop (Windows: enable the WSL 2 backend) or Docker Engine + Docker Compose v2
- Git and a GitHub account (needed for the GitHub Actions exercise)
- VS Code (recommended)

You do not need a cloud account to run the local lab.

## 2. Open the project

Extract the ZIP, open the folder in VS Code, and open a terminal in that folder. On Windows, use PowerShell and make sure Docker Desktop is running.

## 3. Build and start the services

```bash
docker compose up --build -d
```

(Windows shortcut: `./start-lab.ps1`, or `./start-lab.ps1 -Train` to also train the baseline model.)

This starts:
- FastAPI inference service: http://localhost:8000
- Interactive API documentation: http://localhost:8000/docs
- Prometheus: http://localhost:9090

```bash
docker compose ps
```

The `api` container should show as `healthy`. It starts even though no model exists yet; `/health` will report `"model_loaded": false` until you train one.

## 4. Train the baseline model

```bash
docker compose exec api python scripts/train.py
```

The script:
- Generates a synthetic binary-classification dataset
- Splits it into training and test sets
- Fits a preprocessing + logistic-regression pipeline
- Prints accuracy, precision, recall and F1
- Serializes the fitted pipeline to `artifacts/model.joblib`
- Saves training feature distributions and baseline metrics to `artifacts/reference.json`

The project folder is mounted into the container, so these files remain on your computer after the container stops.

Tell the running API to load the new files:

```bash
curl -X POST http://localhost:8000/reload
curl http://localhost:8000/health
```

On Windows PowerShell use `Invoke-RestMethod -Method Post -Uri http://localhost:8000/reload` (in PowerShell, `curl` is an alias for a different command; `curl.exe` also works). Restarting the container (`docker compose restart api`) has the same effect.

Expected `/health` response: `"model_loaded": true`.

## 5. Make a prediction

Open http://localhost:8000/docs, expand `POST /predict`, select **Try it out**, and use:

```json
{
  "features": {
    "feature_0": 0.2,
    "feature_1": -1.1,
    "feature_2": 0.5,
    "feature_3": 1.2,
    "feature_4": -0.4,
    "feature_5": 0.7
  }
}
```

The API returns a predicted class and the probability of class 1. All six features are required; missing or extra names return HTTP 422.

PowerShell alternative:

```powershell
$body = @{
  features = @{
    feature_0 = 0.2
    feature_1 = -1.1
    feature_2 = 0.5
    feature_3 = 1.2
    feature_4 = -0.4
    feature_5 = 0.7
  }
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $body
```

## 6. Inspect Prometheus metrics

Open http://localhost:9090, go to **Graph**, and try:

```promql
prediction_requests_total
```

```promql
http_requests_total
```

```promql
rate(prediction_latency_seconds_sum[1m]) / rate(prediction_latency_seconds_count[1m])
```

```promql
model_drift_detected
```

```promql
model_observed_accuracy
```

```promql
model_retrain_recommended
```

Notes:
- `prediction_requests_total` and `http_requests_total` only appear after the first matching request.
- `model_observed_accuracy` shows `NaN` until a labeled batch is monitored (section 7 or 8), and is reset after a model reload.
- Check **Status → Targets** to confirm Prometheus is scraping `api:8000`.
- The raw metrics are also visible at http://localhost:8000/metrics.

Prometheus stores timestamped measurements about the running service and model behavior; it is not the model's training dataset.

## 7. Simulate data drift

```bash
docker compose exec api python scripts/simulate_drift.py --mode data
```

The simulator creates a batch whose feature distributions are deliberately shifted (three features) while keeping the original label rule, and posts it to the API's `/monitor/batch` endpoint. The API compares it with the training reference using:
- Population Stability Index (PSI): PSI measures whether a population's distribution has shifted over time
- Kolmogorov-Smirnov (KS) test: KS test measures how well a model separates two groups

A feature counts as drifted only when PSI ≥ 0.2 **and** the KS p-value is < 0.01. The report is printed in the terminal and the API updates its Prometheus gauges.

Important: data drift does not automatically mean accuracy has dropped. In this run the observed accuracy stays high even though drift is detected. Drift is a signal to investigate.

## 8. Simulate concept drift / performance degradation

```bash
docker compose exec api python scripts/simulate_drift.py --mode concept
```

This changes the relationship between features and labels while the feature distributions stay baseline-like. The simulator knows the synthetic labels, so the API can compare predictions with ground truth and report observed accuracy.

Compare the two runs:
- **Data drift:** the input distribution P(X) changes. Detected by PSI/KS, without labels.
- **Concept drift:** the relationship P(y|X) changes. Feature tests stay quiet; only labeled performance reveals it.
- **Performance degradation:** observed quality drops on labeled examples (accuracy falls far below the baseline).

In real systems labels often arrive late, so performance monitoring can lag. Feature drift can be monitored before labels exist.

The retraining recommendation fires when at least half the features drifted, or when observed accuracy is 5+ points below baseline.

## 9. Run the candidate retraining workflow

```bash
docker compose exec api python scripts/retrain_candidate.py
```

The script trains a candidate on a new simulated labeled dataset (default: the concept-drift regime), evaluates the current and candidate models on the same held-out set, and applies a simple rule: accuracy must improve by at least 0.02 and F1 must not get worse. If accepted, the previous model and reference are backed up with a timestamp, the candidate becomes the active model, and the script asks the API to reload it (if that fails, run `docker compose restart api`).

Useful options: `--dry-run` (evaluate only), `--scenario baseline` (candidate on baseline data; usually rejected because there is no meaningful gain).

This is a teaching example, not a model registry. In production, use versioned datasets and artifacts, stronger validation, approval gates, staged rollout, and rollback.

## 10. GitHub Actions: CI/CD

Two workflows live in `.github/workflows/`.

### A. Continuous Integration (`ci.yml`)

Runs on pull requests and on pushes to any branch other than `main` (pushes to `main` run it through the publish workflow, so it is never run twice). It has two jobs:

1. **Unit and API tests**: checkout, set up Python 3.11, install dependencies, run `pytest`.
2. **Build image and smoke test**: runs `scripts/smoke_test.sh`, which uses Docker Compose to build the image, start the API and Prometheus, train a model, reload it, make a prediction, run both drift simulations, and confirm Prometheus is scraping the model gauges.

To try it:

```bash
git init
git add .
git commit -m "Add end-to-end MLOps lab"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your own. Then:
1. Open the repository's **Actions** tab and inspect the run of **Publish Docker image**; its first job is the CI workflow.
2. Create a branch (`git switch -c experiment`), make a small change, push it, and watch **CI** run on that branch.
3. Open a pull request into `main` to see CI results on the PR.
4. Break a test on purpose to see the pipeline fail, then fix it.

### B. Build and publish to GitHub Container Registry (`publish-image.yml`)

When code is pushed to `main` or a version tag such as `v1.0.0`, this workflow:
1. Runs the CI workflow first. If tests or the smoke test fail, nothing is published.
2. Logs in to GHCR with the built-in `GITHUB_TOKEN` (the job requests `packages: write`).
3. Builds the image and pushes it to `ghcr.io/YOUR-USERNAME/YOUR-REPOSITORY` with tags `latest` (main), the commit SHA, and the version for `v*` tags (e.g. `1.0.0`).

No personal access token is required. Depending on repository/organization policy, you may need to allow workflows to write packages (**Settings → Actions → General → Workflow permissions**).

Publish a versioned release:

```bash
git tag v1.0.0
git push origin v1.0.0
```

Pull the image (use lowercase, GHCR image names are lowercase):

```bash
docker pull ghcr.io/your-username/your-repository:latest
```

The first published package may be private; change its visibility under the package settings if others need to pull it.

Note: the published image contains the code but **no trained model** (`artifacts/` is excluded on purpose). When running it on its own, mount a folder containing `model.joblib` and `reference.json` at `/workspace/artifacts`, or train inside the container.

**Important distinction:** GitHub Actions here automates testing and building/publishing the container image. It does not deploy a continuously running public API. That needs a hosting target (for example AWS ECS/Fargate, Azure Container Apps, or another container host) and a deployment workflow.

## 11. Useful commands

View logs:

```bash
docker compose logs -f api
```

Stop services (the `artifacts/` folder on your computer is kept):

```bash
docker compose down
```

Rebuild after changing dependencies or the Dockerfile:

```bash
docker compose up --build -d
```

Run tests inside the container:

```bash
docker compose exec api pytest -q
```

Run the whole pipeline check in one command (Linux/macOS/WSL; it tears everything down afterwards):

```bash
bash scripts/smoke_test.sh
```

Reset the lab by deleting the generated model files:

```bash
rm artifacts/*.joblib artifacts/*.json     # PowerShell: Remove-Item artifacts/*.joblib, artifacts/*.json
```

Troubleshooting:
- On Linux, files created by the container in `artifacts/` are owned by root. Use `sudo` to delete them.
- If port 8000 or 9090 is already in use, change the left side of the `ports` mapping in `compose.yaml`.

## 12. How the project is organized

```text
mlops-end-to-end-lab/
├── .github/workflows/
│   ├── ci.yml
│   └── publish-image.yml
├── app/
│   ├── config.py
│   ├── data.py
│   ├── drift.py
│   ├── main.py
│   └── modeling.py
├── artifacts/              # generated model + reference (git-ignored)
├── monitoring/
│   └── prometheus.yml
├── scripts/
│   ├── train.py
│   ├── simulate_drift.py
│   ├── retrain_candidate.py
│   └── smoke_test.sh
├── tests/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── compose.yaml
├── pytest.ini
├── requirements.txt
└── start-lab.ps1
```

## 13. Limitations and production notes

- The dataset is synthetic and intended for teaching.
- The API is local by default; `localhost` is not a public internet URL.
- Prometheus collects service metrics and selected model-monitoring gauges. It does not store every raw feature row or prediction.
- The monitoring gauges describe only the latest batch posted to `/monitor/batch`, and are cleared when the model is reloaded. A production pipeline would use durable event/log storage and scheduled or streaming monitoring.
- A drift alert should not automatically shut down a live model. It should trigger investigation and candidate evaluation. Promote only after validation, with rollback available.
- The included GitHub Actions workflows test and publish the image. Actual cloud deployment is a separate stage.
- Do not expose this development API publicly. `/reload` and `/monitor/batch` have no authentication, and the container runs as root. Production needs authentication, HTTPS, rate limiting, input controls, a non-root user, and appropriate data/privacy safeguards.
