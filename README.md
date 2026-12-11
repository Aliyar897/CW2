# CW2 ML pipeline

This scaffold trains and compares binary classifiers, logs runs and a registered
model to local MLflow, evaluates test metrics and drift, and serves predictions
with FastAPI. It expects `data/train_clean.parquet` and
`data/test_clean.parquet`; see [data/README.md](data/README.md) for DVC setup.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:TARGET_COLUMN = "failed_build"
```

The target is `failed_build` encoded as `0`/`1`. CW1 already scaled numeric
features and one-hot encoded language, so training validates and consumes the
15 finite numeric features directly; it does not fit another scaler or encoder.

## Train

```powershell
python -m src.train --iterations 3
```

Each iteration evaluates Logistic Regression and HistGradientBoosting on the
same deterministic, stratified 80/20 split taken from the training parquet.
The parquet no longer contains `started_at` or project IDs, and row order is
not guaranteed; this validation is therefore **not chronological**. The
chronological test parquet remains untouched for final evaluation. Candidates
are ranked by validation average precision, ROC-AUC, then F1 at threshold 0.5.

The initial regression gate requires validation ROC-AUC of at least 0.80 and
average precision at least equal to the validation positive-class prevalence.
The ROC-AUC floor is a configurable starting tolerance relative to CW1's
reported 0.857 baseline (`--minimum-roc-auc`); revise it after confirming
comparable metrics on the same split and feature contract. The selected model
is refit on all training rows, saved under `models/`, and registered in the
local MLflow registry. MLflow uses `sqlite:///mlruns/mlflow.db` by default; set
`MLFLOW_TRACKING_URI` to use a remote tracking server.

MLflow's sklearn artifact uses cloudpickle because the boosted-tree model's
skops representation requires trusting an unsafe tree predictor type. Load
models only from a tracking store you control; do not register or load
untrusted model artifacts. Scikit-learn is pinned to 1.8.0 for training,
monitoring, and inference because serialized estimators are not compatible
across arbitrary scikit-learn versions.

## Evaluate

```powershell
python -m src.evaluate --target failed_build
```

Threshold tuning is optional and must use validation data, never the final
test set:

```powershell
python -m src.evaluate --target failed_build --threshold-data path\to\validation.parquet
```

The report contains classification metrics (including average precision),
standardized numeric mean shifts between train and test, and optional
per-value slice metrics.

## Monitoring and retraining

`src.monitor` compares a reference dataset with an incoming/current dataset,
measuring standardized numeric mean shifts, categorical total variation, target
prevalence shift, and optionally labeled-model performance. It writes a JSON
report and exits with status `2` when a configured drift threshold is crossed:

```powershell
python -m src.monitor `
  --reference data/train_clean.parquet `
  --current data/test_clean.parquet `
  --target failed_build `
  --model models/best_model.joblib `
  --output monitoring/drift_report.json
```

The thresholds are demonstration defaults and should be calibrated with historical
false-alert and retraining-cost evidence: numeric mean shift `0.5`, categorical
total variation `0.2`, and target prevalence shift `0.1`. Retraining is not
triggered by a report alone; the retraining workflow requires a drift signal and
then applies the existing MLflow candidate selection and validation regression
gate before publishing DVC model pointers.

The **Monitor drift and retrain** GitHub Actions workflow runs monthly or on
manual dispatch. It retrieves datasets and the current model through DVC,
generates and uploads `drift_report.json`, and supports `monitor` or `retrain`
operations. Retraining pushes versioned model artifacts to Azure Blob, registers
the model as the next version in the Azure ML workspace, and commits new DVC
pointers. The workflow does not automatically change endpoint traffic; review
the artifact/report and run the Azure ML deployment workflow for approval and
controlled rollout.

The manual input `force_retrain_for_test=true` is a test-only override for
exercising the retraining and DVC-write steps when the current drift report does
not trigger retraining. It bypasses only the drift trigger; model validation
gates still apply. It retrains on the existing training parquet, not new
production data, and should not be used as evidence of production retraining.

## Serve

```powershell
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Use `GET /health` for health checks and `POST /predict` with
`{"records":[{"feature":"value"}]}` for inference. Every record must include
the trained model's feature columns.

## Local load test

Install the project requirements (including Locust), start the API in one
terminal, then run a short headless test in another:

```powershell
uvicorn src.app:app --host 127.0.0.1 --port 8000
locust -f locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 5 -t 15s
```

The Locust tasks exercise both health and prediction using the current 15-feature
contract. Treat request rate and percentile latency as measurements of this
local machine and one Uvicorn worker, not a production capacity guarantee.

To make a short, low-load request to the Azure ML endpoint, set its key only in
the current PowerShell session and use one user:

```powershell
$secureKey = Read-Host "Azure ML endpoint key" -AsSecureString
$env:AZURE_ML_ENDPOINT_KEY = (New-Object System.Net.NetworkCredential("", $secureKey)).Password
try {
    locust -f locustfile.py --host https://cw2-build-failure.switzerlandnorth.inference.ml.azure.com --headless -u 1 -r 1 -t 10s
}
finally {
    Remove-Item Env:AZURE_ML_ENDPOINT_KEY -ErrorAction SilentlyContinue
    $secureKey.Dispose()
}
```

In Azure mode, Locust sends the key in the `Authorization: Bearer` header,
skips `/health`, and waits 1–2 seconds between tasks. Keep the test short:
the demo endpoint uses a small, billable compute instance.

## Azure Machine Learning deployment

The inference image contains the FastAPI application and pinned runtime
dependencies. Azure ML mounts the separately versioned model asset at
`/var/azureml-app/model`. The deployment workflow stages the two model files in
a `cw2-model` directory before registration, so the model files are available
under `/var/azureml-app/model/cw2-model/`; the image itself does not contain
model or dataset files.

After training, version the local model artifacts with DVC and push them to the
configured Azure Blob remote:

```powershell
dvc add -f models\best_model.joblib models\metadata.json
git add .gitignore models\best_model.joblib.dvc models\metadata.json.dvc
dvc push
```

Commit the DVC pointers so the workflow can retrieve the same model version.
Configure the GitHub `azureml-deployment` environment with these **variables**:

- `AZURE_RESOURCE_GROUP`
- `AZURE_ML_WORKSPACE`
- `AZURE_ACR_NAME`
- `AZURE_ACR_LOGIN_SERVER`
- `AZURE_STORAGE_ACCOUNT_NAME`
- `AZURE_BLOB_CONTAINER` (container name, not a URL)

And these **secrets** for GitHub Actions OIDC federation to Microsoft Entra ID:

- `AZURE_CLIENT_ID`
- `AZURE_TENANT_ID`
- `AZURE_SUBSCRIPTION_ID`

Configure the federated identity credential to trust this repository's GitHub
environment subject, `repo:<owner>/<repo>:environment:azureml-deployment`.
Grant the federated identity the required Azure ML and ACR push permissions.
The deployment workflow needs Storage Blob Data Reader to retrieve DVC objects.
Both workflows set `AZURE_TOKEN_CREDENTIALS=AzureCliCredential` so DVC uses the
Azure CLI session established by the GitHub OIDC login.
The retraining workflow also runs `dvc push`; if it uses this same identity,
that operation requires Storage Blob Data Contributor on the DVC container.
Alternatively, give retraining its own identity and restrict Contributor to
that workflow. Local users who run `dvc push` likewise need Storage Blob Data
Contributor. Also grant the Azure ML workspace identity `AcrPull` access to the
registry so the managed endpoint can retrieve the custom image. In GitHub
Actions, manually run
**Deploy to Azure Machine Learning** with `operation=deploy`; use
`operation=destroy` after the demo to delete the endpoint. The workflow builds
and pushes a commit-tagged image, registers the DVC model in Azure ML, deploys
the custom container as a new deployment, probes it directly, then routes all
endpoint traffic to it and deletes superseded deployments.

The deployment currently uses one `Standard_DS1_v2` instance because this
Azure for Students subscription could not obtain quota for the recommended
`Standard_DS3_v2` in Switzerland North. Azure warns that DS1 is below its
recommended minimum for a general-purpose online endpoint, so treat this as a
demo configuration, not a production sizing recommendation. Confirm SKU
availability and quota before deploying elsewhere. Managed online endpoints
bill for provisioned compute and networking. This deployment is **not
scale-to-zero**: its instance continues to incur compute charges while it
exists. Set Azure budget alerts, deploy only for the demo, and run the
workflow's destroy operation promptly. During rollout, the previous and
candidate deployments can both be provisioned briefly, so budget for a
temporary second instance.
Deleting the endpoint does not delete the workspace, model versions, ACR image,
or Blob data; review those separately. Budget alerts notify but do not enforce
a hard spending cap.

Local Docker image validation requires Docker Engine. In this environment the
Docker daemon is unavailable, so the image build is configured in CI but has
not been run locally.

## Test

```powershell
python -m pytest -q
```

Tests validate the CW1 schema and target contract when the DVC-managed datasets
are available. CI also runs focused model, split, and regression-gate tests.

## Azure references

- [Deploy a custom container to an Azure ML online endpoint](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-custom-container?view=azureml-api-2)
- [Safely roll out a model to an Azure ML online endpoint](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-safely-rollout-online-endpoints?view=azureml-api-2)
- [Azure ML online endpoint costs and capabilities](https://learn.microsoft.com/en-us/azure/machine-learning/concept-endpoints-online?view=azureml-api-2)
- [GitHub Actions OIDC authentication to Azure](https://learn.microsoft.com/en-us/azure/developer/github/connect-from-azure-openid-connect)
