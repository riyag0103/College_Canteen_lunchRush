
import hashlib
import shutil
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAIN = ROOT / "data/processed/train_clean.csv"
RAW_TRAIN = ROOT / "data/raw/train.csv"
LATER = ROOT / "data/raw/later.csv"
HOLDOUT = ROOT / "data/raw/holdout_features.csv"

V1_PATH = ROOT / "models/v1_model.pkl"
CHAMPION_DIR = ROOT / "models/champion_mlflow_model"
FINDINGS = ROOT / "reports/findings.yaml"

NUMERIC = [
    "students_on_campus",
    "menu_price_rs",
    "temp_c",
    "exam_days_left",
    "special_dishes",
    "queue_minutes_yesterday"
]

FEATURES = NUMERIC + ["day_type", "block"]
TARGET = "plates_sold"


with open(ROOT / "params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

mlflow_config = params["mlflow"]
monitoring_config = params["monitoring"]


# --------------------------------------------------
# 2. Initialize portable local MLflow
# --------------------------------------------------

tracking_db = (ROOT / mlflow_config["tracking_db"]).resolve()
artifact_root = (ROOT / mlflow_config["artifact_root"]).resolve()

tracking_db.parent.mkdir(parents=True, exist_ok=True)
artifact_root.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri(
    f"sqlite:///{tracking_db.as_posix()}"
)

client = MlflowClient()

experiment_name = mlflow_config["experiment_name"]

experiment = client.get_experiment_by_name(experiment_name)

if experiment is None:
    experiment_artifacts = artifact_root / experiment_name
    experiment_artifacts.mkdir(parents=True, exist_ok=True)

    experiment_id = client.create_experiment(
        name=experiment_name,
        artifact_location=experiment_artifacts.as_uri()
    )
else:
    experiment_id = experiment.experiment_id

mlflow.set_experiment(experiment_id=experiment_id)

model_name = mlflow_config["registered_model_name"]
champion_alias = mlflow_config["champion_alias"]

CHAMPION_METADATA = CHAMPION_DIR / "champion_metadata.yaml"


# --------------------------------------------------
# 3. Bootstrap the existing champion into new registry
# --------------------------------------------------

try:
    client.get_registered_model(model_name)
    model_exists = True

except MlflowException as exc:
    if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
        raise

    model_exists = False


if not model_exists:

    # Load the existing, verified deployment champion.
    existing_champion = mlflow.sklearn.load_model(
        str(CHAMPION_DIR)
    )

    # Log it into the new local MLflow experiment.
    with mlflow.start_run(
        run_name="bootstrap_existing_champion"
    ) as run:

        mlflow.sklearn.log_model(
            existing_champion,
            artifact_path="model"
        )

        bootstrap_run_id = run.info.run_id

    # Register the existing model.
    registered = mlflow.register_model(
        f"runs:/{bootstrap_run_id}/model",
        model_name
    )

    # Write metadata before assigning the alias.
    metadata = {
        "model_name": model_name,
        "version": int(registered.version),
        "run_id": bootstrap_run_id
    }

    with open(
        CHAMPION_METADATA,
        "w",
        encoding="utf-8"
    ) as f:
        yaml.safe_dump(metadata, f, sort_keys=False)

    client.set_registered_model_alias(
        model_name,
        champion_alias,
        str(registered.version)
    )

    print(
        f"Existing champion registered as version "
        f"{registered.version}"
    )

else:

    try:
        current_champion = client.get_model_version_by_alias(
            model_name,
            champion_alias
        )

    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

        raise RuntimeError(
            "Registered model exists but has no champion alias. "
            "Inspect the registry before proceeding."
        ) from exc

    if not CHAMPION_METADATA.exists():
        raise RuntimeError(
            "Champion metadata is missing. "
            "Cannot safely verify the deployment model."
        )

    with open(
        CHAMPION_METADATA,
        "r",
        encoding="utf-8"
    ) as f:
        metadata = yaml.safe_load(f)

    if (
        metadata.get("run_id") != current_champion.run_id
        or int(metadata.get("version")) != int(current_champion.version)
    ):
        raise RuntimeError(
            "Deployment model and MLflow champion do not match."
        )

    print(
        f"Existing champion found: version "
        f"{current_champion.version}"
    )


# --------------------------------------------------
# 4. Load datasets
# --------------------------------------------------

train = pd.read_csv(TRAIN)
later = pd.read_csv(LATER)
holdout = pd.read_csv(HOLDOUT)

later["date"] = pd.to_datetime(later["date"])
later = later.sort_values("date").reset_index(drop=True)


# --------------------------------------------------
# 5. Monitoring configuration and temporal split
# --------------------------------------------------

later_train_fraction = monitoring_config["later_train_fraction"]
promotion_threshold = monitoring_config["promotion_threshold"]
psi_bins = monitoring_config["psi_bins"]

split = int(len(later) * later_train_fraction)

later_train = later.iloc[:split]
check = later.iloc[split:]


# --------------------------------------------------
# 6. Load V1 model
# --------------------------------------------------

v1 = joblib.load(V1_PATH)


# --------------------------------------------------
# 7. Population Stability Index (PSI)
# --------------------------------------------------

psi_values = {}

for col in NUMERIC:

    ref = train[col].dropna()
    new = later[col].dropna()

    edges = np.unique(
        np.quantile(
            ref,
            np.linspace(0, 1, psi_bins + 1)
        )
    )

    if len(edges) < 2:
        psi_values[col] = 0.0
        continue

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(ref, bins=edges)[0]
    new_counts = np.histogram(new, bins=edges)[0]

    ref_pct = np.maximum(
        ref_counts / ref_counts.sum(),
        0.0001
    )

    new_pct = np.maximum(
        new_counts / new_counts.sum(),
        0.0001
    )

    psi_values[col] = float(
        np.sum(
            (new_pct - ref_pct)
            * np.log(new_pct / ref_pct)
        )
    )


# --------------------------------------------------
# 8. V1 block-wise MAE
# --------------------------------------------------

v1_later_pred = v1.predict(later[FEATURES])

later["v1_prediction"] = v1_later_pred

mae_by_group = {}

for group in ["A-Block", "B-Block", "Hostel"]:

    rows = later[later["block"] == group]

    mae_by_group[group] = float(
        mean_absolute_error(
            rows[TARGET],
            rows["v1_prediction"]
        )
    )


# --------------------------------------------------
# 9. Train V2
# --------------------------------------------------

combined = pd.concat(
    [train, later_train],
    ignore_index=True
)

v2 = clone(v1)

v2.fit(
    combined[FEATURES],
    combined[TARGET]
)


# --------------------------------------------------
# 10. Evaluate V1 and V2 on temporal check set
# --------------------------------------------------

v1_check = v1.predict(check[FEATURES])
v2_check = v2.predict(check[FEATURES])

mae_v1 = float(
    mean_absolute_error(check[TARGET], v1_check)
)

mae_v2 = float(
    mean_absolute_error(check[TARGET], v2_check)
)

promote = (
    mae_v2 <= mae_v1 * (1 - promotion_threshold)
)

decision = "promote" if promote else "keep"


# --------------------------------------------------
# 11. Log V2 into MLflow and register it
# --------------------------------------------------

sha = hashlib.sha256(
    RAW_TRAIN.read_bytes()
).hexdigest()

with mlflow.start_run(
    run_name="stage4_v2_retraining"
) as run:

    mlflow.log_param("data_sha256", sha)
    mlflow.log_param("training_rows", len(combined))
    mlflow.log_param("later_train_fraction", later_train_fraction)
    mlflow.log_param("promotion_threshold", promotion_threshold)
    mlflow.log_param("psi_bins", psi_bins)

    mlflow.log_metric("mae", mae_v2)

    mlflow.sklearn.log_model(
        v2,
        artifact_path="model"
    )

    run_id = run.info.run_id


registered = mlflow.register_model(
    f"runs:/{run_id}/model",
    model_name
)

v2_version = int(registered.version)


# --------------------------------------------------
# 12. Champion promotion and deployment export
# --------------------------------------------------

models_dir = ROOT / "models"

if promote:

    # Create a temporary directory for candidate export.
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix="champion_candidate_",
            dir=str(models_dir)
        )
    )

    # MLflow save_model expects a fresh destination.
    shutil.rmtree(temp_dir)

    backup_dir = models_dir / ".champion_mlflow_model_backup"

    try:

        # Export V2 before changing the champion alias.
        mlflow.sklearn.save_model(
            v2,
            path=str(temp_dir)
        )

        metadata = {
            "model_name": model_name,
            "version": v2_version,
            "run_id": run_id
        }

        with open(
            temp_dir / "champion_metadata.yaml",
            "w",
            encoding="utf-8"
        ) as f:
            yaml.safe_dump(metadata, f, sort_keys=False)

        # Validate that the exported model loads.
        candidate_model = mlflow.pyfunc.load_model(
            str(temp_dir)
        )

        # Validate actual prediction before promotion.
        candidate_model.predict(
            holdout[FEATURES].head(3)
        )

        # Preserve the previous deployment artifact.
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

        if CHAMPION_DIR.exists():
            CHAMPION_DIR.rename(backup_dir)

        try:

            # Replace the deployment model.
            temp_dir.rename(CHAMPION_DIR)

            # Only now change the registry alias.
            client.set_registered_model_alias(
                model_name,
                champion_alias,
                str(v2_version)
            )

        except Exception:

            # Restore the old deployment model if promotion fails.
            if CHAMPION_DIR.exists():
                shutil.rmtree(CHAMPION_DIR)

            if backup_dir.exists():
                backup_dir.rename(CHAMPION_DIR)

            raise

        # Remove backup after successful promotion.
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

        champion_version = v2_version
        champion_run_id = run_id
        champion = candidate_model

    finally:

        if temp_dir.exists():
            shutil.rmtree(temp_dir)

else:

    # Keep the existing registered champion.
    current_champion = client.get_model_version_by_alias(
        model_name,
        champion_alias
    )

    champion_version = int(current_champion.version)
    champion_run_id = current_champion.run_id

    if not CHAMPION_METADATA.exists():
        raise RuntimeError(
            "Champion deployment metadata is missing."
        )

    with open(
        CHAMPION_METADATA,
        "r",
        encoding="utf-8"
    ) as f:
        metadata = yaml.safe_load(f)

    if (
        metadata.get("run_id") != champion_run_id
        or int(metadata.get("version")) != champion_version
    ):
        raise RuntimeError(
            "Deployment model does not match the registered champion."
        )

    champion = mlflow.pyfunc.load_model(
        str(CHAMPION_DIR)
    )


# --------------------------------------------------
# 13. Generate holdout predictions
# --------------------------------------------------

predictions = champion.predict(
    holdout[FEATURES]
)

out = pd.DataFrame({
    "record_id": holdout["record_id"],
    "prediction": predictions
})

out_dir = ROOT / "predictions"
out_dir.mkdir(exist_ok=True)

out.to_csv(
    out_dir / "holdout_predictions.csv",
    index=False
)


# --------------------------------------------------
# 14. Update findings.yaml
# --------------------------------------------------

with open(FINDINGS, "r", encoding="utf-8") as f:
    findings = yaml.safe_load(f)

tracking = findings["tracking"]

tracking["experiment_name"] = experiment_name
tracking["best_run_id"] = champion_run_id
tracking["registered_model_name"] = model_name
tracking["champion_version"] = champion_version

monitoring = findings["monitoring"]

monitoring["psi"] = psi_values

monitoring["most_drifted_feature"] = max(
    psi_values,
    key=psi_values.get
)

monitoring["mae_by_group"] = mae_by_group

monitoring["worst_served_group"] = max(
    mae_by_group,
    key=mae_by_group.get
)

monitoring["mae_v1_on_check"] = mae_v1
monitoring["mae_v2_on_check"] = mae_v2
monitoring["decision"] = decision

with open(FINDINGS, "w", encoding="utf-8") as f:
    yaml.safe_dump(
        findings,
        f,
        sort_keys=False
    )


# --------------------------------------------------
# 15. Print final results
# --------------------------------------------------

print("\nStage 4 complete!")

print("PSI:", psi_values)
print("MAE by block:", mae_by_group)

print("V1 check MAE:", mae_v1)
print("V2 check MAE:", mae_v2)

print("Decision:", decision)
print("Champion version:", champion_version)

print("Predictions saved:", out_dir / "holdout_predictions.csv")
print("Findings updated:", FINDINGS)
