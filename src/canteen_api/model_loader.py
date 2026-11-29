import mlflow
import mlflow.pyfunc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

mlflow.set_tracking_uri(
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

MODEL_URI = "models:/canteen_demand_model@champion"

model = mlflow.pyfunc.load_model(MODEL_URI)

print("Champion model loaded successfully!")