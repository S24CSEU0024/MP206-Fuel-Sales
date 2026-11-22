
import hashlib
import yaml
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# --------------------------------------------------
# 1. LOAD PROJECT CONFIGURATION
# --------------------------------------------------

with open("params.yaml", "r") as file:
    config = yaml.safe_load(file)

RAW_TRAIN_PATH = config["data"]["raw_train"]
CLEAN_TRAIN_PATH = config["data"]["cleaned_train"]

TEST_SIZE = config["model"]["test_size"]
RANDOM_STATE = config["model"]["random_state"]

EXPERIMENT_NAME = config["mlflow"]["experiment_name"]
REGISTERED_MODEL_NAME = config["mlflow"]["registered_model_name"]


# --------------------------------------------------
# 2. DEFINE FEATURES AND TARGET
# --------------------------------------------------

FEATURES = [
    "highway_distance_km",
    "nearby_pumps",
    "price_rs",
    "trucks_passing",
    "temp_c",
    "staff",
    "ownership",
    "zone"
]

TARGET = "litres_per_day"

NUMERIC_FEATURES = [
    "highway_distance_km",
    "nearby_pumps",
    "price_rs",
    "trucks_passing",
    "temp_c",
    "staff"
]

CATEGORICAL_FEATURES = [
    "ownership",
    "zone"
]


# --------------------------------------------------
# 3. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

def make_pipeline(model):

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# --------------------------------------------------
# 4. CALCULATE ORIGINAL DATA HASH
# --------------------------------------------------

def calculate_data_hash(path):

    with open(path, "rb") as file:
        file_hash = hashlib.sha256(file.read()).hexdigest()

    return file_hash


# --------------------------------------------------
# 5. LOAD CLEANED DATA
# --------------------------------------------------

df = pd.read_csv(CLEAN_TRAIN_PATH)

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[TARGET].isna().any():
    raise ValueError(
        "Target column contains missing values. Clean the data first."
    )

X = df[FEATURES]
y = df[TARGET]

data_hash = calculate_data_hash(RAW_TRAIN_PATH)

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)
print("Original data SHA256:", data_hash)


# --------------------------------------------------
# 6. SPLIT DATA
# --------------------------------------------------

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)


# --------------------------------------------------
# 7. INITIALIZE MLFLOW
# --------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(EXPERIMENT_NAME)

client = MlflowClient()

print("MLflow tracking initialized")


# --------------------------------------------------
# 8. DEFINE MODELS
# --------------------------------------------------

models = {
    "RandomForest": RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    ),

    "ExtraTrees": ExtraTreesRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# --------------------------------------------------
# 9. TRAIN AND TRACK EACH MODEL
# --------------------------------------------------

best_mae = float("inf")
best_run_id = None
best_model_name = None

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = make_pipeline(model)

    with mlflow.start_run(run_name=model_name) as run:

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_valid)

        mae = mean_absolute_error(
            y_valid,
            predictions
        )

        # Log parameters
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("random_state", RANDOM_STATE)

        # Required by the MP206 handbook
        mlflow.log_param("data_sha256", data_hash)

        # Log evaluation metric
        mlflow.log_metric("mae_validation", mae)

        # Log trained model
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model"
        )

        print(f"{model_name} MAE: {mae:.4f}")
        print("Run ID:", run.info.run_id)

        # Select the model with the lowest MAE
        if mae < best_mae:

            best_mae = mae
            best_run_id = run.info.run_id
            best_model_name = model_name


# --------------------------------------------------
# 10. REGISTER BEST MODEL AS V1
# --------------------------------------------------

print("\nBest model:", best_model_name)
print("Best validation MAE:", best_mae)
print("Best run ID:", best_run_id)

model_uri = f"runs:/{best_run_id}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=REGISTERED_MODEL_NAME
)

# Set the initial model as champion
client.set_registered_model_alias(
    name=REGISTERED_MODEL_NAME,
    alias="champion",
    version=registered_model.version
)


# --------------------------------------------------
# 11. PRINT FINAL INFORMATION
# --------------------------------------------------

print("\n========== TRAINING COMPLETED ==========")

print("Experiment:", EXPERIMENT_NAME)
print("Best model:", best_model_name)
print("Best MAE:", best_mae)
print("Best run ID:", best_run_id)
print("Registered model:", REGISTERED_MODEL_NAME)
print("Model version:", registered_model.version)
print("Champion alias: champion")
