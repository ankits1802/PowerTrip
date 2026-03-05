"""
Power System Load Type Prediction API
FastAPI backend serving the trained ML model.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import joblib
import os
from typing import Optional
from datetime import datetime

# --- App Setup ---
app = FastAPI(
    title="Power System Load Type Prediction API",
    description="Predict power system load type (Light/Medium/Maximum) from energy consumption data.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load Model Artifacts ---
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "model_artifacts")


def load_artifacts():
    """Load all model artifacts from disk."""
    artifacts = {}
    required_files = ["best_model.joblib", "scaler.joblib", "label_encoder.joblib",
                      "feature_cols.joblib", "model_info.joblib"]

    for f in required_files:
        path = os.path.join(ARTIFACTS_DIR, f)
        if not os.path.exists(path):
            return None
        artifacts[f.replace(".joblib", "")] = joblib.load(path)

    return artifacts


artifacts = load_artifacts()


# --- Pydantic Models ---
class PredictionInput(BaseModel):
    """Input schema for a single prediction."""
    Usage_kWh: float = Field(..., ge=0, description="Energy consumption in kWh")
    Lagging_Current_Reactive_Power_kVarh: float = Field(..., ge=0, description="Lagging reactive power in kVarh")
    Leading_Current_Reactive_Power_kVarh: float = Field(..., ge=0, description="Leading reactive power in kVarh")
    CO2_tCO2: float = Field(..., ge=0, description="CO2 emissions in tCO2")
    Lagging_Current_Power_Factor: float = Field(..., ge=0, le=100, description="Lagging power factor (%)")
    Leading_Current_Power_Factor: float = Field(..., ge=0, le=100, description="Leading power factor (%)")
    NSM: float = Field(..., ge=0, le=86400, description="Number of seconds from midnight")
    date_time: Optional[str] = Field(None, description="DateTime string (DD-MM-YYYY HH:MM). If not provided, current time is used.")


class PredictionOutput(BaseModel):
    """Output schema for a prediction."""
    predicted_class: str
    confidence: float
    probabilities: dict
    input_features_used: int


class ModelInfoResponse(BaseModel):
    """Info about the loaded model."""
    model_name: str
    classes: list
    num_features: int
    test_metrics: dict
    model_loaded: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str


# --- Feature Engineering (mirrors notebook) ---
def engineer_features(row: dict, dt: datetime) -> dict:
    """Apply same feature engineering as the notebook."""
    features = {}

    # Base features
    features["Usage_kWh"] = row["Usage_kWh"]
    features["Lagging_Current_Reactive.Power_kVarh"] = row["Lagging_Current_Reactive_Power_kVarh"]
    features["Leading_Current_Reactive_Power_kVarh"] = row["Leading_Current_Reactive_Power_kVarh"]
    features["CO2(tCO2)"] = row["CO2_tCO2"]
    features["Lagging_Current_Power_Factor"] = row["Lagging_Current_Power_Factor"]
    features["Leading_Current_Power_Factor"] = row["Leading_Current_Power_Factor"]
    features["NSM"] = row["NSM"]

    # Temporal features
    features["Hour"] = dt.hour
    features["Month"] = dt.month
    features["DayOfWeek"] = dt.weekday()
    features["DayOfMonth"] = dt.day
    features["WeekOfYear"] = dt.isocalendar()[1]
    features["IsWeekend"] = 1 if dt.weekday() >= 5 else 0
    features["Quarter"] = (dt.month - 1) // 3 + 1

    # Cyclical encoding
    features["Hour_sin"] = np.sin(2 * np.pi * features["Hour"] / 24)
    features["Hour_cos"] = np.cos(2 * np.pi * features["Hour"] / 24)
    features["Month_sin"] = np.sin(2 * np.pi * features["Month"] / 12)
    features["Month_cos"] = np.cos(2 * np.pi * features["Month"] / 12)
    features["DayOfWeek_sin"] = np.sin(2 * np.pi * features["DayOfWeek"] / 7)
    features["DayOfWeek_cos"] = np.cos(2 * np.pi * features["DayOfWeek"] / 7)

    # Interaction features
    features["Usage_x_LaggingPF"] = row["Usage_kWh"] * row["Lagging_Current_Power_Factor"]
    features["Usage_x_LeadingPF"] = row["Usage_kWh"] * row["Leading_Current_Power_Factor"]
    features["Lagging_to_Leading_Ratio"] = row["Lagging_Current_Reactive_Power_kVarh"] / (row["Leading_Current_Reactive_Power_kVarh"] + 1e-6)
    features["Total_Reactive_Power"] = row["Lagging_Current_Reactive_Power_kVarh"] + row["Leading_Current_Reactive_Power_kVarh"]
    features["PF_Diff"] = row["Lagging_Current_Power_Factor"] - row["Leading_Current_Power_Factor"]
    features["Usage_per_CO2"] = row["Usage_kWh"] / (row["CO2_tCO2"] + 1e-6)
    features["NSM_Hour_Interaction"] = row["NSM"] * features["Hour"]

    return features


# --- Endpoints ---

@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=artifacts is not None,
        timestamp=datetime.now().isoformat()
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
async def get_model_info():
    """Return information about the loaded model."""
    if artifacts is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not loaded. Please run the notebook first to generate model files."
        )

    info = artifacts["model_info"]
    return ModelInfoResponse(
        model_name=info["model_name"],
        classes=info["classes"],
        num_features=len(info["feature_cols"]),
        test_metrics=info["test_metrics"],
        model_loaded=True
    )


@app.post("/api/predict", response_model=PredictionOutput)
async def predict(input_data: PredictionInput):
    """Make a load type prediction."""
    if artifacts is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not loaded. Please run the notebook first to generate model files."
        )

    # Parse datetime
    if input_data.date_time:
        try:
            dt = datetime.strptime(input_data.date_time, "%d-%m-%Y %H:%M")
        except ValueError:
            try:
                dt = datetime.fromisoformat(input_data.date_time)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid date_time format. Use 'DD-MM-YYYY HH:MM' or ISO format.")
    else:
        dt = datetime.now()

    # Build row dict
    row = input_data.model_dump()

    # Engineer features
    features = engineer_features(row, dt)

    # Get feature column order from training
    feature_cols = artifacts["feature_cols"]

    # Build feature vector in correct order
    feature_vector = []
    for col in feature_cols:
        if col in features:
            feature_vector.append(features[col])
        else:
            feature_vector.append(0.0)

    X = np.array([feature_vector])

    # Predict
    model = artifacts["best_model"]
    le = artifacts["label_encoder"]

    prediction = model.predict(X)[0]
    predicted_class = le.inverse_transform([prediction])[0]

    # Get probabilities if available
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        probabilities = {le.inverse_transform([i])[0]: round(float(p), 4) for i, p in enumerate(proba)}
        confidence = round(float(max(proba)), 4)
    else:
        probabilities = {predicted_class: 1.0}
        confidence = 1.0

    return PredictionOutput(
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        input_features_used=len(feature_cols)
    )


@app.get("/api/dataset-stats")
async def get_dataset_stats():
    """Return statistics about the original dataset."""
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "load_data.csv")
    if not os.path.exists(data_path):
        raise HTTPException(status_code=404, detail="Dataset file not found.")

    df = pd.read_csv(data_path)
    df["Date_Time"] = pd.to_datetime(df["Date_Time"], format="%d-%m-%Y %H:%M")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    stats = df[numeric_cols].describe().to_dict()

    load_dist = df["Load_Type"].value_counts().to_dict()
    date_range = {
        "start": df["Date_Time"].min().isoformat(),
        "end": df["Date_Time"].max().isoformat()
    }

    return {
        "total_samples": len(df),
        "num_features": len(numeric_cols),
        "load_type_distribution": load_dist,
        "date_range": date_range,
        "feature_statistics": stats,
        "features": numeric_cols
    }


@app.get("/api/dataset-sample")
async def get_dataset_sample():
    """Return a sample of the dataset."""
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "load_data.csv")
    if not os.path.exists(data_path):
        raise HTTPException(status_code=404, detail="Dataset file not found.")

    df = pd.read_csv(data_path)
    sample = df.head(100).to_dict(orient="records")
    return {"sample": sample, "total_rows": len(df), "columns": df.columns.tolist()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
