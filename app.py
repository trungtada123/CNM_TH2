import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

MODEL_PATH = "my_model/model.joblib"
META_PATH = "my_model/meta.json"
IRIS_META = {
    "feature_names": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    "target": "species",
    "task": "classification",
    "model_type": "LogisticRegression",
    "metric_name": "",
    "metric_value": "",
    "class_names": ["setosa", "versicolor", "virginica"],
    "dataset_name": "iris",
    "input_example": {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    },
}
MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "missing", "?"}

app = FastAPI()
model = None
meta = {}
load_error = ""


def load_assets():
    # Load model and metadata
    global model, meta, load_error
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Chua co my_model. Hay chay python train.py truoc khi build Docker.")
        model = joblib.load(MODEL_PATH)
        if os.path.exists(META_PATH):
            with open(META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
        else:
            meta = IRIS_META.copy()
        load_error = ""
    except Exception as e:
        model = None
        meta = {}
        load_error = str(e)


@app.on_event("startup")
def startup_event():
    load_assets()


def build_fields():
    # Build input list for HTML form
    example = meta.get("input_example", {})
    fields = []
    for feature_name in meta.get("feature_names", []):
        default_value = example.get(feature_name, "")
        fields.append((feature_name, str(default_value)))
    return fields


def normalize_input_value(feature_name, raw_value):
    # Parse numeric and categorical inputs from metadata
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if text.lower() in MISSING_TOKENS:
        return None
    if feature_name in meta.get("categorical_features", []):
        return text
    numeric_text = text.replace(",", "").replace("%", "")
    try:
        return float(numeric_text)
    except ValueError as e:
        raise ValueError(f"Feature '{feature_name}' must be numeric.") from e


def render_form():
    # Build simple HTML form
    inputs_html = "".join(
        f"<label>{name}: <input name='{name}' value='{value}'></label><br><br>"
        for name, value in build_fields()
    )
    return (
        "<html><body>"
        "<h2>MLOps Mini Demo</h2>"
        f"<p>Task: {meta.get('task')}</p>"
        f"<p>Target: {meta.get('target')}</p>"
        f"<p>Model: {meta.get('model_type')}</p>"
        f"<form action='/predict' method='get'>{inputs_html}<button type='submit'>Predict</button></form>"
        "<p><a href='/health'>Health</a></p>"
        "</body></html>"
    )


def format_prediction(raw_pred):
    # Format prediction for display
    if meta.get("task") == "clustering":
        return f"cluster_{raw_pred}"
    if meta.get("task") == "classification":
        class_names = meta.get("class_names", [])
        if class_names:
            try:
                return class_names[int(raw_pred)]
            except Exception:
                return str(raw_pred)
    return str(raw_pred)


@app.get("/", response_class=HTMLResponse)
def home():
    if model is None:
        load_assets()
    if model is None:
        return HTMLResponse(f"<html><body><h3>Model not ready</h3><pre>{load_error}</pre></body></html>")
    return HTMLResponse(render_form())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/predict", response_class=HTMLResponse)
def predict(request: Request):
    # Read query params and run prediction
    if model is None:
        load_assets()
    if model is None:
        raise HTTPException(status_code=400, detail=load_error)

    try:
        input_row = {}
        for feature_name in meta["feature_names"]:
            raw_value = request.query_params.get(feature_name)
            if raw_value is None or raw_value == "":
                raise ValueError(f"Missing input: {feature_name}")
            input_row[feature_name] = normalize_input_value(feature_name, raw_value)

        input_df = pd.DataFrame([input_row], columns=meta["feature_names"])
        prediction = model.predict(input_df)[0]
        result = format_prediction(prediction)
        return HTMLResponse(f"<html><body><h3>Prediction: {result}</h3><p><a href='/'>Back</a></p></body></html>")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.exception_handler(HTTPException)
def http_error_handler(_, exc):
    if exc.status_code == 400:
        return HTMLResponse(
            f"<html><body><h3>Input error</h3><pre>{exc.detail}</pre><p><a href='/'>Back</a></p></body></html>",
            status_code=400,
        )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
