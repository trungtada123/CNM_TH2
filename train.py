import argparse
from io import StringIO
import json
import os
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import mlflow
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "my_model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
META_PATH = os.path.join(MODEL_DIR, "meta.json")
MLFLOW_DIR = os.path.join(BASE_DIR, "mlruns")
IRIS_FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "missing", "?"}

# Manual input fallback: paste table text here if exam gives data on paper
MANUAL_DATA_TEXT = ""
MANUAL_TARGET = ""


def parse_args():
    # Read CLI config for train flow
    parser = argparse.ArgumentParser(description="Mini MLOps training script")
    parser.add_argument("--csv", "--file", dest="csv", help="Path to CSV/TXT/TSV/XLSX/XLS file")
    parser.add_argument("--inline", help="Inline CSV text for quick manual input")
    parser.add_argument(
        "--dataset",
        default="iris",
        choices=["iris", "wine", "breast_cancer", "diabetes", "digits"],
        help="Built-in sklearn dataset when --csv is not used",
    )
    parser.add_argument("--target", help="Target column for supervised learning")
    parser.add_argument(
        "--task",
        default="auto",
        choices=["auto", "classification", "regression", "clustering"],
        help="Task type",
    )
    parser.add_argument(
        "--model",
        default="auto",
        choices=["auto", "logistic", "randomforest", "linear", "tree", "kmeans"],
        help="Model type",
    )
    return parser.parse_args()


def load_builtin_dataset(dataset_name):
    # Load common sklearn datasets for demo/exam fallback
    loaders = {
        "iris": (load_iris, "classification"),
        "wine": (load_wine, "classification"),
        "breast_cancer": (load_breast_cancer, "classification"),
        "diabetes": (load_diabetes, "regression"),
        "digits": (load_digits, "classification"),
    }
    loader, task_name = loaders[dataset_name]
    dataset = loader(as_frame=True)
    feature_df = dataset.data.copy()
    feature_df.columns = [str(col).replace(" (cm)", "").replace(" ", "_") for col in feature_df.columns]
    target_series = dataset.target.copy()
    target_name = "target"
    class_names = []
    if hasattr(dataset, "target_names") and task_name == "classification":
        class_names = [str(x) for x in dataset.target_names]
    return feature_df, target_series, target_name, task_name, dataset_name, class_names


def infer_task(target_series):
    # Guess classification or regression from target
    if pd.api.types.is_bool_dtype(target_series):
        return "classification"
    if pd.api.types.is_object_dtype(target_series) or pd.api.types.is_categorical_dtype(target_series):
        return "classification"
    if pd.api.types.is_numeric_dtype(target_series) and target_series.nunique(dropna=True) <= 20:
        return "classification"
    return "regression"


def clean_text_value(value):
    # Normalize common text values before preprocessing
    if pd.isna(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in MISSING_TOKENS:
            return None
        return text
    return value


def try_convert_series_to_numeric(series):
    # Convert object columns to numeric if most values look numeric
    if not pd.api.types.is_object_dtype(series):
        return series
    cleaned = (
        series.astype(str)
        .str.strip()
        .replace(list(MISSING_TOKENS), pd.NA)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
    )
    numeric = pd.to_numeric(cleaned, errors="coerce")
    valid_ratio = numeric.notna().mean()
    return numeric if valid_ratio >= 0.8 else series


def read_table(input_source):
    # Read CSV, TXT, TSV, Excel, or inline CSV text
    if not input_source:
        raise ValueError("Missing input data.")
    if os.path.exists(input_source):
        lower_name = input_source.lower()
        if lower_name.endswith((".xlsx", ".xls")):
            return pd.read_excel(input_source)
        if lower_name.endswith((".txt", ".tsv")):
            return pd.read_csv(input_source, sep=None, engine="python")
        return pd.read_csv(input_source)
    return pd.read_csv(StringIO(input_source))


def load_input_data(csv_path, inline_text, dataset_name, target_name, task_name):
    # Load table file, inline text, or built-in dataset
    manual_text = MANUAL_DATA_TEXT.strip()
    if not csv_path and not inline_text and not manual_text:
        feature_df, target_series, target_name, builtin_task, builtin_name, class_names = load_builtin_dataset(dataset_name)
        if builtin_name == "iris":
            feature_df.columns = IRIS_FEATURES
            target_name = "species"
        return feature_df, target_series, target_name, builtin_task, builtin_name, class_names

    if csv_path:
        source_name = os.path.basename(csv_path) if os.path.exists(csv_path) else "input_table"
        data = read_table(csv_path)
    elif inline_text:
        source_name = "inline_input"
        data = read_table(inline_text)
    else:
        source_name = "manual_input"
        data = read_table(manual_text)

    data.columns = [str(c).strip() for c in data.columns]
    data = data.applymap(clean_text_value)
    for col in data.columns:
        data[col] = try_convert_series_to_numeric(data[col])
    dataset_name = source_name

    if task_name == "clustering":
        drop_cols = [col for col in data.columns if col.lower() in ["target", "label", "y"]]
        feature_df = data.drop(columns=drop_cols) if drop_cols else data.copy()
        return feature_df, None, None, "clustering", dataset_name, []

    if not target_name and source_name == "manual_input" and MANUAL_TARGET.strip():
        target_name = MANUAL_TARGET.strip()

    if not target_name:
        raise ValueError("Missing --target. Use --target for supervised learning, or use --task clustering without target.")
    if target_name not in data.columns:
        raise ValueError(f"Target column '{target_name}' not found. Available columns: {list(data.columns)}")

    data = data.dropna(subset=[target_name]).copy()
    feature_df = data.drop(columns=[target_name])
    target_series = data[target_name]
    return feature_df, target_series, target_name, None, dataset_name, []


def build_preprocessor(feature_df, use_scaler=False):
    # Build preprocessing for numeric/categorical columns
    numeric_cols = feature_df.select_dtypes(include="number").columns.tolist()
    categorical_cols = [col for col in feature_df.columns if col not in numeric_cols]
    dropped_cols = []
    for col in categorical_cols[:]:
        non_null_count = int(feature_df[col].notna().sum())
        unique_count = int(feature_df[col].nunique(dropna=True))
        unique_ratio = unique_count / non_null_count if non_null_count else 0
        if unique_ratio > 0.9:
            categorical_cols.remove(col)
            dropped_cols.append(col)
    transformers = []

    if numeric_cols:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if use_scaler:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(numeric_steps), numeric_cols))

    if categorical_cols:
        categorical_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers), numeric_cols, categorical_cols, dropped_cols


def build_model(task_name, model_name):
    # Pick a model from CLI
    if task_name == "classification":
        if model_name in ["auto", "logistic"]:
            return LogisticRegression(max_iter=500)
        if model_name == "randomforest":
            return RandomForestClassifier(n_estimators=100, random_state=42)
        if model_name == "tree":
            return DecisionTreeClassifier(random_state=42)

    if task_name == "regression":
        if model_name in ["auto", "linear"]:
            return LinearRegression()
        if model_name == "randomforest":
            return RandomForestRegressor(n_estimators=100, random_state=42)
        if model_name == "tree":
            return DecisionTreeRegressor(random_state=42)

    if task_name == "clustering":
        if model_name in ["auto", "kmeans"]:
            return KMeans(n_clusters=3, random_state=42, n_init=10)

    raise ValueError(f"Model '{model_name}' does not match task '{task_name}'.")


def make_input_example(feature_df):
    # Save one sample row for API form defaults
    if feature_df.empty:
        return {}
    return feature_df.head(1).fillna("").to_dict(orient="records")[0]


def safe_train_test_split(feature_df, target_series, task_name):
    # Avoid stratify errors on very small datasets
    stratify_target = None
    if task_name == "classification":
        value_counts = target_series.value_counts(dropna=False)
        min_count = value_counts.min() if len(value_counts) else 0
        if len(value_counts) > 1 and min_count >= 2 and len(feature_df) >= 10:
            stratify_target = target_series
    return train_test_split(
        feature_df,
        target_series,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target,
    )


def train_supervised(feature_df, target_series, task_name, model_name, target_name, dataset_name, class_names):
    # Train classification or regression
    final_task = infer_task(target_series) if task_name == "auto" else task_name
    if final_task not in ["classification", "regression"]:
        raise ValueError("Supervised learning only supports classification or regression.")

    model = build_model(final_task, model_name)
    use_scaler = isinstance(model, LogisticRegression)
    preprocessor, numeric_cols, categorical_cols, dropped_cols = build_preprocessor(feature_df, use_scaler=use_scaler)
    feature_names = numeric_cols + categorical_cols
    if not feature_names:
        raise ValueError("No usable features left after preprocessing.")
    model_features = feature_df[feature_names].copy()
    X_train, X_test, y_train, y_test = safe_train_test_split(model_features, target_series, final_task)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    if final_task == "classification":
        metric_name = "accuracy"
        metric_value = float(accuracy_score(y_test, predictions))
        extra_metrics = {"f1_macro": float(f1_score(y_test, predictions, average="macro"))}
        class_names = class_names or [str(x) for x in pd.Series(target_series).dropna().unique().tolist()]
    else:
        metric_name = "rmse"
        metric_value = float(mean_squared_error(y_test, predictions) ** 0.5)
        extra_metrics = {"r2": float(r2_score(y_test, predictions))}
        class_names = []

    meta = {
        "feature_names": feature_names,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "dropped_columns": dropped_cols,
        "target": target_name,
        "task": final_task,
        "model_type": type(model).__name__,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "class_names": class_names,
        "dataset_name": dataset_name,
        "input_example": make_input_example(model_features),
    }

    params = {
        "dataset": dataset_name,
        "task": final_task,
        "model_type": meta["model_type"],
        "target": str(target_name),
        "n_rows": len(model_features),
        "n_features": len(feature_names),
    }
    return pipeline, meta, params, extra_metrics


def train_clustering(feature_df, model_name, dataset_name):
    # Train clustering when no target is available
    model = build_model("clustering", model_name)
    preprocessor, numeric_cols, categorical_cols, dropped_cols = build_preprocessor(feature_df)
    feature_names = numeric_cols + categorical_cols
    if not feature_names:
        raise ValueError("No usable features left after preprocessing.")
    model_features = feature_df[feature_names].copy()
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

    pipeline.fit(model_features)
    cluster_labels = pipeline.named_steps["model"].labels_
    transformed_features = pipeline.named_steps["preprocessor"].transform(model_features)

    metric_name = "silhouette"
    metric_value = float(silhouette_score(transformed_features, cluster_labels)) if len(set(cluster_labels)) > 1 else -1.0

    meta = {
        "feature_names": feature_names,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "dropped_columns": dropped_cols,
        "target": None,
        "task": "clustering",
        "model_type": type(model).__name__,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "class_names": [],
        "dataset_name": dataset_name,
        "input_example": make_input_example(model_features),
    }

    params = {
        "dataset": dataset_name,
        "task": "clustering",
        "model_type": meta["model_type"],
        "target": "None",
        "n_rows": len(model_features),
        "n_features": len(feature_names),
    }
    return pipeline, meta, params, {}


def save_model_and_meta(model, meta, params, extra_metrics):
    # Save model and metadata for API
    if os.path.exists(MODEL_DIR):
        shutil.rmtree(MODEL_DIR)
    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # Log training info to MLflow
    mlflow.set_tracking_uri(Path(MLFLOW_DIR).resolve().as_uri())
    mlflow.set_experiment("mlops_mini")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metric(meta["metric_name"], meta["metric_value"])
        for metric_name, metric_value in extra_metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        mlflow.log_artifacts(MODEL_DIR, artifact_path="my_model")


def main():
    # Run end-to-end train flow
    args = parse_args()

    feature_df, target_series, target_name, loaded_task, dataset_name, class_names = load_input_data(
        args.csv, args.inline, args.dataset, args.target, args.task
    )
    task_name = loaded_task or args.task

    if task_name == "clustering":
        model, meta, params, extra_metrics = train_clustering(feature_df, args.model, dataset_name)
    else:
        model, meta, params, extra_metrics = train_supervised(
            feature_df, target_series, task_name, args.model, target_name, dataset_name, class_names
        )

    save_model_and_meta(model, meta, params, extra_metrics)

    print("task:", meta["task"])
    print("model:", meta["model_type"])
    print(f"{meta['metric_name']}: {meta['metric_value']:.4f}")
    print("model path:", MODEL_PATH)


if __name__ == "__main__":
    main()
