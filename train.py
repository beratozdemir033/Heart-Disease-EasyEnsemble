"""Sabit ayarlarla EasyEnsembleClassifier eğitimi ve değerlendirmesi."""
from pathlib import Path
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.ensemble import EasyEnsembleClassifier
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, ConfusionMatrixDisplay, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "heart_disease.csv"
RESULTS = ROOT / "results"
TARGET = "Heart Disease Status"
POSITIVE = "Yes"
SEED = 42
THRESHOLDS = {"default_0.50": 0.50, "previously_selected_0.32": 0.32}


def calculate_metrics(y_true, probabilities, threshold):
    """Eşikli ve eşikten bağımsız değerlendirme metriklerini hesapla."""
    predictions = (probabilities >= threshold).astype(int)
    accuracy = float(accuracy_score(y_true, predictions))
    precision = float(precision_score(y_true, predictions, zero_division=0))
    recall = float(recall_score(y_true, predictions, zero_division=0))
    f1 = float(f1_score(y_true, predictions, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, probabilities))
    average_precision = float(average_precision_score(y_true, probabilities))
    balanced_accuracy = float(balanced_accuracy_score(y_true, predictions))
    metrics = {"accuracy": accuracy, "precision": precision, "recall": recall,
               "f1_score": f1, "roc_auc": roc_auc,
               "average_precision": average_precision,
               "balanced_accuracy": balanced_accuracy}
    return metrics, predictions


def main():
    started = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
    X = data.drop(columns=[TARGET])
    y = (data[TARGET] == POSITIVE).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)

    numeric_columns = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [c for c in X_train.columns if c not in numeric_columns]
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric_columns),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_columns)
    ])

    # Önceki çalıştırmada seçilmiş parametreler korunur; yeni arama yapılmaz.
    model_params = {"n_estimators": 10, "sampling_strategy": "auto",
                    "replacement": False, "random_state": SEED, "n_jobs": -1}
    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", EasyEnsembleClassifier(**model_params))
    ])

    # Eğitim CV'si yalnızca karşılaştırma içindir; parametre araması yapılmaz.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_probabilities = cross_val_predict(model, X_train, y_train, cv=cv,
                                         method="predict_proba", n_jobs=1)[:, 1]
    cv_default, _ = calculate_metrics(y_train, cv_probabilities, 0.50)
    cv_selected, _ = calculate_metrics(y_train, cv_probabilities, 0.32)

    model.fit(X_train, y_train)
    test_probabilities = model.predict_proba(X_test)[:, 1]
    threshold_results = {}
    threshold_predictions = {}
    for name, threshold in THRESHOLDS.items():
        threshold_results[name], threshold_predictions[name] = calculate_metrics(
            y_test, test_probabilities, threshold)

    # Öğretmenin istediği ana metrics değişkeni: önceki seçilmiş 0.32 eşiği.
    accuracy = threshold_results["previously_selected_0.32"]["accuracy"]
    precision = threshold_results["previously_selected_0.32"]["precision"]
    recall = threshold_results["previously_selected_0.32"]["recall"]
    f1 = threshold_results["previously_selected_0.32"]["f1_score"]
    roc_auc = threshold_results["previously_selected_0.32"]["roc_auc"]
    balanced_accuracy = threshold_results["previously_selected_0.32"]["balanced_accuracy"]
    metrics = {"accuracy": accuracy, "precision": precision, "recall": recall,
               "f1_score": f1, "roc_auc": roc_auc,
               "average_precision": threshold_results["previously_selected_0.32"]["average_precision"],
               "balanced_accuracy": balanced_accuracy}

    baselines = {}
    for label, constant in [("Herkes No", 0), ("Herkes Yes", 1)]:
        prediction = np.full(len(y_test), constant)
        baselines[label] = {
            "accuracy": float(accuracy_score(y_test, prediction)),
            "precision": float(precision_score(y_test, prediction, zero_division=0)),
            "recall": float(recall_score(y_test, prediction, zero_division=0)),
            "f1_score": float(f1_score(y_test, prediction, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, prediction))}

    ebm_file = ROOT.parent / "results" / "cv_diagnostic_5fold.json"
    ebm_rows = json.loads(ebm_file.read_text(encoding="utf-8"))["results"]
    ebm_cv = next(row for row in ebm_rows if row["weighted"])
    elapsed = time.perf_counter() - started
    results = {
        "metrics": metrics, "threshold_results": threshold_results,
        "thresholds": THRESHOLDS, "model_params": model_params,
        "default_cv_metrics_threshold_0.50": cv_default,
        "training_cv_metrics_threshold_0.32": cv_selected,
        "easy_ensemble_cv_average_precision": cv_selected["average_precision"],
        "easy_ensemble_cv_roc_auc": cv_selected["roc_auc"],
        "ebm_cv": {k: ebm_cv[k] for k in ["average_precision", "roc_auc", "accuracy", "precision", "recall", "f1", "balanced_accuracy"]},
        "cv_note": "EasyEnsemble CV bu çalıştırmada aynı sabit ayarlarla hesaplandı. EBM CV değerleri EBM projesinin önceki kayıtlı eğitim CV sonucudur.",
        "baselines": baselines,
        "split": {"train_rows": len(y_train), "test_rows": len(y_test), "test_size": 0.20, "stratified": True, "random_state": SEED, "positive_class": "Yes"},
        "data_check": {"rows": len(data), "columns": len(data.columns), "class_counts": data[TARGET].value_counts().to_dict(), "true_missing_cells": int(data.isna().sum().sum()), "alcohol_literal_None_count": int((data["Alcohol Consumption"] == "None").sum()), "alcohol_true_missing_count": int(data["Alcohol Consumption"].isna().sum())},
        "elapsed_seconds": elapsed,
        "test_evaluation_limitation": "Aynı test bölümü önceki EBM projesinde görülmüştür; bağımsız/kör test sonucu değildir. Test sonuçlarından eşik seçilmemiştir."}
    (RESULTS / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    save_plots(y_train, y_test, threshold_predictions["previously_selected_0.32"],
               test_probabilities, threshold_results, baselines)
    print(json.dumps({"threshold_results": threshold_results, "cv_default": cv_default,
                      "cv_selected_threshold": cv_selected, "model_params": model_params,
                      "elapsed_seconds": elapsed}, ensure_ascii=False, indent=2))


def save_plots(y_train, y_test, selected_predictions, probabilities, threshold_results, baselines):
    ConfusionMatrixDisplay(confusion_matrix(y_test, selected_predictions),
                           display_labels=["No", "Yes"]).plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix (threshold 0.32)")
    plt.tight_layout(); plt.savefig(RESULTS / "confusion_matrix.png", dpi=150); plt.close()

    names = ["Model 0.50", "Model 0.32", "Herkes No", "Herkes Yes"]
    f1_values = [threshold_results["default_0.50"]["f1_score"],
                 threshold_results["previously_selected_0.32"]["f1_score"],
                 baselines["Herkes No"]["f1_score"], baselines["Herkes Yes"]["f1_score"]]
    plt.figure(figsize=(8, 4)); plt.bar(names, f1_values, color=["#6296bf", "#2674a6", "#999", "#bbb"])
    plt.ylabel("F1 Score"); plt.title("Model Performance"); plt.tight_layout()
    plt.savefig(RESULTS / "model_performance.png", dpi=150); plt.close()

    counts = pd.Series(y_train).map({0: "No", 1: "Yes"}).value_counts().reindex(["No", "Yes"])
    counts.plot(kind="bar", color=["#2674a6", "#e28b44"])
    plt.ylabel("Satır sayısı"); plt.title("Class Distribution (Eğitim)"); plt.tight_layout()
    plt.savefig(RESULTS / "class_distribution.png", dpi=150); plt.close()

    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title("ROC Curve"); plt.tight_layout(); plt.savefig(RESULTS / "roc_curve.png", dpi=150); plt.close()
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    plt.figure(); plt.plot(recall, precision); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall Curve"); plt.tight_layout()
    plt.savefig(RESULTS / "precision_recall_curve.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
