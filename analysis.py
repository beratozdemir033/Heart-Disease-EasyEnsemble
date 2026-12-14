"""Eğitim verisiyle özellik ilişkileri ve tekrarlı etiket karıştırma analizi."""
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
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "heart_disease.csv"
RESULTS = ROOT / "results"
TARGET = "Heart Disease Status"
SEED = 42
PERMUTATION_REPEATS = 10


def build_model(X_train):
    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])
    model_params = {"n_estimators": 10, "sampling_strategy": "auto",
                    "replacement": False, "random_state": SEED, "n_jobs": -1}
    return Pipeline([("preprocess", prep),
                     ("classifier", EasyEnsembleClassifier(**model_params))])


def main():
    started = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
    X = data.drop(columns=[TARGET])
    y = (data[TARGET] == "Yes").astype(int)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    model = build_model(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Feature analyses and every permutation use training rows only.
    feature_rows, categorical_rates = [], []
    for column in X_train.columns:
        series = X_train[column]
        if pd.api.types.is_numeric_dtype(series):
            filled = series.fillna(series.median())
            mi_input = filled.to_numpy().reshape(-1, 1)
            mi = mutual_info_classif(mi_input, y_train, discrete_features=False, random_state=SEED)[0]
            association = float(spearmanr(filled, y_train).statistic)
            feature_rows.append({"feature": column, "type": "numeric", "mutual_information": float(mi),
                                 "target_association": association, "association_measure": "Spearman correlation"})
        else:
            filled = series.fillna("[gerçek boş]").astype(str)
            encoded, _ = pd.factorize(filled, sort=True)
            mi = mutual_info_classif(encoded.reshape(-1, 1), y_train,
                                     discrete_features=True, random_state=SEED)[0]
            rates = pd.DataFrame({"category": filled, "yes": y_train.to_numpy()}).groupby(
                "category", dropna=False)["yes"].agg(["mean", "count"]).reset_index()
            rates.insert(0, "feature", column)
            rates = rates.rename(columns={"mean": "yes_rate", "count": "rows"})
            categorical_rates.append(rates)
            difference = float(rates["yes_rate"].max() - rates["yes_rate"].min())
            feature_rows.append({"feature": column, "type": "categorical", "mutual_information": float(mi),
                                 "target_association": difference, "association_measure": "max-min Yes rate"})

    feature_table = pd.DataFrame(feature_rows).sort_values("mutual_information", ascending=False)
    feature_table.to_csv(RESULTS / "feature_relationships.csv", index=False, encoding="utf-8-sig")
    rates_table = pd.concat(categorical_rates, ignore_index=True)
    rates_table.to_csv(RESULTS / "categorical_disease_rates.csv", index=False, encoding="utf-8-sig")
    numeric_data = X_train.select_dtypes(include=np.number)
    correlation = numeric_data.corr(method="pearson")
    correlation.to_csv(RESULTS / "numeric_correlations.csv", encoding="utf-8-sig")

    # Mutual Information and categorical rate chart.
    top_mi = feature_table.head(15).sort_values("mutual_information")
    plt.figure(figsize=(8, 6)); plt.barh(top_mi["feature"], top_mi["mutual_information"])
    plt.xlabel("Mutual Information"); plt.title("Mutual Information (Eğitim Verisi)")
    plt.tight_layout(); plt.savefig(RESULTS / "mutual_information.png", dpi=150); plt.close()
    plt.figure(figsize=(12, 9)); plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Pearson korelasyonu"); plt.xticks(range(len(correlation)), correlation.columns, rotation=90, fontsize=7)
    plt.yticks(range(len(correlation)), correlation.columns, fontsize=7)
    plt.title("Correlation Heatmap (Sayısal Eğitim Özellikleri)")
    plt.tight_layout(); plt.savefig(RESULTS / "correlation_heatmap.png", dpi=160); plt.close()

    class_counts = y_train.value_counts().rename(index={0: "No", 1: "Yes"}).to_dict()
    true_oof = cross_val_predict(model, X_train, y_train, cv=cv,
                                 method="predict_proba", n_jobs=1)[:, 1]
    true_scores = {"average_precision": float(average_precision_score(y_train, true_oof)),
                   "roc_auc": float(roc_auc_score(y_train, true_oof))}
    permutation_rows = []
    for repeat in range(PERMUTATION_REPEATS):
        shuffled = y_train.sample(frac=1, random_state=SEED + repeat + 1).reset_index(drop=True)
        # X/y sıra hizasını korumak için y_train indeksi pozisyon sırasıyla eşleştirilir.
        shuffled.index = y_train.index
        scores = cross_val_predict(model, X_train, shuffled, cv=cv,
                                   method="predict_proba", n_jobs=1)[:, 1]
        permutation_rows.append({"repeat": repeat + 1,
            "average_precision": float(average_precision_score(shuffled, scores)),
            "roc_auc": float(roc_auc_score(shuffled, scores))})
    permutation = pd.DataFrame(permutation_rows)
    permutation.to_csv(RESULTS / "label_permutation_scores.csv", index=False, encoding="utf-8-sig")
    plt.figure(figsize=(8, 5))
    plt.scatter(np.zeros(len(permutation)), permutation["average_precision"], label="Karıştırılmış etiketler", color="#e28b44")
    plt.scatter([1], [true_scores["average_precision"]], label="Gerçek etiketler", color="#2674a6", s=70)
    plt.xticks([0, 1], [f"Karıştırılmış\n(n={PERMUTATION_REPEATS})", "Gerçek"])
    plt.ylabel("5-Fold OOF Average Precision"); plt.title("Label Permutation Comparison")
    plt.legend(); plt.tight_layout(); plt.savefig(RESULTS / "label_permutation_comparison.png", dpi=150); plt.close()

    summary = {
        "scope": "Tüm analizler yalnızca stratified 80% eğitim bölümünde; test verisi analize katılmadı.",
        "train_rows": len(y_train), "class_counts_train": class_counts,
        "positive_rate_train": float(y_train.mean()),
        "true_label_oof_5fold": true_scores,
        "permutation_repeats": PERMUTATION_REPEATS,
        "permuted_label_oof_mean": {"average_precision": float(permutation["average_precision"].mean()),
                                     "roc_auc": float(permutation["roc_auc"].mean())},
        "permuted_label_oof_std": {"average_precision": float(permutation["average_precision"].std(ddof=1)),
                                    "roc_auc": float(permutation["roc_auc"].std(ddof=1))},
        "top_mutual_information": feature_table.head(10).to_dict(orient="records"),
        "max_absolute_numeric_feature_correlation": float(correlation.abs().where(~np.eye(len(correlation), dtype=bool)).max().max()),
        "categorical_rate_file": "categorical_disease_rates.csv",
        "interpretation": "Etiket permütasyonu, eğitimdeki eşleşme bilgisinin katkısını rastgele etiketlerle kıyaslar. Gerçek AP permütasyon dağılımından belirgin biçimde yüksek değilse öğrenilebilir sinyal zayıf olabilir. Bu analiz veri setinin üretim yöntemini veya rastgele üretildiğini tek başına kanıtlamaz.",
        "elapsed_seconds": time.perf_counter() - started}
    (RESULTS / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"true_label_oof_5fold": true_scores,
        "permuted_label_oof_mean": summary["permuted_label_oof_mean"],
        "permuted_label_oof_std": summary["permuted_label_oof_std"],
        "top_mutual_information": summary["top_mutual_information"],
        "elapsed_seconds": summary["elapsed_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
