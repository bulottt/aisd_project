import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


FEATURES = ["quantity", "price", "total_amount"]


def iqr_mask(values):
    values = pd.to_numeric(values, errors="coerce")
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (values < lower) | (values > upper)


def find_purchase_anomalies(dataframe, top_k=10, n_estimators=100,
                            max_samples=256, contamination=0.01,
                            random_state=42):
    required = {"purchase_id", "quantity", "price"}
    missing = required.difference(dataframe.columns)
    if missing:
        raise ValueError(f"В датасете отсутствуют столбцы: {sorted(missing)}")
    if top_k < 1:
        raise ValueError("top_k должен быть положительным")

    work = dataframe.copy()
    work["quantity"] = pd.to_numeric(work["quantity"], errors="coerce")
    work["price"] = pd.to_numeric(work["price"], errors="coerce")
    work["total_amount"] = work["quantity"] * work["price"]
    work = work.dropna(subset=FEATURES).copy()

    if work.empty:
        raise ValueError("Нет корректных числовых данных для поиска аномалий")

    X = work[FEATURES]
    iqr_columns = []
    for feature in FEATURES:
        column = f"iqr_{feature}"
        work[column] = iqr_mask(X[feature])
        iqr_columns.append(column)
    work["iqr_flag"] = work[iqr_columns].any(axis=1)

    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=min(max_samples, len(X)),
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(X)

    # В sklearn низкий score_samples означает более необычную запись.
    # Инвертируем знак, чтобы высокий anomaly_score означал большую необычность.
    work["anomaly_score"] = -model.score_samples(X)
    work["label"] = model.predict(X)
    work["rank"] = work["anomaly_score"].rank(
        ascending=False, method="first"
    ).astype(int)

    columns = ["purchase_id", "quantity", "price", "total_amount",
               "anomaly_score", "label", "iqr_flag", "rank"]
    if "category" in work.columns:
        columns.insert(1, "category")

    top = work.nlargest(top_k, "anomaly_score")[columns].copy()
    top["purchase_id"] = top["purchase_id"].astype(str)
    top["quantity"] = top["quantity"].astype(int)
    top["price"] = top["price"].astype(float)
    top["total_amount"] = top["total_amount"].astype(float)
    top["anomaly_score"] = top["anomaly_score"].astype(float)
    top["label"] = top["label"].astype(int)
    top["iqr_flag"] = top["iqr_flag"].astype(bool)
    top["rank"] = top["rank"].astype(int)

    return {
        "rows_count": int(len(work)),
        "iqr_count": int(work["iqr_flag"].sum()),
        "isolation_forest_count": int((work["label"] == -1).sum()),
        "top": top.to_dict(orient="records"),
        "n_estimators": int(n_estimators),
        "max_samples": int(model.max_samples_),
        "contamination": float(contamination),
    }
