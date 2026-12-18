import numpy as np
import pandas as pd


def bootstrap(values, repeats=1000, statistic=np.mean, seed=42):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        raise ValueError("Для Bootstrap нужно хотя бы два корректных значения")
    if repeats < 1:
        raise ValueError("Количество повторений должно быть положительным")

    rng = np.random.default_rng(seed)
    results = np.empty(repeats, dtype=float)

    for i in range(repeats):
        sample = rng.choice(values, size=len(values), replace=True)
        results[i] = statistic(sample)

    return results


def analyze_user_spending(dataframe, year=2025, repeats=1000, seed=42):
    required = {"user_id", "price", "quantity", "created_at"}
    missing = required.difference(dataframe.columns)
    if missing:
        raise ValueError(f"В датасете отсутствуют столбцы: {sorted(missing)}")

    work = dataframe.copy()
    work["created_at"] = pd.to_datetime(work["created_at"], errors="coerce")
    work["price"] = pd.to_numeric(work["price"], errors="coerce")
    work["quantity"] = pd.to_numeric(work["quantity"], errors="coerce")
    work = work.loc[work["created_at"].dt.year == year].copy()
    work = work.dropna(subset=["user_id", "price", "quantity"])
    work["amount"] = work["price"] * work["quantity"]

    user_totals = work.groupby("user_id")["amount"].sum().to_numpy(dtype=float)
    user_totals = user_totals[np.isfinite(user_totals)]

    if len(user_totals) < 2:
        raise ValueError(f"За {year} год найдено меньше двух пользователей с корректными данными")

    estimates = bootstrap(user_totals, repeats=repeats, statistic=np.mean, seed=seed)
    low, high = np.percentile(estimates, [2.5, 97.5])

    return {
        "year": year,
        "users_count": int(len(user_totals)),
        "purchases_count": int(len(work)),
        "mean": float(np.mean(user_totals)),
        "median": float(np.median(user_totals)),
        "ci_low": float(low),
        "ci_high": float(high),
        "repeats": int(repeats),
        "seed": int(seed),
    }
