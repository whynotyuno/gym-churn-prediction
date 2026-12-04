import numpy as np
import optuna as op
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

df = pd.read_csv("data/gym_churn.csv")
df["freq_diff"] = (
    df["Avg_class_frequency_current_month"] - df["Avg_class_frequency_total"]
)
X = df.drop(columns="Churn")
y = df["Churn"]

X_temp, X_test, y_temp, y_test = train_test_split(  # test - 15% of all
    X, y, test_size=0.15, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(  # val - 15% of all
    X_temp,
    y_temp,
    test_size=0.1765,
    random_state=42,
    stratify=y_temp,  # train - 70% of all
)


def objective(trial: op.Trial) -> float:
    params = {
        "iterations": 300,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "depth": trial.suggest_int("depth", 3, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
        "random_seed": 42,
        "verbose": 0,
    }

    model = CatBoostClassifier(**params)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_temp, y_temp, cv=skf, scoring="f1")
    return float(scores.mean())


# study = op.create_study(direction='maximize')
# study.optimize(objective, n_trials=20)

best_params = {
    "learning_rate": 0.04429355497966508,
    "depth": 8,
    "l2_leaf_reg": 5.595541613489828,
}

final_model = CatBoostClassifier(
    **best_params, iterations=1000, random_seed=42, verbose=100
)
final_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
final_model.save_model("model/catboost_churn.cbm")


proba = final_model.predict_proba(X_test)[:, 1]
proba_val = final_model.predict_proba(X_val)[:, 1]
auc = roc_auc_score(y_test, proba)
y_pred = final_model.predict(X_test)
pr_auc = average_precision_score(y_test, proba)
brier = brier_score_loss(y_test, proba)

LTV_SAVED = 15000
OFFER_COST = 2000
RETENTION_RATE = 0.4
max_profit = float("-inf")


def calc_profit(y_true, proba, thresh: float) -> float:
    preds = (proba >= thresh).astype(int)
    _tn, fp, _fn, tp = confusion_matrix(y_true, preds).ravel()
    profit = tp * (LTV_SAVED * RETENTION_RATE - OFFER_COST) - fp * OFFER_COST
    return float(profit)


for thresh in np.arange(0.1, 0.9, 0.05):
    profit = calc_profit(y_val, proba_val, thresh)
    if profit >= max_profit:
        max_profit = profit
        best_thresh = round(float(thresh), 2)

profit_default = calc_profit(y_test, proba, 0.5)
profit_optimal = calc_profit(y_test, proba, best_thresh)

print(f"Оптимальный порог (val): {best_thresh}")
print(f"Выгода на test при пороге 0.5: {profit_default:,.0f} ₽")
print(f"Выгода на test при пороге {best_thresh}: {profit_optimal:,.0f} ₽")

print(f"ROC-AUC: {auc:.4f}, Gini: {2 * auc - 1:.4f}")
print(f"PR-AUC: {pr_auc:.4f}, Brier Score: {brier:.4f}")
print(classification_report(y_test, y_pred))
# print("Лучшие параметры:", best_params)
