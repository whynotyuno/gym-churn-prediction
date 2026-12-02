import optuna as op
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from catboost import CatBoostClassifier

df = pd.read_csv("data/gym_churn.csv")
df["freq_diff"] = (
    df["Avg_class_frequency_current_month"] - df["Avg_class_frequency_total"]
)
X = df.drop(columns="Churn")
y = df["Churn"]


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
    scores = cross_val_score(model, X, y, cv=skf, scoring="f1")
    return float(scores.mean())


# study = op.create_study(direction='maximize')
# study.optimize(objective, n_trials=20)
best_params = {
    "learning_rate": 0.023527609863764485,
    "depth": 8,
    "l2_leaf_reg": 9.28619778586738,
}
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from sklearn.metrics import roc_auc_score

final_model = CatBoostClassifier(**best_params, iterations=1000, random_seed=42, verbose=100)
final_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
final_model.save_model("model/catboost_churn.cbm")

proba = final_model.predict_proba(X_val)[:, 1]
auc = roc_auc_score(y_val, proba)
print(f"ROC-AUC: {auc:.4f}, Gini: {2 * auc - 1:.4f}")
