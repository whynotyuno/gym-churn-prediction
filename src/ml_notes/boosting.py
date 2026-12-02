

import pandas as pd 
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report
from catboost import CatBoostClassifier

df = pd.read_csv("data/gym_churn.csv")
df["freq_diff"] = df["Avg_class_frequency_current_month"] - df["Avg_class_frequency_total"]

x = df.drop(columns=['Churn'])
y = df['Churn']

x_train, x_val, y_train, y_val = train_test_split(
    x, y, random_state=42, test_size=0.2, stratify=y
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model_cv = CatBoostClassifier(iterations=200, learning_rate=0.05, random_seed=42, verbose=0)
scores = cross_val_score(model_cv, x, y, cv=skf, scoring='f1')
print(scores.round(2))
print(scores.mean().round(2))

model_final = CatBoostClassifier(iterations=1000, learning_rate=0.05, random_state=42, verbose=100)
model_final.fit(x_train, y_train, eval_set=(x_val, y_val), early_stopping_rounds=50)
model_final.save_model("catboost_churn.cbm")


loaded_model = CatBoostClassifier()
loaded_model.load_model("catboost_churn.cbm")
print(loaded_model.predict(x_val))