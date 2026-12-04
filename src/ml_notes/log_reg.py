import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/gym_churn.csv")
df["freq_diff"] = (
    df["Avg_class_frequency_current_month"] - df["Avg_class_frequency_total"]
)

x = df.drop(columns=["Churn"])
y = df["Churn"]

x_train, x_val, y_train, y_val = train_test_split(
    x, y, random_state=42, test_size=0.2, stratify=y
)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_val_scaled = scaler.transform(x_val)

model = LogisticRegression(random_state=42)
model.fit(x_train_scaled, y_train)


y_pred = model.predict(x_val_scaled)
print(classification_report(y_val, y_pred))
