import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

# Mock dataset: hours worked, support (0=yes,1=no), AI fear (0=no,1=yes), burnout (0/1)
data = pd.DataFrame({
    "hours": [35, 40, 45, 50, 60, 65, 70, 55],
    "support": [0, 1, 0, 1, 0, 1, 1, 0],
    "ai_fear": [0, 1, 0, 0, 1, 0, 1, 0],
    "burnout": [0, 0, 0, 1, 1, 1, 1, 1]
})

X = data[["hours", "support", "ai_fear"]]
y = data["burnout"]

# Train logistic regression
model = LogisticRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "burnout_model.pkl")

print("Model trained and saved as burnout_model.pkl")