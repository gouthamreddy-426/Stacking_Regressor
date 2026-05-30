import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import StackingRegressor

# Load Data
df = pd.read_csv("data/freelance_projects.csv")

X = df[
    [
        "complexity",
        "dev_hours",
        "features",
        "team_size",
        "client_level",
        "duration_months"
    ]
]

y = df["budget"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# Base Models
estimators = [
    ("rf", RandomForestRegressor(n_estimators=100)),
    ("gb", GradientBoostingRegressor())
]

# Stacking Model
model = StackingRegressor(
    estimators=estimators,
    final_estimator=LinearRegression()
)

# Train
model.fit(X_train_scaled, y_train)

# Save
pickle.dump(
    model,
    open("models/stacking_regressor.pkl", "wb")
)

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

print("Stacking Regressor Saved Successfully")