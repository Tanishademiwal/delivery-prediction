import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

# Load dataset
df = pd.read_csv("data/food.csv")

# Encode categorical columns
le_traffic = LabelEncoder()
le_weather = LabelEncoder()
le_vehicle = LabelEncoder()

df["Traffic"] = le_traffic.fit_transform(df["Traffic"])
df["Weather"] = le_weather.fit_transform(df["Weather"])
df["Vehicle"] = le_vehicle.fit_transform(df["Vehicle"])

# Features
X = df[["Distance","Traffic","Weather","Vehicle","Preparation_Time"]]

# Target
y = df["Delivery_Time"]

# Train Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X,y)

# Create model folder
os.makedirs("model", exist_ok=True)

# Save model and encoders
joblib.dump(model,"model/delivery_model.pkl")
joblib.dump(le_traffic,"model/traffic_encoder.pkl")
joblib.dump(le_weather,"model/weather_encoder.pkl")
joblib.dump(le_vehicle,"model/vehicle_encoder.pkl")

print("Model Trained Successfully!")