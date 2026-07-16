from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load Model
model = joblib.load("model/delivery_model.pkl")

traffic_encoder = joblib.load("model/traffic_encoder.pkl")
weather_encoder = joblib.load("model/weather_encoder.pkl")
vehicle_encoder = joblib.load("model/vehicle_encoder.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    distance = float(request.form["distance"])
    traffic = request.form["traffic"]
    weather = request.form["weather"]
    vehicle = request.form["vehicle"]
    prep = float(request.form["prep"])

    traffic = traffic_encoder.transform([traffic])[0]
    weather = weather_encoder.transform([weather])[0]
    vehicle = vehicle_encoder.transform([vehicle])[0]

    data = pd.DataFrame([[distance, traffic, weather, vehicle, prep]],
                        columns=["Distance","Traffic","Weather","Vehicle","Preparation_Time"])

    prediction = model.predict(data)[0]

    return render_template("result.html", prediction=round(prediction,2))


if __name__ == "__main__":
    app.run(debug=True)