from flask import Flask, request
import pandas as pd
import numpy as np
import torch
import os
import joblib
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

app = Flask(__name__)


#  Load & Prepare Data

DATA_PATH = "Food_Delivery_Times.csv"
MODEL_PATH = "tabnet_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODERS_PATH = "encoders.pkl"

df = pd.read_csv(DATA_PATH)
df.dropna(inplace=True)

target = "Delivery_Time_min"
categorical_cols = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
numerical_cols = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs"]
weather_options = df["Weather"].unique().tolist()
traffic_options = df["Traffic_Level"].unique().tolist()
time_options = df["Time_of_Day"].unique().tolist()
vehicle_options = df["Vehicle_Type"].unique().tolist()

# Encode categoricals
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Scale numeric columns
scaler = StandardScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

# Features & target
X = df.drop(columns=["Order_ID", target], errors='ignore').values.astype(np.float32)
y = df[target].values.astype(np.float32).reshape(-1, 1)


# Load Cached Model or Train

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(ENCODERS_PATH):
    print("✅ Loading cached model...")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoders = joblib.load(ENCODERS_PATH)
else:
    print("🚀 Training new TabNet model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = TabNetRegressor()
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        patience=20, max_epochs=200, batch_size=32,
        eval_metric=['rmse']
    )

    y_pred = model.predict(X_test).flatten()
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"\n📊 TabNet Results: MAE={mae:.2f} | RMSE={rmse:.2f}")

    # Cache model and preprocessors
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_encoders, ENCODERS_PATH)
    print("💾 Model and encoders saved!")


#  Flask Frontend

@app.route("/")
def home():
    def options_html(values):
        return "".join([f"<option>{v}</option>" for v in values])

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title> Food Delivery Time Predictor</title>
        <style>
            body {{
                font-family: 'Poppins', sans-serif;
                background: linear-gradient(135deg, #f6d365 0%, #fda085 100%);
                display: flex; justify-content: center; align-items: center;
                height: 100vh; margin: 0;
            }}
            .container {{
                background-color: white; padding: 40px; border-radius: 20px;
                box-shadow: 0px 10px 25px rgba(0,0,0,0.2); width: 400px;
            }}
            h2 {{ text-align: center; color: #333; }}
            select, input {{
                width: 100%; padding: 10px; margin: 10px 0;
                border-radius: 8px; border: 1px solid #ccc; font-size: 15px;
            }}
            button {{
                background-color: #f97316; color: white; padding: 10px;
                width: 100%; border: none; border-radius: 8px;
                font-size: 16px; cursor: pointer; transition: 0.3s;
            }}
            button:hover {{ background-color: #ea580c; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h2> Predict Food Delivery Time</h2>
            <form action="/predict" method="post">
                <label>Distance (km):</label>
                <input type="number" step="0.01" name="distance" required>

                <label>Weather:</label>
                <select name="weather">{options_html(weather_options)}</select>

                <label>Traffic Level:</label>
                <select name="traffic">{options_html(traffic_options)}</select>

                <label>Time of Day:</label>
                <select name="time">{options_html(time_options)}</select>

                <label>Vehicle Type:</label>
                <select name="vehicle">{options_html(vehicle_options)}</select>

                <label>Preparation Time (min):</label>
                <input type="number" name="prep_time" required>

                <label>Courier Experience (yrs):</label>
                <input type="number" name="experience" required>

                <button type="submit">Predict Delivery Time ⏱️</button>
            </form>
        </div>
    </body>
    </html>
    """


# Predict Route

@app.route("/predict", methods=["POST"])
def predict():
    distance = float(request.form["distance"])
    weather = request.form["weather"]
    traffic = request.form["traffic"]
    time_of_day = request.form["time"]
    vehicle = request.form["vehicle"]
    prep_time = float(request.form["prep_time"])
    experience = float(request.form["experience"])

    # Safe encoding
    def safe_transform(le, val):
        return le.transform([val])[0] if val in le.classes_ else 0

    weather_encoded = safe_transform(label_encoders["Weather"], weather)
    traffic_encoded = safe_transform(label_encoders["Traffic_Level"], traffic)
    time_encoded = safe_transform(label_encoders["Time_of_Day"], time_of_day)
    vehicle_encoded = safe_transform(label_encoders["Vehicle_Type"], vehicle)

    # Create numeric input and scale it
    X_new = pd.DataFrame([{
        "Distance_km": distance,
        "Weather": weather_encoded,
        "Traffic_Level": traffic_encoded,
        "Time_of_Day": time_encoded,
        "Vehicle_Type": vehicle_encoded,
        "Preparation_Time_min": prep_time,
        "Courier_Experience_yrs": experience
    }])

    X_new[numerical_cols] = scaler.transform(X_new[numerical_cols])
    prediction = model.predict(X_new.values.astype(np.float32))[0][0]

    return f"""
    <html>
    <body style="font-family:Poppins; text-align:center;
                 background:linear-gradient(135deg,#84fab0,#8fd3f4);
                 height:100vh; display:flex; flex-direction:column;
                 justify-content:center;">
        <h2>Estimated Delivery Time: ⏱️ <span style="color:#f97316;">{prediction:.2f} minutes</span></h2>
        <a href="/" style="margin-top:20px; text-decoration:none; color:white; background:#f97316;
           padding:10px 20px; border-radius:8px;">Go Back</a>
    </body>
    </html>
    """


# Run Flask App

if __name__ == "__main__":
    app.run(debug=True)
