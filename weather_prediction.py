import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from tqdm import trange, tqdm
import time
import kagglehub  # to download Kaggle datasets

# ------------------------
# 1️⃣ Download Kaggle dataset
# ------------------------
dataset_path = "/Users/arshishikh/.cache/kagglehub/datasets/selfishgene/historical-hourly-weather-data/versions/2"
temp_file = os.path.join(dataset_path, "temperature.csv")
if not os.path.exists(temp_file):
    raise FileNotFoundError("temperature.csv not found! Check the dataset.")

df = pd.read_csv(temp_file)
cities = df.columns[1:]  # skip 'datetime'
print("Cities found:", cities)

# ------------------------
# 2️⃣ LSTM model
# ------------------------
class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1, output_size=1):
        super(LSTMForecaster, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# ------------------------
# 3️⃣ Train function with tqdm
# ------------------------
def train_model(model, sequence, epochs=200, lr=0.01):
    model.train()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X = sequence[:-1].unsqueeze(0)
    y = sequence[1:].unsqueeze(0)

    start_time = time.time()
    for epoch in trange(epochs, desc="Training", unit="epoch"):
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y[:, -1, :])
        loss.backward()
        optimizer.step()
    end_time = time.time()
    print(f"Training finished in {end_time - start_time:.2f} seconds | Final Loss: {loss.item():.6f}")
    return model

# ------------------------
# 4️⃣ Forecast function
# ------------------------
def predict_future_temps(sequence, last_time_str, steps=8):
    model = LSTMForecaster()
    model = train_model(model, sequence)

    model.eval()
    preds = []
    input_seq = sequence.unsqueeze(0)
    last_time = datetime.strptime(last_time_str, "%Y-%m-%d %H:%M:%S")

    for i in range(steps):
        with torch.no_grad():
            pred_norm = model(input_seq)
        pred = pred_norm.item() * sequence.std() + sequence.mean()
        preds.append({
            "datetime": (last_time + timedelta(hours=3 * (i + 1))).strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_temp": round(pred.item(), 2)
        })
        pred_norm_seq = pred_norm.unsqueeze(1)
        input_seq = torch.cat([input_seq, pred_norm_seq], dim=1)

    confidence = max(50, min(99.9, 100 - sequence.std()))
    return {"predicted_forecast_3hr": preds, "confidence_percent": confidence}

# ------------------------
# 5️⃣ Train & Predict for all cities
# ------------------------
all_results = {}

for city in cities:
    print(f"\nProcessing city: {city}")
    temps = df[city].dropna().values.astype(np.float32)
    mean_temp, std_temp = temps.mean(), temps.std()
    temps_norm = (temps - mean_temp) / std_temp
    sequence = torch.tensor(temps_norm, dtype=torch.float32).unsqueeze(-1)
    last_time = df['datetime'].iloc[-1]

    result = predict_future_temps(sequence, last_time, steps=8)
    all_results[city] = result

    # Plot historical + predicted
    historical_dates = pd.to_datetime(df['datetime'][:len(temps)])
    historical_temps = temps
    predicted_dates = [pd.to_datetime(d['datetime']) for d in result['predicted_forecast_3hr']]
    predicted_temps = [d['predicted_temp'] for d in result['predicted_forecast_3hr']]

    plt.figure(figsize=(12,5))
    plt.plot(historical_dates, historical_temps, label="Historical Temperature")
    plt.plot(predicted_dates, predicted_temps, 'r-o', label="Predicted Temperature")
    plt.xlabel("Datetime")
    plt.ylabel("Temperature (°C)")
    plt.title(f"{city} Forecast | Confidence: {result['confidence_percent']:.2f}%")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

print("\nAll forecasts completed!")
