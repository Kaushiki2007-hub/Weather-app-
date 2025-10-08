import base64
import os
import random

from flask import Flask, request, jsonify, render_template
import requests
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
import sqlite3
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error

from sklearn.preprocessing import PolynomialFeatures
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

# Load once at app startup
from gpt4all import GPT4All
import os

model_path = os.path.abspath("./models/Llama-3.2-1B-Instruct-Q4_K_M.gguf")

model = GPT4All(model_name=model_path, allow_download=False)



app = Flask(__name__)

OPENWEATHER_API_KEY = '84f42947e477493402e974a5e10c67b6'
def deg_to_compass(deg):
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[round(deg / 45) % 8]

def fetch_weather(city, units='metric'):
    base_url = "http://api.openweathermap.org/data/2.5/weather"
    params = {
        'q': city,
        'appid': OPENWEATHER_API_KEY,
        'units': units
    }
    response = requests.get(base_url, params=params)
    data = response.json()
    print(data)

    if response.status_code == 200:
        return {
            'city': data['name'],  # use API name for accuracy
            'country': data['sys']['country'],  # add country here
            'temperature': data['main']['temp'],
            'feels_like': data['main']['feels_like'],
            'humidity': data['main']['humidity'],
            'pressure': data['main']['pressure'],
            'weather': data['weather'][0]['main'],
            'weather_description': data['weather'][0]['description'],
            'wind_speed': data['wind']['speed'],
            'wind_deg': data['wind']['deg'],
            'wind_direction': deg_to_compass(data['wind']['deg']),
            'visibility': data.get('visibility', 'N/A'),
            'sunrise': data['sys']['sunrise'],
            'sunset': data['sys']['sunset'],
            'cloud_coverage': data['clouds']['all'],
            'icon': data['weather'][0]['icon'],
            'timestamp': data['dt'],  # Add current weather timestamp for last updated
        }
    else:
        return {
            'error': 'City not found or API error',
            'details': data.get('message', 'No details from API')
        }

# ------------------ AI FEATURE 1: ML TEMPERATURE PREDICTION ------------------ #
def predict_temperature(past_temps):
    X = np.arange(len(past_temps)).reshape(-1, 1)
    y = np.array(past_temps)
    poly = PolynomialFeatures(2)
    X_poly = poly.fit_transform(X)
    model = LinearRegression().fit(X_poly, y)
    next_point = poly.transform([[len(past_temps)]])
    next_temp = model.predict(next_point)
    return round(float(next_temp[0]), 2)


# ------------------ AI FEATURE 2: SMART RECOMMENDATION ------------------ #
def ai_recommendation(weather):
    temp = weather['temperature']
    condition = weather['weather'].lower()
    humidity = weather['humidity']

    recommendation = []

    if 'rain' in condition:
        recommendation.append("Carry an umbrella ☔ and avoid outdoor plans.")
    if temp > 32:
        recommendation.append("It’s quite hot 🥵 — wear light clothes, stay hydrated 💧, and use sunscreen.")
    if temp < 15:
        recommendation.append("Bundle up! It’s chilly ❄️ — wear a jacket.")
    if 15 <= temp <= 32 and 'rain' not in condition:
        recommendation.append("Pleasant day 🌤️ — perfect for outdoor activities!")

    # Add humidity warnings
    if humidity > 80:
        recommendation.append("High humidity — take it easy outdoors.")

    return " ".join(recommendation) if recommendation else "Enjoy your day!"


# ------------------ AI FEATURE 3: AI COMFORT INDEX ------------------ #
def comfort_index(temp, humidity, wind_speed):
    # Heat index approximation formula for temps > 27°C
    if temp >= 27:
        heat_index = -8.784695 + 1.61139411 * temp + 2.338549 * humidity - 0.14611605 * temp * humidity \
                     - 0.01230809 * temp ** 2 - 0.01642482 * humidity ** 2 + 0.00221173 * temp ** 2 * humidity \
                     + 0.00072546 * temp * humidity ** 2 - 0.00000358 * temp ** 2 * humidity ** 2
        score = max(0, min(100, 100 - (heat_index - 24) * 2 - humidity * 0.1 - wind_speed * 0.5))
    else:
        score = max(0, min(100, 100 - abs(temp - 24) * 2 - humidity * 0.1 - wind_speed * 0.5))

    if score > 80:
        return f"Comfort Level: 😊 Excellent ({round(score)}%)"
    elif score > 60:
        return f"Comfort Level: 🙂 Good ({round(score)}%)"
    elif score > 40:
        return f"Comfort Level: 😐 Moderate ({round(score)}%)"
    else:
        return f"Comfort Level: 🥵 Uncomfortable ({round(score)}%)"


# ------------------ AI FEATURE 4: CHATBOT ------------------ #
def ai_chat(query, weather):
    q = query.lower()
    if "rain" in q:
        if "rain" in weather['weather_description']:
            return "Yes 🌧️, it's likely to rain. Don't forget your umbrella!"
        else:
            return "No rain expected ☀️, enjoy the clear skies."
    elif "temperature" in q:
        return f"Current temperature is {weather['temperature']}°C, feels like {weather['feels_like']}°C."
    elif "wind" in q:
        return f"Wind speed: {weather['wind_speed']} m/s, direction: {weather['wind_direction']}."
    elif "humidity" in q:
        return f"Humidity is around {weather['humidity']}%."
    elif "sunrise" in q:
        return f"Sunrise today is at {weather['sunrise']} local time."
    elif "sunset" in q:
        return f"Sunset today is at {weather['sunset']} local time."
    else:
        return "Please ask about rain, temperature, humidity, wind, sunrise, or sunset!"


# ------------------ AI FEATURE 5: FUN MOOD GENERATOR ------------------ #
def weather_mood(weather):
    condition = weather['weather'].lower()
    moods = {
        'rain': ["Cozy rainy vibes ☔", "Perfect day for coffee and a book ☕📖"],
        'clear': ["Bright and cheerful day ☀️", "Go outside and soak up the sun 🌞"],
        'cloud': ["Calm and cool clouds ☁️", "A reflective mood day 🌫️"],
        'snow': ["Winter wonderland ❄️", "Bundle up and enjoy the snowman mood ⛄"],
        'storm': ["Thunder drama ⚡", "Stay safe indoors 🏠"],
        'mist': ["Misty mystery 🌫️", "Time for some calm reflection 🌙"]
    }
    for key, val in moods.items():
        if key in condition:
            return random.choice(val)
    return "Enjoy the weather your way 🌎"



@app.route('/')
def home():
    return render_template('index3.html')

@app.route('/weather', methods=['GET'])
def weather():
    city = request.args.get('city')
    units = request.args.get('units', 'metric')

    if not city:
        return jsonify({'error': 'Please provide a city parameter'}), 400

    result = fetch_weather(city, units)

    print("Weather fetch result:", result)

    return jsonify(result)


@app.route('/forecast', methods=['GET'])
def forecast():
    city = request.args.get('city')
    units = request.args.get('units', 'metric')

    if not city:
        return jsonify({'error': 'City not provided'}), 400

    # Fetch forecast from OpenWeather
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {
        'q': city,
        'appid': OPENWEATHER_API_KEY,
        'units': units
    }
    res = requests.get(url, params=params)
    data = res.json()

    if res.status_code != 200 or 'list' not in data:
        return jsonify({'error': 'Failed to fetch forecast', 'details': data.get('message', 'Unknown error')}), 400

    forecast_list = data['list'][:8]  # next 24 hours (8 intervals)
    predicted_temps = predict_future_temps(forecast_list, steps=8, city=city, units=units)

    # Extract numeric values
    actuals = [f['main']['temp'] for f in forecast_list]
    predicted = [p['temp'] for p in predicted_temps]
    # Save chart and provide base64 for frontend embedding
    chart_path, chart_base64 = save_forecast_plot(predicted_temps, city)
    print("Forecast chart saved to:", chart_path)

    accuracy = prediction_accuracy(actuals, predicted)
    print("Prediction Accuracy:", accuracy)

    # Combine forecast + predicted temps for response
    combined = []
    for f, p in zip(forecast_list, predicted_temps):
        combined.append({
            'time': p['time'],
            'forecast_temp': f['main']['temp'],
            'predicted_temp': p['temp'],
            'lower_bound': p['lower'],
            'upper_bound': p['upper'],
            'weather_description': f['weather'][0]['description'],
            'icon': f['weather'][0]['icon']
        })

    return jsonify({
        'city': data['city']['name'],
        'country': data['city']['country'],
        'forecast_combined': combined,
        'accuracy': accuracy,
        'chart': chart_base64,
    })

@app.route('/weather_new', methods=['GET'])
def weather_new():
    city = request.args.get('city')
    units = request.args.get('units', 'metric')

    if not city:
        return jsonify({'error': 'Please provide a city'}), 400

    # Fetch current weather
    result = fetch_weather(city, units)
    if 'error' in result:
        return jsonify(result), 400

    # ----------------- AI ENHANCEMENTS ----------------- #
    now_hour = datetime.now().hour

    # Enhanced AI Recommendation
    recommendation = []

    temp = result['temperature']
    condition = result['weather'].lower()
    humidity = result['humidity']
    wind_speed = result['wind_speed']

    # Time-of-day suggestions
    if 6 <= now_hour <= 9:
        recommendation.append("Morning is ideal for jogging 🏃‍♂️")
    elif 17 <= now_hour <= 19:
        recommendation.append("Evening is good for a walk 🚶‍♀️")

    # Weather condition checks
    if 'rain' in condition:
        recommendation.append("Carry an umbrella ☔ and avoid outdoor plans.")
    if temp > 32:
        recommendation.append("It’s quite hot 🥵 — wear light clothes, stay hydrated 💧, and use sunscreen.")
    if temp < 15:
        recommendation.append("Bundle up! It’s chilly ❄️ — wear a jacket.")
    if 15 <= temp <= 32 and 'rain' not in condition:
        recommendation.append("Pleasant day 🌤️ — perfect for outdoor activities!")

    if humidity > 80:
        recommendation.append("High humidity — take it easy outdoors.")

    result['ai_recommendation'] = " ".join(recommendation) if recommendation else "Enjoy your day!"

    # Comfort Index with activity advice
    if temp >= 27:
        heat_index = -8.784695 + 1.61139411 * temp + 2.338549 * humidity - 0.14611605 * temp * humidity \
                     - 0.01230809 * temp ** 2 - 0.01642482 * humidity ** 2 + 0.00221173 * temp ** 2 * humidity \
                     + 0.00072546 * temp * humidity ** 2 - 0.00000358 * temp ** 2 * humidity ** 2
        score = max(0, min(100, 100 - (heat_index - 24) * 2 - humidity * 0.1 - wind_speed * 0.5))
    else:
        score = max(0, min(100, 100 - abs(temp - 24) * 2 - humidity * 0.1 - wind_speed * 0.5))

    if score > 80:
        result['comfort_index'] = f"Comfort Level: 😊 Excellent ({round(score)}%) — Perfect for jogging, outdoor sports, or walking pets 🐕"
    elif score > 60:
        result['comfort_index'] = f"Comfort Level: 🙂 Good ({round(score)}%) — Good for commuting or light outdoor activity 🚶‍♀️"
    elif score > 40:
        result['comfort_index'] = f"Comfort Level: 😐 Moderate ({round(score)}%) — Better to stay indoors or take precautions 🏠"
    else:
        result['comfort_index'] = f"Comfort Level: 🥵 Uncomfortable ({round(score)}%) — Avoid outdoor activity ⚠️"

    # Predicted Temperature (simple ML)
    result['predicted_temp'] = predict_temperature([temp - 1, temp, temp + 1])

    # Weather mood based on condition + time
    if 'rain' in condition and now_hour < 12:
        result['weather_mood'] = "Rainy morning vibes ☔🌧️"
    elif 'clear' in condition and 16 <= now_hour <= 19:
        result['weather_mood'] = "Beautiful sunset ahead 🌅"
    elif 'cloud' in condition:
        result['weather_mood'] = "Cloudy calm vibes ☁️"
    else:
        result['weather_mood'] = weather_mood(result)

    # Anomaly Detection
    result['anomaly_detection'] = anomaly_detection(temp, [{'main': {'temp': temp}}])

    # Alerts
    alerts = []
    if temp > 35:
        alerts.append("⚠️ High temperature today! Stay hydrated 🌞")
    if temp < 5:
        alerts.append("❄️ Freezing temperatures! Dress warmly 🧣")
    if wind_speed > 15:
        alerts.append("💨 Strong winds detected — be careful outdoors")
    if 'rain' in condition or 'storm' in condition:
        alerts.append("🌧️ Rain expected — carry umbrella or raincoat")

    result['alerts'] = alerts

    # Insight: Compare with historical average (simplified)
    historical_avg = 26  # You can fetch real historical data
    diff = round(temp - historical_avg, 1)
    if diff > 2:
        result['insight'] = "Today is hotter than usual 🌡️"
    elif diff < -2:
        result['insight'] = "Today is cooler than usual ❄️"
    else:
        result['insight'] = "Temperature is normal for this time of year 🌤️"

    # Log search
    log_search(city, 'weather_new')

    return jsonify(result)
@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    city = data.get('city')
    query = data.get('query')

    weather = fetch_weather(city)
    if 'error' in weather:
        return jsonify(weather), 400

    with model.chat_session() as session:
        prompt = f"""
        You are a friendly weather assistant.
        Current weather Conditions:{weather} 
        User asks: {query}
        Answer in friendly, human-readable way with 1–2 sentences with only practical advice. Do not include reasoning steps or prompt.
        """
        reply = session.generate(prompt, max_tokens=150)

    # Remove markdown headings like ## or ### from reply
    cleaned_reply = reply.replace('##', '').replace('###', '').strip()
    print(reply)

    print(cleaned_reply)
    return jsonify({'reply': cleaned_reply})

def get_historical_weather(city, hours=72, units='metric'):
    """Fetch past 'hours' of hourly weather using OpenWeather One Call API (requires lat/lon)."""
    # First, get city coordinates
    geo_url = "http://api.openweathermap.org/data/2.5/weather"
    geo_res = requests.get(geo_url, params={'q': city, 'appid': OPENWEATHER_API_KEY})
    geo_data = geo_res.json()
    if geo_res.status_code != 200:
        return []

    lat, lon = geo_data['coord']['lat'], geo_data['coord']['lon']
    historical_temps = []

    # OpenWeather 'timemachine' API allows one day per call
    for h in range(hours, 0, -24):
        dt = int((datetime.utcnow() - timedelta(hours=h)).timestamp())
        hist_url = f"https://api.openweathermap.org/data/2.5/onecall/timemachine"
        params = {'lat': lat, 'lon': lon, 'dt': dt, 'appid': OPENWEATHER_API_KEY, 'units': units}
        res = requests.get(hist_url, params=params)
        data = res.json()
        if 'hourly' in data:
            for hr in data['hourly']:
                historical_temps.append({'temp': hr['temp'], 'dt': datetime.fromtimestamp(hr['dt'])})
    return historical_temps


# --- Enhanced Temperature Prediction ---
def predict_future_temps(forecast_data, city, steps=8, units='metric'):
    historical = get_historical_weather(city, hours=72, units=units)
    temps = [h['temp'] for h in historical]
    times = [h['dt'] for h in historical]

    for f in forecast_data:
        temps.append(f['main']['temp'])
        times.append(
            datetime.strptime(f['dt_txt'], "%Y-%m-%d %H:%M:%S") if 'dt_txt' in f else datetime.fromtimestamp(f['dt']))

    if len(temps) < 10:
        # fallback
        return [{'time': (datetime.now() + timedelta(hours=i * 3)).strftime("%Y-%m-%d %H:%M"),
                 'temp': round(f['main']['temp'] + random.uniform(-2, 2), 2),
                 'lower': None, 'upper': None} for i, f in enumerate(forecast_data[:steps])]

    # Polynomial Regression
    X = np.arange(len(temps)).reshape(-1, 1)
    y = np.array(temps)
    poly = PolynomialFeatures(2)
    X_poly = poly.fit_transform(X)
    model = LinearRegression().fit(X_poly, y)

    # Residuals for confidence
    y_pred = model.predict(X_poly)
    residuals = y - y_pred
    sigma = np.std(residuals)

    future_X = poly.transform([[len(temps) + i] for i in range(steps)])
    predicted = model.predict(future_X)

    last_time = times[-1] if isinstance(times[-1], datetime) else datetime.fromtimestamp(times[-1])
    future_times = [last_time + timedelta(hours=3 * (i + 1)) for i in range(steps)]

    return [{
        'time': ft.strftime("%Y-%m-%d %H:%M"),
        'temp': round(float(p), 2),
        'lower': round(float(p - 2 * sigma), 2),
        'upper': round(float(p + 2 * sigma), 2)
    } for ft, p in zip(future_times, predicted)]

def prediction_accuracy(actuals, predicted):
    mae = mean_absolute_error(actuals, predicted)
    mse = mean_squared_error(actuals, predicted)  # squared=True by default
    rmse = np.sqrt(mse)  # compute RMSE manually
    mape = np.mean(np.abs((np.array(actuals) - np.array(predicted)) / np.array(actuals))) * 100
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

# --- Advanced Anomaly Detection ---
def anomaly_detection(current_temp, historical_data):
    """
    current_temp: float
    historical_data: list of dicts, each with {'main': {'temp': float}}
    """
    # Extract temperatures safely
    temps = []
    for f in historical_data:
        if isinstance(f, dict) and 'main' in f and 'temp' in f['main']:
            temps.append(f['main']['temp'])
        elif isinstance(f, (int, float)):
            temps.append(f)
        else:
            continue  # skip invalid entries

    if not temps:
        return "🌤️ Normal Temperature Range"

    avg = np.mean(temps)

    if current_temp > avg + 3:
        return "⚠️ Unusually Hot Day"
    elif current_temp < avg - 3:
        return "❄️ Unusually Cold Day"
    else:
        return "🌤️ Normal Temperature Range"


# --- Enhanced AI Chatbot ---
def ai_chat(query, weather, mood='cheerful', temp_advice=True):
    """
    Provide intelligent, mood-aware weather responses.
    """
    q = query.lower()
    desc = weather.get('weather_description', '').lower()
    temp = weather.get('main', {}).get('temp', None)

    reply = "Hmm, let me think 🤔..."

    # Weather-based responses
    if "rain" in q:
        if "rain" in desc or "drizzle" in desc:
            reply = "Absolutely 🌧️! Perfect time to cozy up with a hot drink!"
        else:
            reply = "Nope ☀️, skies are clear today."
    elif "temperature" in q or "hot" in q or "cold" in q:
        if temp is not None:
            anomaly = anomaly_detection(temp, weather.get('forecast_data', []))
            reply = f"Current temp: {temp}°C. {anomaly}"
        else:
            reply = "I don't have the temp info right now 😅."

    # Mood adaptation
    if mood == 'sarcastic':
        reply = reply.replace("Perfect", "Apparently 'perfect'").replace("cozy up", "just survive").replace(
            "Current temp", "So-called temp")

    # Extra AI tip
    if temp_advice and temp is not None:
        if temp > 30:
            reply += " 🌞 Stay hydrated!"
        elif temp < 10:
            reply += " 🧣 Bundle up!"

    return reply

def log_search(city, query_type='weather'):
    conn = sqlite3.connect('weather_ai.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        city TEXT, query_type TEXT, timestamp TEXT)''')
    c.execute("INSERT INTO logs (city, query_type, timestamp) VALUES (?, ?, ?)",
              (city, query_type, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit(); conn.close()
quotes = {
    "rain": ["Rain showers bring growth 🌧️", "Let the rain wash away the pain 🌦️"],
    "clear": ["Shine bright like the sun ☀️", "It’s a great day to smile 😄"],
}
def weather_quote(weather):
    for key, val in quotes.items():
        if key in weather['weather'].lower():
            return random.choice(val)
    return "Enjoy your day 🌍"

def save_forecast_plot(predicted_temps, city_name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import os
    import base64
    from io import BytesIO
    from datetime import datetime

    dates = [datetime.strptime(p['time'], "%Y-%m-%d %H:%M") for p in predicted_temps]
    temps = [p['temp'] for p in predicted_temps]

    lower = [p['lower'] if p['lower'] is not None else p['temp'] for p in predicted_temps]
    upper = [p['upper'] if p['upper'] is not None else p['temp'] for p in predicted_temps]

    plt.figure(figsize=(10,5))
    plt.plot(dates, temps, marker='o', label='Predicted')
    plt.fill_between(dates, lower, upper, color='lightblue', alpha=0.3, label='Confidence Interval')
    plt.title(f'Forecast - {city_name}')
    plt.xlabel('Time')
    plt.ylabel('Temperature (°C)')
    plt.legend()
    plt.grid(True)

    # Ensure folder
    os.makedirs('charts', exist_ok=True)
    path = f'charts/{city_name}_forecast.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()

    # Optional base64 for UI
    buffer = BytesIO()
    plt.savefig(buffer, format='png')
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode('utf-8')

    return path, img_base64

if __name__ == '__main__':
    app.config['JSONIFY_PRETTYPRINT_REGULAR'] = True
    app.run(debug=True)
