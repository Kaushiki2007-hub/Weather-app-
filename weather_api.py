import random
from sqlite3.dbapi2 import Date

import numpy as np
from flask import Flask, request, jsonify, render_template
import requests
from datetime import datetime
import pytz
from sklearn.linear_model import LinearRegression
import sqlite3

from sklearn.preprocessing import PolynomialFeatures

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
    # next 8 entries (next 24 hours)
    next_forecast = data['list'][:8]

    # predicted future temps using your AI
    future_preds = predict_future_temps(next_forecast)

    print(future_preds)

    # Return only next 8 entries (next 24 hours, since 3-hour intervals)
    return jsonify({
        'city': data['city']['name'],
        'forecast': data['list'][:8],
        'predicted_temps': future_preds  # <-- add this

    })

@app.route('/weather_new', methods=['GET'])
def weather_New():
    city = request.args.get('city')
    units = request.args.get('units', 'metric')

    if not city:
        return jsonify({'error': 'Please provide a city'}), 400

    result = fetch_weather(city, units)
    if 'error' in result:
        return jsonify(result), 400

    # AI Enhancements
    result['ai_recommendation'] = ai_recommendation(result)
    result['comfort_index'] = comfort_index(result['temperature'], result['humidity'], result['wind_speed'])
    result['predicted_temp'] = predict_temperature([result['temperature'] - 1, result['temperature'], result['temperature'] + 1])
    result['weather_mood'] = weather_mood(result)
    result['anomaly_detection'] = anomaly_detection(result['temperature'], [{'main': {'temp': result['temperature']}}])

    print(result)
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

    reply = ai_chat(query, weather)
    return jsonify({'reply': reply})

def predict_future_temps(forecast_data):
    temps = [f['main']['temp'] for f in forecast_data]
    X = np.arange(len(temps)).reshape(-1, 1)
    y = np.array(temps)
    model = LinearRegression().fit(X, y)
    future_days = np.arange(len(temps), len(temps)+7).reshape(-1, 1)
    preds = model.predict(future_days)
    return [round(float(p), 2) for p in preds]

def anomaly_detection(temp, forecast_data):
    temps = [f['main']['temp'] for f in forecast_data]
    avg = np.mean(temps)
    if temp > avg + 3:
        return "⚠️ Unusually Hot Day"
    elif temp < avg - 3:
        return "❄️ Unusually Cold Day"
    else:
        return "🌤️ Normal Temperature Range"

def ai_chat(query, weather, mood='cheerful'):
    q = query.lower()
    if "rain" in q:
        if "rain" in weather['weather_description']:
            reply = "Absolutely 🌧️! Perfect day to sip chai and enjoy the drizzle!"
        else:
            reply = "Nope ☀️, clear skies today!"
    else:
        reply = "I'm not sure, but it’s a good day to smile 😄"

    if mood == 'sarcastic':
        reply = reply.replace("Perfect", "Apparently 'perfect'").replace("good day", "mediocre day")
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

if __name__ == '__main__':
    app.config['JSONIFY_PRETTYPRINT_REGULAR'] = True
    app.run(debug=True)
