from sqlite3.dbapi2 import Date

from flask import Flask, request, jsonify, render_template
import requests
from datetime import datetime
import pytz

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

    # Return only next 8 entries (next 24 hours, since 3-hour intervals)
    return jsonify({
        'city': data['city']['name'],
        'forecast': data['list'][:8]
    })

if __name__ == '__main__':
    app.config['JSONIFY_PRETTYPRINT_REGULAR'] = True
    app.run(debug=True)
