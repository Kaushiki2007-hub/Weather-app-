from flask import Flask, request, jsonify, render_template
import requests
from datetime import datetime
import pytz

app = Flask(__name__)

OPENWEATHER_API_KEY = '84f42947e477493402e974a5e10c67b6'

def fetch_weather(city, units='metric'):
    base_url = "http://api.openweathermap.org/data/2.5/weather"
    params = {
        'q': city,
        'appid': OPENWEATHER_API_KEY,
        'units': units
    }
    response = requests.get(base_url, params=params)
    data = response.json()

    if response.status_code == 200:
        return {
            'city': city.title(),
            'temperature': data['main']['temp'],
            'feels_like': data['main']['feels_like'],
            'humidity': data['main']['humidity'],
            'pressure': data['main']['pressure'],
            'weather': data['weather'][0]['description'],
            'wind_speed': data['wind']['speed'],
            'visibility': data.get('visibility', 'N/A'),
            'sunrise': data['sys']['sunrise'],
            'sunset': data['sys']['sunset'],
            'icon': data['weather'][0]['icon']
        }
    else:
        return {
            'error': 'City not found or API error',
            'details': data.get('message', 'No details from API')
        }

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/weather', methods=['GET'])
def weather():
    city = request.args.get('city')
    units = request.args.get('units', 'metric')

    if not city:
        return jsonify({'error': 'Please provide a city parameter'}), 400

    result = fetch_weather(city, units)
    
    print("Weather fetch result:", result)

    return jsonify(result)


if __name__ == '__main__':
    app.config['JSONIFY_PRETTYPRINT_REGULAR'] = True
    app.run(debug=True)
