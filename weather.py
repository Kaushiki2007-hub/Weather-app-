import requests

def get_weather(city, api_key):
    base_url = "http://api.openweathermap.org/data/2.5/weather"
    
    params = {
        'q': city,
        'appid': api_key,
        'units': 'metric'  # use 'imperial' for Fahrenheit
    }

    response = requests.get(base_url, params=params)
    data = response.json()

    if response.status_code == 200:
        temp = data['main']['temp']
        weather = data['weather'][0]['description']
        humidity = data['main']['humidity']
        print(f"\n📍 Weather in {city.title()}:")
        print(f"🌡️ Temperature: {temp}°C")
        print(f"☁️ Condition: {weather}")
        print(f"💧 Humidity: {humidity}%")
    else:
        print("❌ City not found or API error.")
        print("Error details:", data)


# 🔽 Main Program
api_key = "84f42947e477493402e974a5e10c67b6" 
city = input("Enter city name: ")
get_weather(city, api_key)
