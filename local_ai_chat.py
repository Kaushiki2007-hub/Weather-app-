from gpt4all import GPT4All

# Load the local model (downloads if not present)
model = GPT4All("Meta-Llama-3-8B-Instruct.Q4_0.gguf")

# Start a chat session
with model.chat_session() as session:
    weather_info = {
        "temperature": 28,
        "weather_description": "sunny",
        "wind_speed": 5,
        "wind_direction": "NE"
    }

    prompt = f"""
You are a friendly weather assistant.
Current weather: {weather_info['temperature']}°C, {weather_info['weather_description']}.
Wind: {weather_info['wind_speed']} m/s, {weather_info['wind_direction']}.
User asks: How should I plan my day?
Answer in a friendly, human-readable way.
"""

    response = session.generate(prompt, max_tokens=150)
    print(response)
