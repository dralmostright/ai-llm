class WeatherAgent:
    def __init__(self):
        self.memory = []
    
    def run(self, user):
        thought = self.think(user)
        action = self.act(thought)
        observation = self.observe(action)
        return observation

    def use_weather_tool(self, city):
        temp_weather_data = {
            "kathmandu" : "Cloudy, 10°C",
            "pokhara" : "Rainy, 15°C",
            "chitwan" : "Sunny, 25°C",
        }
        weather = temp_weather_data.get(city.lower(), "Weather data not available")
        return f"Weather in {city} : {weather} "
    
    def act(self, thought):
        try:
            if "weather" in thought.lower():
                city =thought.lower().split("weather")[-1].strip()
                return(self.use_weather_tool(city))
            else:
                return "Please start with 'weather' followed by the city name"
        except Exception as e:
            return f"Error : {e}"
    
    def observe(self, result):
        self.memory.append(result)
        return result
    
    def think(self, user):
        thought = f"User asked : {user}"
        return thought
    
if __name__ == "__main__":
    wagent = WeatherAgent()
    while True:
        user = input("User : ")
        if user.lower() in ["exit", "quit"]:
            break
        response = wagent.run(user)
        print(f"Agent : {response}")
    