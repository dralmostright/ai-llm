class MultiToolAgent:
    def __init__(self):
        self.state = {
            "last_story": None,
            "last_city": None,
            "history": []
        }

    # ---------------- Thought ----------------
    def think(self, user_input):
        thought = f"User input: {user_input}"
        return thought

    # ---------------- Action ----------------
    def act(self, thought):
        thought_lower = thought.lower()

        if "calculate" in thought_lower:
            return self.use_calculator(thought)
        elif "weather" in thought_lower:
            return self.use_weather_tool(thought)
        elif "story" in thought_lower or "tell me" in thought_lower:
            return self.use_story_tool(thought)
        else:
            return "I can help with calculations, weather info, or story generation. Try one of these!"

    # ---------------- Tools ----------------
    def use_calculator(self, thought):
        try:
            expr = thought.lower().split("calculate")[-1].strip()
            result = eval(expr)
            return f"Calculator Result: {result}"
        except Exception as e:
            return f"Calculator Error: {e}"

    def use_weather_tool(self, thought):
        city = thought.lower().split("weather")[-1].strip()
        self.state["last_city"] = city
        fake_weather_data = {
            "paris": "Sunny, 20°C",
            "new york": "Cloudy, 15°C",
            "tokyo": "Rainy, 18°C"
        }
        weather = fake_weather_data.get(city.lower(), "Weather data not available")
        return f"Weather in {city.title()}: {weather}"

    def use_story_tool(self, thought):
        if "continue" in thought.lower() and self.state["last_story"]:
            story = self.state["last_story"] + " Then, the dragon discovered a hidden treasure."
        else:
            story = "Once upon a time, a brave dragon flew over the mountains..."
        self.state["last_story"] = story
        return f"Story: {story}"

    # ---------------- Observation ----------------
    def observe(self, action_result):
        self.state["history"].append(action_result)
        return action_result

    # ---------------- Run Agent ----------------
    def run(self, user_input):
        thought = self.think(user_input)
        action_result = self.act(thought)
        observation = self.observe(action_result)
        return observation

if __name__ == "__main__":
    agent = MultiToolAgent()
    print("Welcome to Multi-Tool Agent! Type 'exit' to quit.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        response = agent.run(user_input)
        print("Agent:", response)
