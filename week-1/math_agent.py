class MathAgent:
    def __init__(self):
        self.memory = []  # store past questions/answers

    def think(self, user_input):
        """
        Decide what action to take based on input
        """
        thought = f"User asked: {user_input}"
        return thought

    def act(self, thought):
        """
        Perform the action (call calculator)
        """
        try:
            # Extract the math expression from input
            # Simple approach: assume input is like "calculate 23*47"
            if "calculate" in thought.lower():
                expr = thought.lower().split("calculate")[-1].strip()
                result = eval(expr)  # basic Python calculation
                return f"Calculator Result: {result}"
            else:
                return "Please start with 'calculate' followed by your expression."
        except Exception as e:
            return f"Error in calculation: {e}"

    def observe(self, action_result):
        """
        Store result in memory and return it
        """
        self.memory.append(action_result)
        return action_result

    def run(self, user_input):
        thought = self.think(user_input)
        action_result = self.act(thought)
        observation = self.observe(action_result)
        return observation

# ==== main.py ====
if __name__ == "__main__":
    agent = MathAgent()
    print("Welcome to Math Solver Agent! Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        
        response = agent.run(user_input)
        print("Agent:", response)
