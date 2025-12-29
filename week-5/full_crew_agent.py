from sentence_transformers import SentenceTransformer
import numpy as np
import psycopg2
import json
import requests
from datetime import datetime, timedelta


ENV_DB="agentdb"
ENV_DB_USER="dbagent"
ENV_DB_PWD="agentai"
ENV_DB_HOST="192.168.96.128"
ENV_LLM_URL="http://localhost:11434/api/generate"
ENV_LLM_MODEL="mistral"
ENV_LLM_TIMEOUT=120

def llm(prompt, temp=0.7):
    response = requests.post(
        ENV_LLM_URL, 
        json={
            "prompt": prompt,
            "model":ENV_LLM_MODEL,
            "max_tokens": 300,
            "temperature": temp,
            "stream": False
        },
        timeout=ENV_LLM_TIMEOUT
    )
    response.raise_for_status()    
    result = response.json()
    return result["response"] 

class SharedMemory:
    def __init__(self):
        self.state = {}

    def write(self, key, value):
        self.state[key]=value

    def update(self, key, value):
        self.state[key]=value
        
    def read_all(self):
        return "\n".join(f"{k.upper()}: {v}" for k, v in self.state.items() if v)

class Agent:
    def __init__(self, role, responsibility,mem_key):
        self.role = role
        self.responsibility = responsibility
        self.mem_key = mem_key
        
    def act(self, task, memory=SharedMemory):
        prompt =f"""
        You are a member of a organization with below attributes:
        
        Role:
        {self.role}.
        
        Responsibility:
        {self.responsibility}
        
        Shared Memory:
        {memory.read_all()}
        
        Tasks:
        {task}
        
        You need to provide a clear and concise response based on above attribures but provide only your contribution.
        """
        
        output = llm(prompt)
        return output
    
class CriticAgent:
    def review(self, goal, memory: SharedMemory):
        prompt = f"""
        You are a critic agent.

        GOAL:
        {goal}

        CURRENT TEAM OUTPUT:
        {memory.read_all()}

        Return JSON ONLY:
        {{
        "success": true/false,
        "feedback": "what needs improvement"
        }}        
        """
        print(json.loads(llm(prompt)))
        return json.loads(llm(prompt))
    
class ManagerAgent:
    def __init__(self):
        self.memory = SharedMemory()

        self.product = Agent(
            "Product Manager",
            "Define MVP features and user needs.",
            "product"
        )
        self.engineer = Agent(
            "Engineer",
            "Design scalable and feasible architecture.",
            "tech"
        )
        self.marketing = Agent(
            "Marketing Lead",
            "Define positioning and go-to-market strategy.",
            "marketing"
        )

        self.critic = CriticAgent()

    def run(self, goal, max_retries=3):
        print(f"## GOAL: {goal}")

        for attempt in range(1, max_retries + 1):
            print(f"## Iteration {attempt}")

            print("## Product Agent working...")
            self.product.act("Define the MVP.", self.memory)

            print("## Engineer Agent working...")
            self.engineer.act("Design technical solution.", self.memory)

            print("## Marketing Agent working...")
            self.marketing.act("Define launch strategy.", self.memory)

            print("## Critic reviewing...")
            review = self.critic.review(goal, self.memory)

            if review["success"]:
                print("## Critic approved the solution.")
                return self.memory.state

            print("## Critic feedback:", review["feedback"])
            self.memory.write("critic_feedback", review["feedback"])

        return self.memory.state    
    
if __name__ == "__main__":
    print("Crew-Style Multi-Agent System\n")
    manager = ManagerAgent()

    while True:
        goal = input("Startup idea (or 'exit'): ")
        if goal.lower() == "exit":
            break

        result = manager.run(goal)
        print(result)

        print("\n FINAL SHARED MEMORY")
        for k, v in result.items():
            print(f"\n--- {k.upper()} ---\n{v}")

        print("\n" + "=" * 60 + "\n")