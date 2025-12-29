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
        self.state = {
            "vision" :"",
            "product" : "",
            "tech" : "",
            "marketing" : "",
            "risks" : "",
        }

    def update(self, key, value):
        self.state[key]=value
        
    def read_all(self):
        return "\n".join(f"{k.upper()}: {v}" for k, v in self.state.items() if v)
        

class Agent:
    def __init__(self, role, responsibility, mem_key):
        self.role = role
        self.responsibility = responsibility
        self.mem_key = mem_key
        
    def run (self, task, memory : SharedMemory):
        prompt =f"""
        You are a member of a organization with below attributes:
        
        Role:
        {self.role}.
        
        Responsibility:
        {self.responsibility}
        
        Current Shared Memory:
        {memory.read_all()}
        
        Tasks:
        {task}
        
        You need to provide a clear and concise response based on above attribures but provide only your contribution.
        """
        
        output = llm(prompt)
        memory.update(self.mem_key, output)
    

class StartupTeam:
    def __init__(self):
        self.memory= SharedMemory()
        
        self.ceo = Agent(
            "CEO",
            "Define vision, delegate tasks and combine outputs.",
            "vision"
        )
        self.product = Agent(
            "Product Manager",
            "Define product features and user needs.",
            "product"
        )
        self.marketing = Agent(
            "Marking Menager",
            "Define positioning and go-to-market strategy.",
            "marketing"
        )
        self.engineer = Agent(
            "Engineer",
            "Propose technical architecture.",
            "tech"
        )
        self.critic = Agent(
            "Critic",
            "Review outputs and point out issues.",
            "risks"
        )
        
    def run(self, idea):
        print("What's Ceo doing...")
        self.ceo.run(f"Define a startup vision for : {idea}", self.memory)
        
        print("What's Product Manager doing...")
        self.product.run(f"Define core product features based on", self.memory)
        
        print("What's Engineer doing...")
        self.engineer.run(f"Propose a system architecture", self.memory)
        
        print("What's Marking Manager doing...")
        self.marketing.run(f"Define go-tomarket strategy", self.memory)
        
        print("What's Critic doing....")
        self.critic.run("Review the startup plan and point out risks", self.memory)
        
        return self.memory.state
        
if __name__ == "__main__":
    print("Multi-Agent Startup Team")
    team = StartupTeam()
    
    while True:
        idea = input("Startup Idea (or 'exit'):")
        if idea.lower() == "exit":
            break
        
        output = team.run(idea)
        
        print("FINAL OUTPUT")
        for k, v in output.items():
            print(f"\n--- {k.upper()} ---\n{v}")