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

class Agent:
    def __init__(self, role, responsibility):
        self.role = role
        self.responsibility = responsibility
        
    def run(self, task, context=""):
        prompt =f"""
        You are a member of a organization with below attributes:
        
        Role:
        {self.role}.
        
        Responsibility:
        {self.responsibility}
        
        Context:
        {context}
        
        Tasks:
        {task}
        
        You need to provide a clear and concise response based on above attribures but provide only your contribution.
        """
        
        output = llm(prompt)
        return output
    

class CriticAgent:
    def review(self, goal, team_output):
        prompt = f"""
        You are a critic agent.

        GOAL:
        {goal}

        TEAM OUTPUT:
        {team_output}

        Identify weaknesses, risks, or missing elements.
        Return constructive feedback only.
        """
        return llm(prompt)  
    
class StartupTeamWithReflexion:
    def __init__(self):
        self.product = Agent(
            "Product Manager",
            "Define user needs and MVP scope."
        )
        self.engineer = Agent(
            "Engineer",
            "Ensure technical feasibility and stability."
        )
        self.marketing = Agent(
            "Marketing Lead",
            "Ensure market fit and growth potential."
        )
        self.critic = CriticAgent()

    def generate_plan(self, idea):
        product = self.product.act(
            "Define MVP features.", idea
        )
        engineer = self.engineer.act(
            "Review feasibility of MVP.", product
        )
        marketing = self.marketing.act(
            "Define launch strategy.", product
        )

        return f"""
        PRODUCT:
        {product}

        ENGINEERING:
        {engineer}

        MARKETING:
        {marketing}
        """

    def run(self, idea, max_iterations=3):
        print(f"\n Startup Idea: {idea}")

        draft = self.generate_plan(idea)

        for i in range(1, max_iterations + 1):
            print(f"\n Review Iteration {i}")

            feedback = self.critic.review(idea, draft)
            print("\n Critic Feedback:\n", feedback)

            revision_prompt = f"""
            Improve the following plan using the critic feedback.

            CRITIC FEEDBACK:
            {feedback}

            CURRENT PLAN:
            {draft}
            """
            draft = llm(revision_prompt)

        return draft     
    
if __name__ == "__main__":
    print("Critic & Revision Loops")

    system = StartupTeamWithReflexion()

    while True:
        idea = input("Startup idea (or 'exit'): ")
        if idea.lower() == "exit":
            break

        final_plan = system.run(idea)

        print("\nFINAL REFINED PLAN\n")
        print(final_plan)
        print("\n" + "=" * 60 + "\n")