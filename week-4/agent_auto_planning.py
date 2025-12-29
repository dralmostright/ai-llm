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

def call_llm(prompt, temp=0.7):
    response = requests.post(
        ENV_LLM_URL, 
        json={
            "prompt": prompt,
            "model":ENV_LLM_MODEL,
            "max_tokens": 200,
            "temperature": temp,
            "stream": False
        },
        timeout=ENV_LLM_TIMEOUT
    )
    response.raise_for_status()    
    result = response.json()
    return result["response"]  

# ================= PLANNER =================
def plan_tasks(goal):
    prompt = f"""
You are a planning agent.

Break the goal into clear, ordered steps.
Return JSON ONLY.

FORMAT:
{{
  "steps": ["step 1", "step 2", "step 3"]
}}

GOAL:
{goal}
"""
    return json.loads(call_llm(prompt))

# ================= EXECUTOR =================
def execute_step(step):
    print(f"→ Executing: {step}")

    step = step.lower()

    if "search" in step:
        return "Found relevant information."

    if "analyze" in step:
        return "Analysis completed."

    if "summarize" in step or "answer" in step:
        return "Final answer prepared."

    return "Step executed."

# ================= CRITIC (SELF-REFLECTION) =================
def self_reflect(goal, execution_log):
    prompt = f"""
You are a critic agent.

Check whether the execution satisfies the goal.

GOAL:
{goal}

EXECUTION LOG:
{execution_log}

Return JSON ONLY:
{{
  "success": true/false,
  "reason": "short reason"
}}
"""
    return json.loads(call_llm(prompt))

# ================= AUTONOMOUS LOOP =================
def autonomous_run(goal, max_retries=3):
    print(f"\n🎯 Goal: {goal}")

    for attempt in range(1, max_retries + 1):
        print(f"\n🌀 Attempt {attempt}")

        plan = plan_tasks(goal)
        steps = plan["steps"]

        print("\n📋 Plan:")
        for i, step in enumerate(steps, 1):
            print(f"{i}. {step}")

        execution_log = []

        print("\n⚙️ Executing plan...\n")
        for step in steps:
            result = execute_step(step)
            execution_log.append(result)

        print("\n🔍 Self-reflection...")
        reflection = self_reflect(goal, execution_log)

        if reflection["success"]:
            print("✅ Success!")
            return execution_log

        print("❌ Failed:", reflection["reason"])
        print("🔁 Retrying with a new plan...")

    return ["Failed after maximum retries."]

# ================= MAIN =================
if __name__ == "__main__":
    print("Week 4 - Day 3: Retry & Error Recovery Agent")
    print("Type 'exit' to quit.\n")

    while True:
        goal = input("User Goal: ")
        if goal.lower() in ["exit", "quit"]:
            break

        results = autonomous_run(goal)

        print("\n🧾 Final Output:")
        for r in results:
            print("-", r)

        print("\n" + "=" * 60 + "\n")
