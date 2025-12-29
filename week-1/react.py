import requests

def llm(prompt):
    return requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    ).json()["response"]

question = "What is 45 * 19?"
prompt = f"Think step by step. Question: {question}"

print(llm(prompt))
