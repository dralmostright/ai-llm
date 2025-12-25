import requests

def llm(prompt):
    return requests.post(
        "http://192.168.96.128:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    ).json()["response"]

question = "What is 45 * 19?"
prompt = f"Think step by step. Question: {question}"

print(llm(prompt))
