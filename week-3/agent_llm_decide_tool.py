from sentence_transformers import SentenceTransformer
import numpy as np
import psycopg2
import json
import requests

# ---------------- Embeddings ----------------
model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text):
    return model.encode(text).tolist()

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ---------------- Memory ----------------
class PostgresMemory:
    def __init__(self):
        self.conn = psycopg2.connect(
            dbname="agentdb",
            user="dbagent",
            password="agentai",
            host="192.168.96.128",
            port="5432"
        )
        self._ensure_table()

    def _ensure_table(self):
        with self.conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS memory (
                    id SERIAL PRIMARY KEY,
                    content TEXT,
                    memory_type TEXT,
                    embedding TEXT,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            self.conn.commit()

    def add(self, text, mem_type):
        emb = json.dumps(get_embedding(text))
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO memory (content, memory_type, embedding) VALUES (%s,%s,%s)",
                (text, mem_type, emb)
            )
            self.conn.commit()

    def search(self, query, mem_type=None):
        query_emb = get_embedding(query)
        with self.conn.cursor() as cur:
            if mem_type:
                cur.execute(
                    "SELECT content, embedding FROM memory WHERE memory_type=%s",
                    (mem_type,)
                )
            else:
                cur.execute("SELECT content, embedding FROM memory")
            rows = cur.fetchall()

        scored = []
        for content, emb_str in rows:
            emb = np.array(json.loads(emb_str))
            score = cosine_similarity(query_emb, emb)
            scored.append((score, content))

        scored.sort(reverse=True)
        return [c for _, c in scored[:3]]

# ---------------- LLM Reasoning ----------------
def llm_decide_action(user_input):
    prompt = f"""
You are an AI planner.
Classify the user input and return JSON ONLY.

Possible intents:
- preference
- task
- note
- question

Possible actions:
- store
- retrieve

Return format:
{{
  "intent": "...",
  "action": "..."
}}

User input:
{user_input}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",  # Replace with your LLaMA API endpoint
        json={
            "prompt": prompt,
            "model":"mistral",
            "max_tokens": 200,
            "temperature": 0.7,
            "stream": False
        },
        timeout=120
    )
    response.raise_for_status()    

    result = response.json()
    return json.loads(result["response"])

# ---------------- LLM Reasoning ----------------
def llm_decide_tool(user_input):
    prompt = f"""
You are an AI agent.
Decide which tool to call and return JSON ONLY.

TOOLS:
1. store_to_memory (text, memory_type)
2. search_from_memory (text, memory_type)
3. answer_with_memory

RULES:
- If user states a preference/task/note → store_to_memory, however it its question it should be search_from_memory
- If user asks a question → search_from_memory

JSON FORMAT:
{{
  "tool": "...",
  "args": {{
    "text": "...",
    "memory_type": "preference|task|note|question"
  }}
}}

User input:
{user_input}
"""

    response = requests.post(
        "http://localhost:11434/api/generate", 
        json={
            "prompt": prompt,
            "model":"mistral",
            "max_tokens": 200,
            "temperature": 0.7,
            "stream": False
        },
        timeout=120
    )
    response.raise_for_status()    

    result = response.json()
    print(result)
    return json.loads(result["response"])

# ---------------- LLM Answer ----------------
def generate_answer(user_input, memories):
    memory_text = "\n".join(f"- {m}" for m in memories)
    prompt = f"""
Answer the question using ONLY the memories below.

MEMORIES:
{memory_text}

QUESTION:
{user_input}

ANSWER:
"""
    response = requests.post(
        "http://localhost:11434/api/generate",  # Replace with your LLaMA API endpoint
        json={
            "prompt": prompt,
            "model":"mistral",
            "max_tokens": 200,
            "temperature": 0.7,
            "stream": False
        },
        timeout=120
    )
    response.raise_for_status()    
    return response.json()["response"].strip()

# ---------------- Agent ----------------
class PersonalAssistantAgent:
    def __init__(self):
        self.memory = PostgresMemory()

    def run(self, user_input):
        plan = llm_decide_tool(user_input)
        tool = plan["tool"]
        args = plan["args"]

        print(f"[DEBUG] Tool={tool}, args={args}")

        if tool == "store_memory":
            self.memory.add(args["text"], args["memory_type"])
            return f"{args["memory_type"].capitalize()} saved."

        if tool == "search_from_memory":
            memories = self.memory.search(args["text"], args["memory_type"])
            if not memories:
                return "I don't remember anything relevant."
            return generate_answer(user_input, memories)

        return "I am not sure what to do."

# ---------------- Main ----------------
if __name__ == "__main__":
    agent = PersonalAssistantAgent()
    print("Your Personal Agent. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        print("Agent:", agent.run(user_input))
