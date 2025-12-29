from sentence_transformers import SentenceTransformer
import numpy as np
import psycopg2
import json
import requests
from datetime import datetime, timedelta

# ---------------- Embeddings ----------------
model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text):
    return model.encode(text).tolist()

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ---------------- Long-Term Memory ----------------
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
                    strength FLOAT DEFAULT 1.0,
                    last_accessed TIMESTAMP DEFAULT NOW(),
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            self.conn.commit()

    def store(self, text, mem_type):
        emb = json.dumps(get_embedding(text))
        strength = 3.0 if mem_type == "preference" else 1.5
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO memory (content, memory_type, embedding, strength) VALUES (%s,%s,%s,%s)",
                (text, mem_type, emb, strength)
            )
            self.conn.commit()

    def search(self, query, mem_type=None):
        query_emb = get_embedding(query)
        with self.conn.cursor() as cur:
            if mem_type:
                cur.execute(
                    "SELECT id, content, embedding, strength FROM memory WHERE memory_type=%s",
                    (mem_type,)
                )
            else:
                cur.execute(
                    "SELECT id, content, embedding, strength FROM memory"
                )
            rows = cur.fetchall()

        scored = []
        for mem_id, content, emb_str, strength in rows:
            emb = np.array(json.loads(emb_str))
            score = cosine_similarity(query_emb, emb) * strength
            scored.append((score, mem_id, content))

        scored.sort(reverse=True)
        top = scored[:3]

        # Boost accessed memories
        with self.conn.cursor() as cur:
            for _, mem_id, _ in top:
                cur.execute(
                    "UPDATE memory SET strength = strength + 0.1, last_accessed = NOW() WHERE id=%s",
                    (mem_id,)
                )
            self.conn.commit()

        return [c for _, _, c in top]

    def decay_memories(self):
        with self.conn.cursor() as cur:
            cur.execute("UPDATE memory SET strength = strength * 0.95 WHERE last_accessed < NOW() - INTERVAL '1 day'")
            cur.execute("DELETE FROM memory WHERE strength < 0.3")
            self.conn.commit()

# ---------------- Short-Term Context ----------------
class ShortTermMemory:
    def __init__(self, max_len=5):
        self.max_len = max_len
        self.messages = []

    def add(self, text):
        self.messages.append(text)
        if len(self.messages) > self.max_len:
            self.messages.pop(0)

    def get_context(self):
        return "\n".join(self.messages)

# ---------------- Tool Planner ----------------
def plan_tool(user_input, context=""):
    prompt = f"""
You are an AI planner.
Decide which tool to call and return JSON ONLY.

TOOLS:
- store_memory
- search_memory

Use conversation context:
{context}

JSON FORMAT:
{{
  "tool": "...",
  "memory_type": "preference|task|note|question"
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
    return json.loads(response.json()["response"])

# ---------------- LLM Answer ----------------
def answer_with_memory(user_input, memories, context=""):
    memory_text = "\n".join(f"- {m}" for m in memories)
    prompt = f"""
Answer using ONLY the memories and conversation context.

CONTEXT:
{context}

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
    return response.json()["response"].strip()

# ---------------- Agent ----------------
class PersonalAssistantAgent:
    def __init__(self):
        self.memory = PostgresMemory()
        self.short_term = ShortTermMemory(max_len=5)

    def run(self, user_input):
        self.memory.decay_memories()
        self.short_term.add(f"User: {user_input}")

        context = self.short_term.get_context()
        plan = plan_tool(user_input, context=context)
        tool = plan["tool"]
        mem_type = plan["memory_type"]

        print(f"[DEBUG] Tool={tool}, Type={mem_type}")

        if tool == "store_memory":
            self.memory.store(user_input, mem_type)
            self.short_term.add(f"Agent: {mem_type.capitalize()} saved.")
            return f"{mem_type.capitalize()} saved."

        if tool == "search_memory":
            memories = self.memory.search(user_input, mem_type)
            if not memories:
                self.short_term.add("Agent: I don't remember anything relevant.")
                return "I don't remember anything relevant."
            response = answer_with_memory(user_input, memories, context)
            self.short_term.add(f"Agent: {response}")
            return response

        return "I’m unsure what to do."

# ---------------- Main ----------------
if __name__ == "__main__":
    agent = PersonalAssistantAgent()
    print("Day 6 Agent (Multi-Turn Context) running. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        print("Agent:", agent.run(user_input))
