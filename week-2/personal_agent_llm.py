from sentence_transformers import SentenceTransformer
import numpy as np
import psycopg2
import json
import requests

# ---------------- Embedding Utilities ----------------
model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text: str):
    return model.encode(text).tolist()

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ---------------- Memory Storage ----------------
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
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    embedding TEXT,
                    priority INTEGER DEFAULT 1,
                    created_at TIMESTAMP DEFAULT NOW()
                );
                CREATE TABLE IF NOT EXISTS pmemory (
                    id SERIAL PRIMARY KEY,
                    category text not null unique,
                    priority_current Integer,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            self.conn.commit()

    def add_memory(self, text, mem_type, priority=1):
        embedding = json.dumps(get_embedding(text))
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memory (content, memory_type, embedding, priority)
                VALUES (%s, %s, %s, %s)
                """,
                (text, mem_type, embedding, priority)
            )
            self.conn.commit()

    def get_current_priority(self, category):
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT priority_current FROM pmemory WHERE category = %s",
                (category,)
            )
            row = cur.fetchone()
            return row[0] if row else 1

    def update_priority(self, category):
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO pmemory (category, priority_current)
                VALUES (%s, 1)
                ON CONFLICT (category)
                DO UPDATE SET priority_current = pmemory.priority_current + 1
                RETURNING priority_current
                """,
                (category,)
            )
            row = cur.fetchone()
            self.conn.commit()
            return row[0]

    def search_memory(self, query, top_k=3):
        query_embedding = get_embedding(query)

        q = query.lower()
        category = None

        if q.startswith("like"):
            category = "preference"
        elif q.startswith("task") or q.startswith("todo"):
            category = "task"
        elif q.startswith("note"):
            category = "note"
        elif q.startswith("fact"):
            category = "fact"


        if category is None:
            return []

        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT content, memory_type, embedding, priority
                FROM memory
                WHERE memory_type = %s
                ORDER BY priority DESC
                LIMIT %s
                """,
                (category, top_k)
            )
            rows = cur.fetchall()

        scored = []
        for content, mem_type, emb_str, priority in rows:
            try:
                emb = np.array(json.loads(emb_str), dtype=float)
            except:
                continue
            score = cosine_similarity(query_embedding, emb) * priority
            scored.append((score, content, mem_type))

        scored.sort(reverse=True, key=lambda x: x[0])
        return scored[:top_k]

# ---------------- LLM API Interaction ----------------
def generate_response_via_api(user_input, memories):
    """
    Generate response using LLaMA API based on user input and memories.
    """
    memory_text = "\n".join([f"- ({m[2]}) {m[1]}" for m in memories])
    prompt = f"""
    You are a helpful personal assistant. Use the memories below to answer the question. 
    If the answer is in the memories, respond using that information. 
    Do not make up any information. Keep the answer concise.

    MEMORIES:
    {memory_text}

    USER QUESTION:
    {user_input}

    ASSISTANT:
    """
    try:
        response = requests.post(
            "http://192.168.96.128:11434/api/generate",  # Replace with your LLaMA API endpoint
            json={
                "prompt": prompt,
                "model":"llama3.2",
                "max_tokens": 200,
                "temperature": 0.7,
                "stream": False
            },
            timeout=120
        )
        response.raise_for_status()    
        result = response.json()
        return result.get("response", "").strip()
    except requests.exceptions.RequestException as e:
        print("Error connecting to LLM API:", e)
        return "Sorry, I couldn't generate a response at this time."
    except ValueError as e:
        print("Error parsing API response:", e)
        return "Sorry, there was a problem reading the response."
# ---------------- Personal Assistant Agent ----------------
class PersonalAssistantAgent:
    def __init__(self):
        self.memory = PostgresMemory()

    def store(self, user_input):
        text = user_input.lower().strip()
        if text.endswith("?"):
            return None  # don't store questions

        if text.startswith("i like"):
            priority=self.memory.update_priority("preference")
            self.memory.add_memory(user_input, "preference", priority=priority)
            return "Preference saved."
        if text.startswith("task") or text.startswith("todo"):
            priority=self.memory.update_priority("task")
            self.memory.add_memory(user_input, "task", priority=priority)
            return "Task saved."
        if text.startswith("note"):
            priority=self.memory.update_priority("note")
            self.memory.add_memory(user_input, "note", priority=priority)
            return "Note saved."
        if text.startswith("fact"):
            priority=self.memory.update_priority("fact")
            self.memory.add_memory(user_input, "fact", priority=priority)            
            return "Note saved."
        return None

    def retrieve_and_generate(self, user_input):
        memories = self.memory.search_memory(user_input, top_k=3)
        if not memories:
            return "I don't remember anything relevant."
        return generate_response_via_api(user_input, memories)

    def run(self, user_input):
        stored = self.store(user_input)
        if stored:
            return stored
        return self.retrieve_and_generate(user_input)

# ---------------- Main Loop ----------------
if __name__ == "__main__":
    agent = PersonalAssistantAgent()
    print("Personal Assistant Agent running. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        response = agent.run(user_input)
        print("Agent:", response)
