from sentence_transformers import SentenceTransformer
import numpy as np
import psycopg2

model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text: str):
    return model.encode(text).tolist()

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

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
                CREATE EXTENSION IF NOT EXISTS vector;

                CREATE TABLE IF NOT EXISTS memory (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    embedding VECTOR(384),
                    priority INTEGER DEFAULT 1,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            self.conn.commit()

    def add_memory(self, text, mem_type, priority=1):
        embedding = get_embedding(text)

        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memory (content, memory_type, embedding, priority)
                VALUES (%s, %s, %s, %s)
                """,
                (text, mem_type, embedding, priority)
            )
            self.conn.commit()

    def search_memory(self, query, top_k=3):
        query_embedding = get_embedding(query)

        with self.conn.cursor() as cur:
            cur.execute("SELECT content, memory_type, embedding, priority FROM memory")
            rows = cur.fetchall()

        scored = []
        for content, mem_type, emb, priority in rows:
            score = cosine_similarity(query_embedding, emb) * priority
            scored.append((score, content, mem_type))

        scored.sort(reverse=True, key=lambda x: x[0])
        return scored[:top_k]

class PersonalAssistantAgent:
    def __init__(self):
        self.memory = PostgresMemory()

    def store(self, user_input):
        text = user_input.lower()

        if "i like" in text:
            self.memory.add_memory(user_input, "preference", priority=3)
            return "Preference saved."

        if "task" in text or "todo" in text:
            self.memory.add_memory(user_input, "task", priority=2)
            return "Task saved."

        if "note" in text:
            self.memory.add_memory(user_input, "note", priority=1)
            return "Note saved."

        return None

    def retrieve(self, user_input):
        results = self.memory.search_memory(user_input)

        if not results:
            return "I don't remember anything relevant."

        response = "Here’s what I remember:\n"
        for score, content, mem_type in results:
            response += f"- ({mem_type}) {content}\n"
        return response

    def run(self, user_input):
        stored = self.store(user_input)
        if stored:
            return stored
        return self.retrieve(user_input)

# ---------------- Main Loop ----------------
if __name__ == "__main__":
    agent = PersonalAssistantAgent()
    print("Welcome to Story Memory Agent! Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        story = agent.run(user_input)
        print("Agent:", story)