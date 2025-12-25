import numpy as np

# ---------------- Helper Functions ----------------
def fake_embedding(text):
    """
    Simulate embedding: convert text to a vector
    (In real implementation, use OpenAI or local LLM embeddings)
    """
    # Simple trick: map each char to int and take mean
    vec = np.array([ord(c) for c in text.lower() if c.isalpha()])
    if len(vec) == 0:
        return np.zeros(10)
    # Normalize length to 10
    vec = np.pad(vec, (0, max(0, 10-len(vec))))[:10]
    return vec / 100.0  # scale down

def cosine_similarity(vec1, vec2):
    if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
        return 0
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# ---------------- Story Memory Agent ----------------
class StoryMemoryAgent:
    def __init__(self):
        self.memory = []

    def add_story(self, story_text):
        embedding = fake_embedding(story_text)
        self.memory.append({"text": story_text, "embedding": embedding})

    def retrieve_last_story(self, query):
        """
        Find the most relevant story based on query using cosine similarity
        """
        query_vec = fake_embedding(query)
        if not self.memory:
            return None
        similarities = [cosine_similarity(query_vec, mem["embedding"]) for mem in self.memory]
        best_idx = int(np.argmax(similarities))
        return self.memory[best_idx]["text"]

    def generate_story(self, user_input):
        """
        Generate story or continuation
        """
        if "continue" in user_input.lower():
            last_story = self.retrieve_last_story(user_input)
            if last_story:
                continuation = last_story + " Then, the dragon discovered a hidden treasure."
                self.add_story(continuation)
                return continuation
            else:
                return "No previous story found to continue."
        else:
            # New story
            new_story = "Once upon a time, a brave dragon flew over the mountains..."
            self.add_story(new_story)
            return new_story

# ---------------- Main Loop ----------------
if __name__ == "__main__":
    agent = StoryMemoryAgent()
    print("Welcome to Story Memory Agent! Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        story = agent.generate_story(user_input)
        print("Agent:", story)
