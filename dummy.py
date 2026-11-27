
from gemini_embedder import GeminiEmbedding
import os

embedder = GeminiEmbedding(api_key=os.getenv("GOOGLE_GENAI_API_KEY"), model="gemini-embedding-001")

texts = [
    "What is RAG?",
    "RAG combines retrieval and generation.",
    "What is machine learning?"
]

vectors = embedder.embed_texts(texts)

print("Number of vectors:", len(vectors))
print("Embedding dimension:", len(vectors[0]))
print("First five values:", vectors[0][:5])

assert len(vectors) == len(texts)
assert all(len(v) == len(vectors[0]) for v in vectors)

print("Embedding test successful!")

# import inspect
# from deepeval.models import OpenRouterModel

# print(inspect.signature(OpenRouterModel))
# print(inspect.getsource(OpenRouterModel.__init__))