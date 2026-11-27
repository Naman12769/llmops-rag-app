
from openai import OpenAI
from deepeval.models import DeepEvalBaseEmbeddingModel
import os


class OpenRouterEmbedding(DeepEvalBaseEmbeddingModel):

    def __init__(self, model="openai/text-embedding-3-small"):
        self.model = model
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.client = self.load_model()

    def load_model(self):
        return OpenAI(
            api_key=self.api_key,
            base_url="https://openrouter.ai/api/v1"
        )

    def embed_text(self, text: str) -> list[float]:

        response = self.client.embeddings.create(
            model=self.model,
            input=text
        )

        return response.data[0].embedding

    def embed_texts(self, texts: list[str]) -> list[list[float]]:

        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )

        return [
            item.embedding
            for item in sorted(response.data, key=lambda x: x.index)
        ]

    async def a_embed_text(self, text: str) -> list[float]:
        return self.embed_text(text)

    async def a_embed_texts(
        self, texts: list[str]
    ) -> list[list[float]]:
        return self.embed_texts(texts)

    def get_model_name(self):
        return self.model
