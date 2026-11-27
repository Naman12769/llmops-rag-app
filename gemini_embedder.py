
from google import genai
from deepeval.models import DeepEvalBaseEmbeddingModel


class GeminiEmbedding(DeepEvalBaseEmbeddingModel):

    def __init__(
        self,
        api_key: str,
        model="gemini-embedding-001"
    ):
        self.model = model
        self.api_key = api_key
        self.client = self.load_model()

    def load_model(self):
        return genai.Client(api_key=self.api_key)

    def embed_text(self, text: str) -> list[float]:

        response = self.client.models.embed_content(
            model=self.model,
            contents=text
        )

        return response.embeddings[0].values

    def embed_texts(self, texts: list[str]) -> list[list[float]]:

        embeddings = []

        # Process in batches of 50
        for i in range(0, len(texts), 50):

            batch = texts[i:i + 50]

            response = self.client.models.embed_content(
                model=self.model,
                contents=batch
            )

            embeddings.extend([
                item.values for item in response.embeddings
            ])

        return embeddings

    async def a_embed_text(self, text: str) -> list[float]:
        return self.embed_text(text)

    async def a_embed_texts(
        self, texts: list[str]
    ) -> list[list[float]]:
        return self.embed_texts(texts)

    def get_model_name(self):
        return self.model
