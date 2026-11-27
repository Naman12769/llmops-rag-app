from deepeval.synthesizer.synthesizer import Synthesizer
from gemini_embedder import GeminiEmbedding
from deepeval.synthesizer.config import (
    EvolutionConfig,
    FiltrationConfig,
    ContextConstructionConfig,
)
from deepeval.synthesizer.types import Evolution
from deepeval.models import OpenRouterModel,GeminiModel

from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv()

ROOT_PATH = Path(__file__).parent
DATASET_DIR = ROOT_PATH / "datasets"
DOCS_PATH = ROOT_PATH / "cleaned_transcripts"

DATASET_DIR.mkdir(exist_ok=True)

# api_key = os.getenv("OPENROUTER_API_KEY")
api_key=os.getenv("GEMINI_API_KEY")
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "600"

# Create OpenRouter model objects

# model = OpenRouterModel(
#     model="openai/gpt-4o-mini",
#     api_key=api_key,
#     base_url="https://openrouter.ai/api/v1",
#     temperature=0.2,
#     generation_kwargs={
#         "max_tokens": 500
#     }
# )

# critic_model = OpenRouterModel(
#     model="openai/gpt-4o-mini",
#     api_key=api_key,
#     base_url="https://openrouter.ai/api/v1",
#     temperature=0,
#     generation_kwargs={
#         "max_tokens": 500
#     }
# )



model = GeminiModel(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.2,
    generation_kwargs={
        "max_output_tokens": 500
    }
)

critic_model = GeminiModel(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0,
    generation_kwargs={
        "max_output_tokens": 500
    }
)


def get_docs_path(directory_path: Path | str) -> list[str]:
    directory_path = Path(directory_path)

    if directory_path.exists() and directory_path.is_dir():
        paths = directory_path.glob("*.txt")
        return [path.as_posix() for path in paths]

    return []


filtration_config = FiltrationConfig(
    synthetic_input_quality_threshold=0.1,
    max_quality_retries=2,
    critic_model=critic_model,
)

evolution_config = EvolutionConfig(
    num_evolutions=2,
    evolutions={
        Evolution.MULTICONTEXT: 0.1,
        Evolution.CONCRETIZING: 0.3,
        Evolution.CONSTRAINED: 0.4,
        Evolution.COMPARATIVE: 0.2,
    },
)

context_config = ContextConstructionConfig(
    critic_model=critic_model,
    embedder=GeminiEmbedding(
        model="gemini-embedding-001",
        api_key=api_key
    ),
    max_contexts_per_document=1,
    max_retries=5,
    context_quality_threshold=0.2,
)

synthesizer = Synthesizer(
    model=model,
    filtration_config=filtration_config,
    evolution_config=evolution_config,
)

print(get_docs_path(DOCS_PATH))
# print(context_config)

goldens = synthesizer.generate_goldens_from_docs(
    document_paths=get_docs_path(DOCS_PATH),
    context_construction_config=context_config,
    max_goldens_per_context=1,
)

print(goldens)

GOLDENS_DIR = DATASET_DIR / "goldens"
GOLDENS_DIR.mkdir(exist_ok=True, parents=True)

synthesizer.save_as(
    file_type="json",
    directory=GOLDENS_DIR.as_posix(),
    file_name="golden_dataset",
    # file_nae
)