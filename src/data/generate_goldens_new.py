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
from config.config import params_config

# load golden dataset params
golden_params = params_config.golden_dataset

load_dotenv()

def generate_golden_dataset():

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
        model=golden_params.dataset_model,
        api_key=api_key,
        temperature=0.2,
    
    )

    critic_model = GeminiModel(
        model=golden_params.context_construction_config.context_critic_model,
        api_key=api_key,
        temperature=0,
    
    )


    def get_docs_path(directory_path: Path | str) -> list[str]:
        directory_path = Path(directory_path)

        if directory_path.exists() and directory_path.is_dir():
            paths = directory_path.glob("*.txt")
            return [path.as_posix() for path in paths]

        return []


    filtration_config = FiltrationConfig(
        synthetic_input_quality_threshold=golden_params.filtration_config.filtration_threshold,
        max_quality_retries=golden_params.filtration_config.max_quality_retries,
        critic_model=golden_params.filtration_config.filtration_critic_model,
    )

    evolution_config = EvolutionConfig(
        num_evolutions=golden_params.evolution_config.num_evolutions,
        evolutions={
            Evolution.MULTICONTEXT: golden_params.evolution_config.evolutions['multicontext'],
            Evolution.CONCRETIZING: golden_params.evolution_config.evolutions['concretizing'],
            Evolution.CONSTRAINED: golden_params.evolution_config.evolutions['constrained'],
            Evolution.COMPARATIVE: golden_params.evolution_config.evolutions['comparative'],
        },
    )

    context_config = ContextConstructionConfig(
        critic_model=critic_model,
        embedder=GeminiEmbedding(
            api_key=api_key,
            model="gemini-embedding-001"
        ),

        # Document chunking
        chunk_size=golden_params.context_construction_config.context_chunk_size,
        chunk_overlap=golden_params.context_construction_config.context_chunk_overlap,

        # Context selection
        min_contexts_per_document=1,
        max_contexts_per_document=golden_params.context_construction_config.max_contexts_per_document,

        # Context grouping
        min_context_length=1,
        max_context_length=2,

        # Quality thresholds
        context_quality_threshold=golden_params.context_construction_config.context_threshold,
        context_similarity_threshold=0.0,

        max_retries=golden_params.context_construction_config.max_context_retries,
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
        max_goldens_per_context=golden_params.max_goldens_per_context,
    )

    # print(goldens)

    GOLDENS_DIR = DATASET_DIR / "goldens"
    GOLDENS_DIR.mkdir(exist_ok=True, parents=True)

    synthesizer.save_as(
        file_type="json",
        directory=GOLDENS_DIR.as_posix(),
        file_name=golden_params.golden_dataset_filename,
        # file_nae
    )