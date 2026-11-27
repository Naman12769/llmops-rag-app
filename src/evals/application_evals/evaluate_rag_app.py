from deepeval.metrics import (
  GEval,
  AnswerRelevancyMetric,
  FaithfulnessMetric,
  ContextualPrecisionMetric,
  ContextualRecallMetric,
  ContextualRelevancyMetric
)
from deepeval.evaluate import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case.llm_test_case import SingleTurnParams
from deepeval.dataset.dataset import EvaluationDataset
from deepeval.models import GeminiModel
import os 
from pathlib import Path

from deepeval.evaluate.configs import AsyncConfig,DisplayConfig,CacheConfig

from config.config import params_config

# load the evaluation params
evaluation_params = params_config.evaluation
async_params = evaluation_params.async_config
display_params = evaluation_params.display_config
evaluation_dataset_params = params_config.evaluation_dataset

gemini_model=GeminiModel(
  model=evaluation_params.judge_llm,
  api_key=os.getenv("GEMINI_API_KEY"),
  temperature=0
)
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "300"

recall=ContextualRecallMetric(model=gemini_model)
precision=ContextualPrecisionMetric(model=gemini_model)
contextual_relevancy=ContextualRelevancyMetric(model=gemini_model)
answer_relevancy=AnswerRelevancyMetric(model=gemini_model)
faithfullness=FaithfulnessMetric(model=gemini_model)


# define the custom metric
answer_correctness = GEval(
    name="answer correctness",
    evaluation_params=[SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.ACTUAL_OUTPUT],
    criteria="""Evaluate the LLM response based on correctness of answer. Compare
    the 'expected_output' with the 'actual_output'. Penalize wrong facts strictly""",
    rubric=[Rubric(score_range=(0,5), expected_outcome="Answer has incorrect facts"),
            Rubric(score_range=(6,9), expected_outcome="Answer is mostly correct but has minor differences"),
            Rubric(score_range=(10,10), expected_outcome=r"100% correct")],
    # verbose_mode=True,
    model=gemini_model
)

simple_explanation = GEval(
    name="simple explanation",
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
    evaluation_steps=[
        "Read the 'actual output' first and then the 'input'",
        "Check whether the response is simple and easy to understand or not",
        "Make sure the response has least number of technical jargons and is student friendly"
    ],
    rubric=[
        Rubric(score_range=(0,3), expected_outcome="Too Difficult"),
        Rubric(score_range=(4,7), expected_outcome="Slightly difficult"),
        Rubric(score_range=(8,9), expected_outcome="moderately simple"),
        Rubric(score_range=(10,10), expected_outcome="very simple")
    ],
    # verbose_mode=True,
    model=gemini_model
)

# define the dataset

def evaluate_app():
  ROOT_DIR=Path(__file__).parent.parent.parent.parent
  DATASET_DIR=(ROOT_DIR/"data"/"evaluation"/"eval_dataset"/evaluation_dataset_params.evaluation_dataset_filename).with_suffix(".json")

  if DATASET_DIR.exists():
    dataset=EvaluationDataset()
    dataset.add_test_cases_from_json_file(
      file_path=DATASET_DIR,
      input_key_name="input",
      actual_output_key_name="actual_output",
      expected_output_key_name="expected_output",
      retrieval_context_key_name="retrieval_context"
    )

    test_cases=dataset.test_cases
    evaluate(test_cases=test_cases,metrics=[recall,answer_relevancy,precision,faithfullness,contextual_relevancy,simple_explanation,answer_correctness],
    async_config=AsyncConfig(throttle_value=async_params.throttle_value,max_concurrent=async_params.max_concurrent),
    display_config=DisplayConfig(file_type="md",results_folder=(ROOT_DIR/"reports"/display_params.results_dir).as_posix(),file_output_dir=(ROOT_DIR/"reports"/display_params.report_dir).as_posix()),cache_config=CacheConfig(write_cache=False))

if __name__=="__main__":
  evaluate_app()
