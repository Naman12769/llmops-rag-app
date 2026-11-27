from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case.llm_test_case import LLMTestCase
# from dotenv import load_dotenv

# load the api keys
# load_dotenv()
from deepeval.models import GeminiModel
from dotenv import load_dotenv
import os

# load_dotenv()

# Configure Gemini as evaluation model
gemini_model = GeminiModel(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0
)

rag_input =  "What is boosting in machine learning and how does it work?"

actual_ouput = """Boosting is an ensemble technique that combines multiple weak learners to form a strong learner. 
It trains models sequentially, where each new model focuses on correcting the errors made by the previous ones. 
AdaBoost was one of the first popular boosting algorithms. Random Forests, on the other hand, build trees independently and 
average their results. Gradient Boosting uses gradient descent to minimize a loss function when adding new learners."""

# test case
test_case = LLMTestCase(
    input=rag_input,
    actual_output=actual_ouput
)

# metric
answer_relevancy = AnswerRelevancyMetric(verbose_mode=True,model=gemini_model)

# test the metric
answer_relevancy.measure(test_case=test_case)