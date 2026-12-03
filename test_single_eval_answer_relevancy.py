import os
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "240"

from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import OllamaModel

test_case = LLMTestCase(
    input="What do Penguins eat?",
    actual_output=("Penguins primarily feed on marine animals such as krill and tiny fish")
)

ollama_remote_base_url = "https://reentry-subject-mannish.ngrok-free.dev"

ollama_model = OllamaModel(
    model="gemma4:latest",
    base_url=ollama_remote_base_url,
    timeout=240
)

metric = AnswerRelevancyMetric(
    model=ollama_model,
    threshold=0.7
    )

metric.measure(test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)
print("Passed: ", metric.is_successful())