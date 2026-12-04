from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import OllamaModel

test_case = LLMTestCase(
    input="Where do penguins live?",
    actual_output="Penguins live in the Southern Hemisphere, including the icy coasts of Antarctica, the cool shores of South America and southern Africa, and even the Galapagos Islands near the equator.",
    retrieval_context=[
        "Penguins are flightless seabirds that are specially adapted for life in the Southern Hemisphere. Although people often associate them only with Antarctica, penguins live in a wide range of environments, including the icy coasts of Antarctica, the cool shores of South America and southern Africa, and even the Galapagos Islands near the equator."
    ],
)

ollama_remote_base_url = "https://reentry-subject-mannish.ngrok-free.dev"

ollama_model = OllamaModel(
    model="gemma4:latest", base_url=ollama_remote_base_url, timeout=240
)

metric = ContextualRelevancyMetric(
    model=ollama_model, threshold=0.7  # anything above 0.7 is good else bad
)

metric.measure(test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)
print("Passed: ", metric.is_successful())
