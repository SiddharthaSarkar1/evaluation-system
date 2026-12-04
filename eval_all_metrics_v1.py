import json
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.models import OllamaModel

ollama_remote_base_url = "https://reentry-subject-mannish.ngrok-free.dev"

ollama_model = OllamaModel(
    model="gemma4:latest", base_url=ollama_remote_base_url, timeout=240
)

with open("results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file]

evaluated_results = []

for i, result in enumerate(results, start=1):
    print(f"\n Evaluating test {i}/{len(results)}")
    
    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["rag_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=[result["rag_context"] if result["rag_context"] else "None"],
    )

    answer_relevancy = AnswerRelevancyMetric(model=ollama_model, threshold=0.7)
    faithfulness = FaithfulnessMetric(model=ollama_model, threshold=0.7)
    context_relevancy = ContextualRelevancyMetric(model=ollama_model, threshold=0.7)
    correctness = GEval(
        model=ollama_model,
        name="Correctness",
        criteria=(
            "Determine whether the actual output is factually correct based on the expect output"
        ),
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
    )

    answer_relevancy.measure(test_case)
    faithfulness.measure(test_case)
    context_relevancy.measure(test_case)
    correctness.measure(test_case)

    evaluated_result = {
        **result,
        "answer_relevancy": answer_relevancy.score,
        "faithfulness": faithfulness.score,
        "context_relevancy": context_relevancy.score,
        "correctness": correctness.score,
    }

    evaluated_results.append(evaluated_result)

    print("Answer Relevancy: ", answer_relevancy.score)
    print("faithfulness: ", faithfulness.score)
    print("context_relvancy: ", context_relevancy.score)
    print("correctness: ", correctness.score)


with open("evaluated_results1.jsonl", "w", encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result) + "\n")

print("\nDone! Results saved to evaluated_results1.jsonl")
