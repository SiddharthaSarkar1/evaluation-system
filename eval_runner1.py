from rag.agent import ask
import json

with open("eval_dataset.jsonl", "r", encoding="utf-8") as file:
    test_cases = [json.loads(line) for line in file]

    results = []

    for test_case in test_cases:
        question = test_case["question"]
        expected_answer = test_case["expected_answer"]

        print(f"\n Question: {question}")

        rag_result = ask(question)
        # rag_result = json.loads(rag_result)

        result = {
            "question": question,
            "expected_answer": expected_answer,
            "rag_answer": rag_result["answer"],
            "rag_context": rag_result["context"],
        }

        results.append(result)

        print(f"\n Answer: {rag_result['answer']}")

with open("results1.jsonl", "w", encoding="utf-8") as file:
    for result in results:
        file.write(json.dumps(result)+"\n")

print("\n Done results are saved to results1.jsonl")