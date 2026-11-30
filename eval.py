import json
import time
import ollama
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="local_docs")

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:1b"  

def evaluate_both(ground_truth, answer, context):
    """Scores both Recall and Faithfulness in ONE LLM call."""
    prompt = f"""You are a strict RAG evaluator. Return ONLY JSON:
{{"recall": <0.0 to 1.0>, "faithfulness": <0.0 to 1.0>, "reason": "<1 short sentence>"}}

- recall: Does the Context contain the key facts from Ground Truth?
- faithfulness: Is EVERY claim in the Answer supported by the Context?

Ground Truth: {ground_truth}
Answer: {answer}
Context:
{context}"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0, "num_ctx": 2048, "num_predict": 120},
    )
    try:
        data = json.loads(response["message"]["content"])
        return (
            float(data.get("recall", 0.0)),
            float(data.get("faithfulness", 0.0)),
            data.get("reason", ""),
        )
    except Exception:
        return 0.0, 0.0, "Failed to parse judge JSON."

def main():
    start_total = time.time()
    with open("eval_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f, strict=False)

    # 1. Batch-embed all questions first (loads nomic-embed-text only ONCE)
    print(f"Embedding {len(dataset)} questions...", flush=True)
    questions = [item["question"] for item in dataset]
    embeddings = ollama.embed(model=EMBED_MODEL, input=questions)["embeddings"]

    recall_scores, faith_scores = [], []

    # 2. Run RAG + single-call Judge (keeps llama3.2 loaded continuously)
    for i, (item, q_emb) in enumerate(zip(dataset, embeddings), 1):
        t0 = time.time()
        q = item["question"]
        gt = item["ground_truth"]
        print(f"\n[{i}/{len(dataset)}] Evaluating: {q}", flush=True)

        results = collection.query(query_embeddings=[q_emb], n_results=3)
        chunks = results["documents"][0]
        context = "\n\n---\n\n".join(chunks)

        # Generate RAG answer
        rag_resp = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer using ONLY the context below. If not found, say "
                        "'I don't have enough information.'\n\n"
                        f"Context:\n{context}"
                    ),
                },
                {"role": "user", "content": q},
            ],
            options={"num_ctx": 2048, "num_predict": 150},
        )
        answer = rag_resp["message"]["content"].strip()

        # Single combined judge call
        recall, faith, reason = evaluate_both(gt, answer, context)
        recall_scores.append(recall)
        faith_scores.append(faith)

        print(f"  Answer:       {answer}")
        print(f"  Recall:       {recall:.2f} | Faithfulness: {faith:.2f} ({time.time() - t0:.1f}s)")
        print(f"  Judge Note:   {reason}")

    print("\n" + "=" * 45)
    print(f"AVG RETRIEVAL RECALL: {sum(recall_scores)/len(recall_scores):.2f}")
    print(f"AVG FAITHFULNESS:     {sum(faith_scores)/len(faith_scores):.2f}")
    print(f"TOTAL TIME:           {time.time() - start_total:.1f}s")
    print("=" * 45)

if __name__ == "__main__":
    main()