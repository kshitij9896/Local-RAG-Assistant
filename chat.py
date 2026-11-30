import ollama
import chromadb

# 1. Connect to the existing local ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="local_docs")

def retrieve_context(query, n_results=3):
    # Embed the user's question using the exact same model used during ingestion
    response = ollama.embed(model="nomic-embed-text", input=query)
    query_embedding = response["embeddings"][0]

    # Search ChromaDB for the closest matching chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    return chunks, metadatas

def ask_question(query):
    chunks, metadatas = retrieve_context(query)
    # --- DEBUG: Print retrieved chunks ---
    print("\n--- RETRIEVED CHUNKS ---")
    for i, chunk in enumerate(chunks):
        print(f"[Chunk {i+1} | {metadatas[i]['source']}]: {chunk[:200]}...\n")
    print("------------------------\n")

    # Combine retrieved chunks into a single context block
    context = "\n\n---\n\n".join(chunks)

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the provided context below. If the answer is not in the context, "
        "say 'I don't have enough information in the documents to answer that.'\n\n"
        f"Context:\n{context}"
    )

    # Stream the response from Ollama
    stream = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        stream=True,
    )

    print("\nAnswer: ", end="", flush=True)
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)
    print("\n")

    # Show which files the answer came from
    sources = sorted(set(meta["source"] for meta in metadatas))
    print(f"Sources: {', '.join(sources)}\n")

if __name__ == "__main__":
    print("Local RAG ready! Type 'exit' to quit.\n")
    while True:
        user_query = input("Ask a question: ").strip()
        if user_query.lower() in ("exit", "quit"):
            break
        if user_query:
            ask_question(user_query)