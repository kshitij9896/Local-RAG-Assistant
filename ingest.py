import os
import ollama
import chromadb
from pypdf import PdfReader

# 1. Initialize local persistent ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="local_docs")

def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def ingest_docs(docs_folder="./docs"):
    for filename in os.listdir(docs_folder):
        if not filename.endswith(".pdf"):
            continue
        
        file_path = os.path.join(docs_folder, filename)
        print(f"Processing {filename}...")
        
        raw_text = load_pdf(file_path)
        chunks = chunk_text(raw_text)
        
        for i, chunk in enumerate(chunks):
            # Generate vector embedding using Ollama
            response = ollama.embed(model="nomic-embed-text", input=chunk)
            embedding = response["embeddings"][0]
            
            # Store in ChromaDB with unique ID and source metadata
            collection.upsert(
                ids=[f"{filename}_chunk_{i}"],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"source": filename, "chunk_index": i}]
            )
            
        print(f"Stored {len(chunks)} chunks from {filename}.")

if __name__ == "__main__":
    ingest_docs()
    print("Ingestion complete!")