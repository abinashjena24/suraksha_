from pathlib import Path
import fitz

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from langchain_ollama import OllamaEmbeddings

CIRCULARS_DIR = r"C:\my things\local llm\rag build\data\RBI"
CHROMA_DIR = r"C:\my things\local llm\rag build\chroma_db"
BATCH_SIZE = 100

embeddings = OllamaEmbeddings(model="nomic-embed-text")
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

# Step 1 — collect all chunks
docs = []
for pdf_path in Path(CIRCULARS_DIR).rglob("*.pdf"):
    try:
        pdf = fitz.open(str(pdf_path))
        text = "\n".join(page.get_text() for page in pdf)
        if not text.strip():
            print(f"Skipped (empty): {pdf_path.name}")
            continue
        chunks = splitter.create_documents(
            [text],
            metadatas=[{"source": pdf_path.name, "folder": pdf_path.parent.name}]
            * len(splitter.split_text(text)),
        )
        docs.extend(chunks)
        print(f"Chunked: [{pdf_path.parent.name}] {pdf_path.name} → {len(chunks)} chunks")
    except Exception as e:
        print(f"Error on {pdf_path.name}: {e}")

print(f"\nTotal chunks: {len(docs)}")
print(f"Embedding in batches of {BATCH_SIZE}...")

# Step 2 — embed in batches
vectorstore = None
for i in range(0, len(docs), BATCH_SIZE):
    batch = docs[i : i + BATCH_SIZE]
    print(
        f"  Batch {i//BATCH_SIZE + 1}/{(len(docs)-1)//BATCH_SIZE + 1} "
        f"({i}–{min(i+BATCH_SIZE, len(docs))} of {len(docs)})"
    )
    try:
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                batch, embeddings, persist_directory=CHROMA_DIR
            )
        else:
            vectorstore.add_documents(batch)
    except Exception as e:
        print(f"  ERROR on batch {i//BATCH_SIZE + 1}: {e}")
        print("  Restart ollama and run ingest.py again — it will skip already-embedded docs")
        break

print("\nDone!")