from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

app = FastAPI(
    title="SuRaksha RAG API",
    description="AI-Powered Compliance Digital Twin for Indian Banking",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CHROMA_DIR = r"C:\my things\local llm\rag build\chroma_db"

embeddings  = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
retriever   = vectorstore.as_retriever(search_kwargs={"k": 5})
llm         = OllamaLLM(model="qwen2.5:14b", temperature=0)

prompt = PromptTemplate.from_template("""You are a banking compliance expert for Indian banks.
Use ONLY the context below (from RBI circulars) to answer.
If the answer is not in the context, say "Not found in circulars."
Always cite the circular filename when you answer.

Context:
{context}

Question: {question}

Answer:""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

class Query(BaseModel):
    question: str

@app.get("/")
def root():
    return {
        "product": "SuRaksha",
        "description": "AI-Powered Compliance Digital Twin for Banking",
        "status": "running",
        "endpoints": {
            "ask": "POST /ask",
            "health": "GET /health",
            "docs": "GET /docs"
        }
    }

@app.get("/health")
def health():
    return {"status": "ok", "model": "qwen2.5:14b", "embeddings": "nomic-embed-text"}

@app.post("/ask")
def ask(q: Query):
    docs = retriever.invoke(q.question)
    answer = chain.invoke(q.question)
    sources = [
        {
            "file": doc.metadata.get("source", "unknown"),
            "folder": doc.metadata.get("folder", "unknown")
        }
        for doc in docs
    ]
    # deduplicate sources
    seen = set()
    unique_sources = []
    for s in sources:
        key = s["file"]
        if key not in seen:
            seen.add(key)
            unique_sources.append(s)

    return {
        "question": q.question,
        "answer": answer,
        "sources": unique_sources,
        "source_count": len(unique_sources)
    }

@app.post("/extract-obligations")
def extract_obligations(q: Query):
    """Extract compliance obligations from a topic or circular reference."""
    obligation_prompt = f"""You are a compliance officer analyzing RBI circulars.
    Extract specific compliance obligations related to: {q.question}
    
    For each obligation found, provide:
    1. The obligation text
    2. Who it applies to
    3. Deadline if mentioned
    4. Penalty if mentioned
    
    Be specific and cite the source."""
    
    docs = retriever.invoke(q.question)
    context = format_docs(docs)
    
    full_prompt = f"Context from RBI circulars:\n{context}\n\nTask: {obligation_prompt}"
    result = llm.invoke(full_prompt)
    
    sources = list({doc.metadata.get("source") for doc in docs})
    
    return {
        "topic": q.question,
        "obligations": result,
        "sources": sources
    }