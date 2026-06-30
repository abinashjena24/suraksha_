from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

CHROMA_DIR = r"C:\my things\local llm\rag build\chroma_db"

embeddings  = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
retriever   = vectorstore.as_retriever(search_kwargs={"k": 5})

llm = OllamaLLM(model="qwen2.5:14b", temperature=0)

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

print("\nRBI Circular RAG — type your question (q to quit)\n")

while True:
    q = input("Ask about RBI circulars: ").strip()
    if q.lower() == "q":
        break
    if not q:
        continue

    docs = retriever.invoke(q)
    answer = chain.invoke(q)

    print("\n--- Answer ---")
    print(answer)
    print("\n--- Sources ---")
    for doc in docs:
        print(" •", doc.metadata.get("source"), f"[{doc.metadata.get('folder')}]")
    print()