
from src.embeddings.embedding_model import get_embedding_model

from src.vectorstore.chroma_store import load_vector_store

from src.rag.retriever import get_retriever

from src.rag.rag_chain import create_rag_chain

from src.utils.llm import get_llm


# STEP 1: Load embedding model
embedding_model = get_embedding_model()


# STEP 2: Load existing ChromaDB
vector_store = load_vector_store(embedding_model)


# STEP 3: Create retriever
retriever = get_retriever(
    vector_store,
    k=3
)


# STEP 4: Load Groq LLM
llm = get_llm()


# STEP 5: Create RAG chain
rag_chain = create_rag_chain(
    retriever,
    llm
)


# STEP 6: Ask customer question
question = "How can I track my order?"


# STEP 7: Generate answer
result = rag_chain(question)


# STEP 8: Display answer
print("\n========== TRENDORA AI SUPPORT ==========")

print("\nCustomer Question:")
print(question)

print("\nAI Answer:")
print(result["answer"])

print("\n========== SOURCES ==========")

for source in result["sources"]:
    print(
        f"Source: {source['source']} | "
        f"Page: {source['page']}"
    )


print("\nRAG pipeline test completed!")
