
from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_store import load_vector_store
from src.rag.retriever import get_retriever


# Step 1: Load embedding model
embedding_model = get_embedding_model()


# Step 2: Load existing ChromaDB
vector_store = load_vector_store(embedding_model)


# Step 3: Create retriever
retriever = get_retriever(vector_store, k=3)


# Step 4: Customer question
query = "How can I track my order?"


# Step 5: Retrieve relevant documents
results = retriever.invoke(query)


# Step 6: Display results
print("\n========== RETRIEVER RESULTS ==========")

print("Customer Question:", query)

print("Retrieved Documents:", len(results))


for index, document in enumerate(results, start=1):

    print(f"\n========== RESULT {index} ==========")

    print("Content:")
    print(document.page_content)

    print("\nMetadata:")
    print(document.metadata)

    print("-" * 50)


print("\nRetriever test completed successfully!")
