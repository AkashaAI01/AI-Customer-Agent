
from src.ingestion.document_loader import load_pdf_documents
from src.ingestion.text_splitter import split_documents
from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_store import create_vector_store


# Step 1: Load PDF documents
documents = load_pdf_documents()

# Step 2: Split documents into chunks
chunks = split_documents(documents)

# Step 3: Load embedding model
embedding_model = get_embedding_model()

# Step 4: Create ChromaDB vector store
vector_store = create_vector_store(chunks, embedding_model)


# Step 5: Test semantic search
query = "How can I track my order?"

results = vector_store.similarity_search(
    query,
    k=3
)


# Step 6: Display retrieved results
print("\n========== SEMANTIC SEARCH RESULTS ==========")

for index, result in enumerate(results, start=1):

    print(f"\nResult {index}")

    print("Content:")
    print(result.page_content)

    print("\nMetadata:")
    print(result.metadata)

    print("-" * 50)


print("\nChromaDB test completed successfully!")