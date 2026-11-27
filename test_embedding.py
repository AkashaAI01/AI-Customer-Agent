
from src.ingestion.document_loader import load_pdf_documents
from src.ingestion.text_splitter import split_documents
from src.embeddings.embedding_model import get_embedding_model


# Step 1: Load documents
documents = load_pdf_documents()

# Step 2: Generate chunks
chunks = split_documents(documents)

# Step 3: Load embedding model
embedding_model = get_embedding_model()

# Step 4: Convert chunks into text
texts = [chunk.page_content for chunk in chunks]

# Step 5: Generate embeddings
embeddings = embedding_model.embed_documents(texts)

# Step 6: Generate query embedding
query = "How can I track my order?"

query_embedding = embedding_model.embed_query(query)


# Step 7: Display results
print("\n========== EMBEDDING TEST ==========")

print("Total chunks:", len(chunks))

print("Total embeddings:", len(embeddings))

print("Embedding dimensions:", len(embeddings[0]))

print("Query dimensions:", len(query_embedding))

print("\nFirst embedding (first 10 numbers):")
print(embeddings[0][:10])

print("\nEmbedding test completed successfully!")