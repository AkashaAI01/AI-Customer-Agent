
from pathlib import Path
from langchain_chroma import Chroma


# Get project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Define persistent database directory
CHROMA_DB_DIR = BASE_DIR / "Data" / "chroma_db"


def create_vector_store(chunks, embedding_model):

    if not chunks:
        raise ValueError("No document chunks provided!")

    # Generate unique IDs for chunks
    chunk_ids = [
        f"trendora-chunk-{chunk.metadata.get('chunk_id', index)}"
        for index, chunk in enumerate(chunks)
    ]

    # Create and save ChromaDB vector store
    vector_store = Chroma.from_documents(

        documents=chunks,

        embedding=embedding_model,

        ids=chunk_ids,

        collection_name="trendora_knowledge_base",

        persist_directory=str(CHROMA_DB_DIR)
    )

    print("\n========== CHROMADB RESULTS ==========")

    print("Total chunks stored:", len(chunks))

    print("Database location:", CHROMA_DB_DIR)

    print("Collection: trendora_knowledge_base")

    return vector_store


def load_vector_store(embedding_model):

    vector_store = Chroma(
        collection_name="trendora_knowledge_base",
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DB_DIR)
    )

    print("Existing ChromaDB loaded successfully!")

    return vector_store
