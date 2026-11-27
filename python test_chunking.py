
from src.ingestion.document_loader import load_pdf_documents
from src.ingestion.text_splitter import split_documents


# Step 1: Load PDF documents
documents = load_pdf_documents()


# Step 2: Split documents
chunks = split_documents(documents)


# Step 3: Inspect first chunk
if chunks:

    print("\n========== FIRST CHUNK ==========")

    print(chunks[0].page_content)

    print("\n========== METADATA ==========")

    print(chunks[0].metadata)

    print("\n========== CHUNK LENGTH ==========")

    print(len(chunks[0].page_content))

else:

    print("No chunks generated!") 