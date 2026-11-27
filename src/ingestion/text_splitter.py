
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):

    # Configure text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    # Split documents into chunks
    chunks = text_splitter.split_documents(documents)

    # Add unique chunk IDs
    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = index

    print("\n========== CHUNKING RESULTS ==========")

    print(f"Original pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    return chunks