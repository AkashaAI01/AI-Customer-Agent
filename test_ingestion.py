
from src.ingestion.document_loader import load_pdf_documents


documents = load_pdf_documents()


print("\n========== TEST RESULT ==========")

if documents:

    print("\nFirst document content:")

    print(documents[0].page_content[:500])

    print("\nDocument metadata:")

    print(documents[0].metadata)

else:

    print("No documents found!")
