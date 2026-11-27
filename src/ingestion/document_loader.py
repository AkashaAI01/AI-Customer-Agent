
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


# Get project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Define PDF directories
KNOWLEDGE_BASE_DIR = BASE_DIR / "Data" / "knowledge_base"
PRODUCTS_DIR = BASE_DIR / "Data" / "Products"


def load_pdf_documents():

    documents = []

    folders = [
        KNOWLEDGE_BASE_DIR,
        PRODUCTS_DIR
    ]

    for folder in folders:

        if not folder.exists():
            print(f"Folder not found: {folder}")
            continue

        pdf_files = list(folder.rglob("*.pdf"))

        print(f"\nFolder: {folder.name}")
        print(f"PDF files found: {len(pdf_files)}")

        for pdf_file in pdf_files:

            try:
                loader = PyPDFLoader(str(pdf_file))

                pages = loader.load()

                for page in pages:

                    page.metadata["category"] = folder.name.lower()

                    page.metadata["source"] = str(
                        pdf_file.relative_to(BASE_DIR)
                    )

                documents.extend(pages)

                print(f"Successfully loaded: {pdf_file.name}")

            except Exception as error:

                print(f"Error loading {pdf_file.name}: {error}")

    print("\nDocument ingestion completed!")
    print(f"Total pages: {len(documents)}")

    return documents