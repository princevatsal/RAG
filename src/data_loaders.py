from pathlib import Path
from typing import List,Any
from langchain_community.document_loaders import PyPDFLoader

def load_all_documents(data_dir:str)->List[Any]:
    data_path = Path(data_dir).resolve()
    print(f"Loading documents from {data_path}")
    documents = []

    ##PDF Loader
    pdf_files = list(data_path.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files")
    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            pdf_documents = loader.load()
            print(f"Loaded {len(pdf_documents)} documents from {pdf_file}")
            documents.extend(pdf_documents)
        except Exception as e:
            print(f"Error loading {pdf_file}: {e}")
    return documents