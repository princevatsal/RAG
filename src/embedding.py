from typing import List, Any
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

class EmbeddingPipeline:
    def __init__(self, model_name:str="all-MiniLM-L6-v2",chunk_size:int=1000,chunk_overlap:int=200):
        self.model = SentenceTransformer(model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print("Loaded embedding model:", model_name)
    
    def chunk_document(self,documents:List[Any])->List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",
                "\n",
                " ",
                ".",
                ",",
                "\u200b",  # Zero-width space
                "\uff0c",  # Fullwidth comma
                "\u3001",  # Ideographic comma
                "\uff0e",  # Fullwidth full stop
                "\u3002",  # Ideographic full stop
                "",
            ]
        )
        chunks=splitter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks

    def embed_chunks(self,chunks:List[Any])-> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        print(f"Generating embeddings for {texts} ")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Generated embeddings for {len(embeddings)} chunks")
        return embeddings
    
    if __name__ == "__main__":
        docs = load_all_documents("data/")
        emb_pipeline = EmbeddingPipeline()
        chunks = emb_pipeline.chunk_document(docs)
        embeddings = emb_pipeline.embed_chunks(chunks)
        print(f"Embeddings shape: {embeddings.shape}")
