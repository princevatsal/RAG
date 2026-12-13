
import os
import faiss
import pickle
import numpy as np
from typing import List, Any
from sentence_transformers import SentenceTransformer
from src.embedding import EmbeddingPipeline
class VectorStore:
    def __init__(self,persist_dir='store',embedding_model:str="all-MiniLM-L6-v2",chunk_size:int=1000,chunk_overlap:int=200):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index=None
        self.metadata=[]
        self.embedding_model=embedding_model
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap
        print(f"Loaded embedding model: {embedding_model} with chunk size: {chunk_size} and overlap: {chunk_overlap}")
    
    def build_from_documents(self,documents:List[Any]):
        emb_pipeline = EmbeddingPipeline(model_name=self.embedding_model,chunk_size=self.chunk_size,chunk_overlap=self.chunk_overlap)
        chunks=emb_pipeline.chunk_document(documents)
        embeddings=emb_pipeline.embed_chunks(chunks)
        metadata=[{"text":chunk.page_content} for chunk in chunks]
        self.add_embeddings(np.array(embeddings).astype('float32'),metadata)
        self.save()
        print(f"Vector store build and saved to {self.persist_dir}")
    
    def add_embeddings(self,embeddings:np.ndarray,metadata:List[Any]=None):
        dim=embeddings.shape[1]
        print("dim",dim)
        if self.index is None:
            self.index=faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        if metadata:
            self.metadata.extend(metadata)
        print(f"Added {len(embeddings)} embeddings to the vector store")
    
    def save(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path=os.path.join(self.persist_dir, "metadata.pkl")
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"Saved vector store to {self.persist_dir}")
    
    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path=os.path.join(self.persist_dir, "metadata.pkl")
        self.index=faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata=pickle.load(f)
        print(f"Loaded vector store from {self.persist_dir}")
    
    def search(self,query_embedding:np.ndarray,top_k:int=5):
        D, I = self.index.search(query_embedding, top_k)
        results=[]
        for idx, dist in zip(I[0], D[0]):
            meta=self.metadata[idx] if idx<len(self.metadata) else None
            results.append({"metadata":meta,"distance":dist,"index":idx})
        return results
    
    def query(self,query_text:str,top_k:int=5):
        query_embedding=self.model.encode([query_text]).astype('float32')
        results=self.search(query_embedding,top_k)
        return results

if __name__ == "__main__":
    from data_loaders import load_all_documents
    docs = load_all_documents("data/")
    store=VectorStore("faiss_store")
    store.build_from_documents(docs)
    store.load()
    print(store.query("What is connectagent?",top_k=3))
