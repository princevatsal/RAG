from src.vectorstore import VectorStore
from langchain_groq import ChatGroq

class RAGSearch:
    def __init__(self,persist_dir:str="faiss_store",embedding_model:str="all-MiniLM-L6-v2",llm_model:str="openai/gpt-oss-20b"):
        self.vector_store=VectorStore(persist_dir,embedding_model)
        self.vector_store.load()
        api_key="YOUR_GROQ_API_KEY"
        self.llm=ChatGroq(groq_api_key=api_key,model_name=llm_model)
        print(f"Initialized RAGSearch with vector store at {persist_dir} and LLM model {llm_model}")
    def search_and_summarize(self,query:str,top_k:int=5)->str:
        results=self.vector_store.query(query,top_k=top_k)
        texts=[r["metadata"].get("text","") for r in results if r["metadata"]]
        context="\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt=f"Summarize the following context in relation to the query '{query}':\n{context}"
        summary=self.llm.invoke(prompt)
        return summary.content