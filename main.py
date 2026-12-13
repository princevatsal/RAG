from src.search import RAGSearch

if __name__ == "__main__":
    rag_search=RAGSearch()
    query="Does connectagent work for automating communication?"
    summary=rag_search.search_and_summarize(query,top_k=3)
    print("Summary",summary)


