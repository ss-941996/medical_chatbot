from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

def main():
    print("Loading vector store...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        "./faiss_db",
        embeddings
        
    )
    
    print("Initializing Ollama (make sure 'ollama serve' is running)...")
    llm = Ollama(model="mistral")
    
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
    )
    
    print("\n✓ RAG System Ready!\nType 'quit' to exit.\n")
    
    while True:
        query = input("Query: ").strip()
        if query.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break
        
        if not query:
            continue
        
        print("\nSearching & generating answer...\n")
        result = qa.run(query)
        print(f"Answer:\n{result}\n")
        print("-" * 80 + "\n")

if __name__ == "__main__":
    main()