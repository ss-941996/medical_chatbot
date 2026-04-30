import argparse
from Bio import Entrez
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

Entrez.email = "saumyasharma9448@gmail.com"

def fetch_pubmed_abstracts(topic, num=50):
    print(f"Searching PubMed for '{topic}'...")
    
    handle = Entrez.esearch(db="pubmed", term=topic, retmax=num)
    record = Entrez.read(handle)
    ids = record["IdList"]
    
    print(f"Found {len(ids)} papers. Fetching abstracts...")
    
    documents = []
    for i, pmid in enumerate(ids):
        try:
            handle = Entrez.efetch(db="pubmed", id=pmid, rettype="xml")
            record = Entrez.read(handle)
            
            article = record["PubmedArticle"][0]["MedlineCitation"]["Article"]
            title = article.get("ArticleTitle", "No title")
            abstract = article.get("Abstract", {}).get("AbstractText", ["No abstract"])
            
            if isinstance(abstract, list):
                abstract_text = " ".join(abstract)
            else:
                abstract_text = str(abstract)
            
            content = f"Title: {title}\n\nAbstract: {abstract_text}"
            
            documents.append(Document(
                page_content=content,
                metadata={"pmid": pmid, "title": title}
            ))
            
            if (i + 1) % 10 == 0:
                print(f"  Fetched {i + 1}/{len(ids)} abstracts...")
        
        except Exception as e:
            print(f"  Error fetching PMID {pmid}: {e}")
            continue
    
    print(f"Successfully fetched {len(documents)} abstracts.\n")
    return documents

def build_vectorstore(documents, persist_dir="./faiss_db"):
    print("Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.\n")
    
    print("Initializing embeddings (downloading model if first time)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print(f"Embedding and storing in FAISS at '{persist_dir}'...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(persist_dir)
    
    print(f"✓ Vector store ready at '{persist_dir}'\n")
    return vectorstore

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="traumatic brain injury", help="PubMed search topic")
    parser.add_argument("--num", type=int, default=50, help="Number of papers to fetch")
    parser.add_argument("--db", default="./faiss_db", help="FAISS directory")
    args = parser.parse_args()
    
    documents = fetch_pubmed_abstracts(args.topic, args.num)
    build_vectorstore(documents, args.db)
    print(f"Done! Run 'python rag.py' to start querying.")

if __name__ == "__main__":
    main()