import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Qdrant
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")
QDRANT_COLLECTION = ("simplifyqa_schema_embeddings") 

2
QDRANT_URL = "https://350dc263-8af2-4471-a8d5-48faba73cce4.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.GDKxyHHc5YujQhrzECbp0zEM0l6MDBt0nBbbMYq3ZIg"


def build_or_load_vector_db(pdf_path, collection_name):
    """
    Initializes the Qdrant client with hardcoded credentials,
    creates a collection if it doesn't exist, and loads a PDF if the collection is empty.
    """
    
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY
    ) 
    print("Successfully connected to Qdrant.")


    try:
        collections = client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if collection_name not in collection_names:
            print(f"Collection '{collection_name}' not found. Creating new collection...")
        
            # The vector size 3072 is specific to the Azure OpenAI embedding model being used.
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=3072, distance=Distance.COSINE)
            )
            print("Collection created successfully.")
    except Exception as e:
        print(f"An error occurred while checking/creating collections: {e}")
        return None

    
    embeddings = AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
        api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
        model=os.getenv("AZURE_EMBEDDING_MODEL_NAME"),
        deployment=os.getenv("AZURE_EMBEDDING_DEPLOYMENT"),
        api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
    )


    db = Qdrant(
        client=client,
        collection_name=collection_name,
        embeddings=embeddings,
    )
    print("LangChain Qdrant vector store initialized.")

    if client.count(collection_name=collection_name, exact=True).count == 0:
        print(f"Collection is empty. Loading and embedding documents from {pdf_path}...")
        loader = PyPDFLoader("a.pdf")
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        
        print(f"Adding {len(chunks)} document chunks to the collection...")
        db.add_documents(chunks)
        print("Documents added successfully.")
    else:
        print("Collection already contains documents.")
        
    return db

def main():
    """
    Main function to run the RAG pipeline.
    """
    print("Starting the RAG application...")
    # Ensure required environment variables are set
    if not PDF_PATH:
        print("Error: PDF_PATH is not set in the .env file.")
        return

    db = build_or_load_vector_db(PDF_PATH, QDRANT_COLLECTION)
    
    if not db:
        print("Failed to initialize the vector database. Exiting.")
        return

    retriever = db.as_retriever(search_kwargs={"k": 3})
    
    llm = AzureChatOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        temperature=0
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
    )
    
    print("\n--- Query Your Document ---")
    while True:
        user_query = input("Enter your query (or type 'exit' to quit): ")
        if user_query.lower() == 'exit':
            break
        
        print("Processing your query...") 
        result = qa_chain.invoke({"query": user_query})
        
        print("\n--- Answer ---")
        print(result["result"])
        print("\n--- Source Documents ---")
        for doc in result["source_documents"]:
            print(f"- Page {doc.metadata.get('page', 'N/A')}: \"{doc.page_content[:150]}...\"")
        print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    main()
