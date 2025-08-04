import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Qdrant
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
import json

load_dotenv()

# Configuration
QDRANT_URL = "https://350dc263-8af2-4471-a8d5-48faba73cce4.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.GDKxyHHc5YujQhrzECbp0zEM0l6MDBt0nBbbMYq3ZIg"

# PDF files and their corresponding collection names
PDF_COLLECTIONS = {
    "policy.pdf": "policy_collection",
    "policyWording.pdf": "policy_wording_collection", 
    "airAimbulance.pdf": "air_ambulance_collection",
    "domesticTravelInsurance.pdf": "domestic_travel_collection",
    "preamble.pdf": "preamble_collection"
}

# Reference collection for query routing
REFERENCE_COLLECTION = "query_reference_collection"

class MultiCollectionRAG:
    def __init__(self):
        # Initialize Qdrant client with or without API key
        if QDRANT_API_KEY:
            self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        else:
            self.client = QdrantClient(url=QDRANT_URL)
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
            api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
            model=os.getenv("AZURE_EMBEDDING_MODEL_NAME"),
            deployment=os.getenv("AZURE_EMBEDDING_DEPLOYMENT"),
            api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
        )
        self.llm = AzureChatOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            temperature=0
        )
        
    def create_collection(self, collection_name):
        """Create a new collection if it doesn't exist"""
        try:
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if collection_name not in collection_names:
                print(f"Creating collection: {collection_name}")
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=3072, distance=Distance.COSINE)
                )
                return True
            else:
                print(f"Collection {collection_name} already exists")
                return True
        except Exception as e:
            print(f"Error creating collection {collection_name}: {e}")
            return False
    
    def process_pdf(self, pdf_path, collection_name):
        """Process a PDF and add it to the specified collection"""
        try:
            print(f"Processing {pdf_path} for collection {collection_name}")
            
            # Load PDF
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            
            # Split documents
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = splitter.split_documents(docs)
            
            # Add metadata to identify source
            for chunk in chunks:
                chunk.metadata['source_pdf'] = pdf_path
                chunk.metadata['collection'] = collection_name
            
            # Create vector store
            vector_store = Qdrant(
                client=self.client,
                collection_name=collection_name,
                embeddings=self.embeddings,
            )
            
            # Add documents
            vector_store.add_documents(chunks)
            print(f"Added {len(chunks)} chunks to {collection_name}")
            
            return chunks
            
        except Exception as e:
            print(f"Error processing {pdf_path}: {e}")
            return None
    
    def create_reference_collection(self):
        """Create reference collection with sample queries mapped to relevant PDFs"""
        reference_data = [
            {
                "query": "What is covered under the policy?",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf"],
                "description": "Policy coverage and terms"
            },
            {
                "query": "What are the policy terms and conditions?",
                "relevant_pdfs": ["policyWording.pdf"],
                "description": "Detailed policy wording"
            },
            {
                "query": "Air ambulance services coverage",
                "relevant_pdfs": ["airAimbulance.pdf"],
                "description": "Air ambulance insurance details"
            },
            {
                "query": "Domestic travel insurance coverage",
                "relevant_pdfs": ["domesticTravelInsurance.pdf"],
                "description": "Domestic travel insurance terms"
            },
            {
                "query": "Policy preamble and introduction",
                "relevant_pdfs": ["preamble.pdf"],
                "description": "Policy introduction and overview"
            },
            {
                "query": "Medical coverage and benefits",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf", "airAimbulance.pdf"],
                "description": "Medical insurance coverage"
            },
            {
                "query": "Travel insurance benefits",
                "relevant_pdfs": ["domesticTravelInsurance.pdf", "policy.pdf"],
                "description": "Travel-related insurance coverage"
            }
        ]
        
        # Create reference documents
        from langchain_core.documents import Document
        reference_docs = []
        for item in reference_data:
            doc_text = f"Query: {item['query']}\nRelevant PDFs: {', '.join(item['relevant_pdfs'])}\nDescription: {item['description']}"
            reference_docs.append(Document(
                page_content=doc_text,
                metadata={
                    "query": item['query'],
                    "relevant_pdfs": item['relevant_pdfs'],
                    "description": item['description']
                }
            ))
        
        # Add to reference collection
        vector_store = Qdrant(
            client=self.client,
            collection_name=REFERENCE_COLLECTION,
            embeddings=self.embeddings,
        )
        
        vector_store.add_documents(reference_docs)
        print(f"Added {len(reference_docs)} reference entries to {REFERENCE_COLLECTION}")
    
    def find_relevant_pdfs(self, query):
        """Find which PDFs are relevant for a given query"""
        try:
            vector_store = Qdrant(
                client=self.client,
                collection_name=REFERENCE_COLLECTION,
                embeddings=self.embeddings,
            )
            
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            docs = retriever.get_relevant_documents(query)
            
            relevant_pdfs = set()
            for doc in docs:
                if 'relevant_pdfs' in doc.metadata:
                    relevant_pdfs.update(doc.metadata['relevant_pdfs'])
            
            return list(relevant_pdfs)
            
        except Exception as e:
            print(f"Error finding relevant PDFs: {e}")
            return []
    
    def query_specific_collection(self, query, collection_name):
        """Query a specific collection with anti-hallucination measures"""
        try:
            vector_store = Qdrant(
                client=self.client,
                collection_name=collection_name,
                embeddings=self.embeddings,
            )
            
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            
            # Get relevant documents first
            docs = retriever.get_relevant_documents(query)
            
            if not docs:
                return {
                    "result": "I don't have enough information to answer this question based on the available documents.",
                    "source_documents": [],
                    "confidence": "low"
                }
            
            # Create context from retrieved documents
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # Create anti-hallucination prompt
            anti_hallucination_prompt = f"""
You are a helpful assistant that answers questions based on the provided context. 

IMPORTANT RULES:
1. Answer based on the information provided in the context below
2. If the context contains relevant information, provide a clear and accurate answer
3. If the context doesn't contain enough information to answer the question, say "Based on the provided documents, I cannot provide a complete answer to this question."
4. Do NOT add information that is not mentioned in the context
5. Quote specific parts of the context when possible to support your answer
6. Be helpful and informative when information is available

Context:
{context}

Question: {query}

Answer based on the context above:"""
            
            # Get response from LLM
            response = self.llm.invoke(anti_hallucination_prompt)
            
            # Check if response contains uncertainty indicators
            uncertainty_indicators = [
                "i don't have enough information",
                "cannot provide a complete answer",
                "not mentioned in the documents",
                "not specified in the context",
                "unclear from the provided information",
                "no information available",
                "not covered in the documents"
            ]
            
            # Check if response contains specific information indicators
            information_indicators = [
                "based on the provided documents",
                "according to the policy",
                "the document states",
                "as mentioned in",
                "the policy covers",
                "is defined as",
                "includes coverage for"
            ]
            
            confidence = "medium"  # Default confidence
            
            # Check for uncertainty
            for indicator in uncertainty_indicators:
                if indicator.lower() in response.content.lower():
                    confidence = "low"
                    break
            
            # Check for specific information
            info_count = 0
            for indicator in information_indicators:
                if indicator.lower() in response.content.lower():
                    info_count += 1
            
            # If multiple information indicators found, increase confidence
            if info_count >= 2 and confidence != "low":
                confidence = "high"
            
            return {
                "result": response.content,
                "source_documents": docs,
                "confidence": confidence
            }
            
        except Exception as e:
            print(f"Error querying collection {collection_name}: {e}")
            return None
    
    def query_multiple_collections(self, query):
        """Query multiple collections and combine results"""
        # First, find relevant PDFs
        relevant_pdfs = self.find_relevant_pdfs(query)
        print(f"Relevant PDFs for query: {relevant_pdfs}")
        
        if not relevant_pdfs:
            return {"error": "No relevant PDFs found for the query"}
        
        # Query each relevant collection
        all_results = []
        for pdf in relevant_pdfs:
            collection_name = PDF_COLLECTIONS.get(pdf)
            if collection_name:
                result = self.query_specific_collection(query, collection_name)
                if result:
                    all_results.append({
                        "pdf": pdf,
                        "collection": collection_name,
                        "answer": result["result"],
                        "confidence": result.get("confidence", "unknown"),
                        "sources": [doc.metadata.get('source_pdf', 'Unknown') for doc in result["source_documents"]]
                    })
        
        return {
            "query": query,
            "relevant_pdfs": relevant_pdfs,
            "results": all_results
        }
    
    def setup_all_collections(self):
        """Set up all collections and process all PDFs"""
        print("Setting up all collections...")
        
        # Create all collections
        for pdf, collection_name in PDF_COLLECTIONS.items():
            self.create_collection(collection_name)
        
        self.create_collection(REFERENCE_COLLECTION)
        
        # Process PDFs (only if collections are empty)
        for pdf, collection_name in PDF_COLLECTIONS.items():
            if self.client.count(collection_name=collection_name, exact=True).count == 0:
                self.process_pdf(pdf, collection_name)
            else:
                print(f"Collection {collection_name} already has data")
        
        # Create reference collection
        if self.client.count(collection_name=REFERENCE_COLLECTION, exact=True).count == 0:
            self.create_reference_collection()
        else:
            print(f"Reference collection already has data")
        
        print("All collections set up successfully!")

def main():
    """Main function to run the multi-collection RAG system"""
    rag_system = MultiCollectionRAG()
    
    # Set up collections
    rag_system.setup_all_collections()
    
    print("\n=== Multi-Collection RAG System Ready ===")
    print("Available commands:")
    print("1. 'query <your question>' - Query across all relevant PDFs")
    print("2. 'query_pdf <pdf_name> <your question>' - Query specific PDF")
    print("3. 'list_pdfs' - List all available PDFs")
    print("4. 'exit' - Exit the system")
    
    while True:
        user_input = input("\nEnter your command: ").strip()
        
        if user_input.lower() == 'exit':
            break
        elif user_input.lower() == 'list_pdfs':
            print("Available PDFs:")
            for pdf in PDF_COLLECTIONS.keys():
                print(f"- {pdf}")
        elif user_input.startswith('query_pdf '):
            parts = user_input.split(' ', 2)
            if len(parts) >= 3:
                pdf_name = parts[1]
                question = parts[2]
                if pdf_name in PDF_COLLECTIONS:
                    collection_name = PDF_COLLECTIONS[pdf_name]
                    result = rag_system.query_specific_collection(question, collection_name)
                    if result:
                        confidence_icon = "🟢" if result.get('confidence') == 'high' else "🟡" if result.get('confidence') == 'medium' else "🔴" if result.get('confidence') == 'low' else "⚪"
                        print(f"\nAnswer from {pdf_name} {confidence_icon}:")
                        print(result["result"])
                        print(f"\nSources: {[doc.metadata.get('source_pdf', 'Unknown') for doc in result['source_documents']]}")
                        if result.get('confidence'):
                            print(f"Confidence: {result['confidence']}")
                    else:
                        print(f"Error querying {pdf_name}")
                else:
                    print(f"PDF '{pdf_name}' not found. Use 'list_pdfs' to see available PDFs.")
            else:
                print("Usage: query_pdf <pdf_name> <question>")
        elif user_input.startswith('query '):
            question = user_input[6:]  # Remove 'query ' prefix
            result = rag_system.query_multiple_collections(question)
            if "error" in result:
                print(f"Error: {result['error']}")
            else:
                print(f"\nQuery: {result['query']}")
                print(f"Relevant PDFs: {', '.join(result['relevant_pdfs'])}")
                print("\nResults:")
                for res in result['results']:
                    confidence_icon = "🟢" if res.get('confidence') == 'high' else "🟡" if res.get('confidence') == 'medium' else "🔴" if res.get('confidence') == 'low' else "⚪"
                    print(f"\n--- From {res['pdf']} {confidence_icon} ---")
                    print(res['answer'])
                    print(f"Sources: {res['sources']}")
                    if res.get('confidence'):
                        print(f"Confidence: {res['confidence']}")
        else:
            print("Invalid command. Use 'query <question>' or 'query_pdf <pdf_name> <question>'")

if __name__ == "__main__":
    main() 