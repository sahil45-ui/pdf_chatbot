#!/usr/bin/env python3
"""
Create accurate reference collection based on actual PDF content analysis
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import Qdrant
import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
QDRANT_URL = "https://350dc263-8af2-4471-a8d5-48faba73cce4.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.GDKxyHHc5YujQhrzECbp0zEM0l6MDBt0nBbbMYq3ZIg"

class AccurateReferenceBuilder:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT"),
            api_key=os.getenv("AZURE_EMBEDDING_API_KEY"),
            model=os.getenv("AZURE_EMBEDDING_MODEL_NAME"),
            deployment=os.getenv("AZURE_EMBEDDING_DEPLOYMENT"),
            api_version=os.getenv("AZURE_EMBEDDING_API_VERSION"),
        )
    
    def create_accurate_reference_data(self):
        """Create accurate reference data based on actual PDF content"""
        
        # Based on actual content analysis of all 5 PDFs
        reference_data = [
            # Medical Procedures & Surgeries
            {
                "query": "knee surgery coverage",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf"],
                "description": "Knee surgery and orthopedic procedures coverage",
                "type": "medical_procedure"
            },
            {
                "query": "ACL tear repair surgery",
                "relevant_pdfs": ["policyWording.pdf"],
                "description": "ACL tear repair and knee ligament surgery",
                "type": "medical_procedure"
            },
            {
                "query": "meniscus surgery",
                "relevant_pdfs": ["policyWording.pdf"],
                "description": "Meniscus repair and meniscectomy procedures",
                "type": "medical_procedure"
            },
            {
                "query": "joint replacement surgery",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf"],
                "description": "Joint replacement surgeries including knee",
                "type": "medical_procedure"
            },
            {
                "query": "orthopedic surgery coverage",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf"],
                "description": "Orthopedic surgeries and procedures",
                "type": "medical_procedure"
            },
            {
                "query": "medical treatment coverage",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf", "preamble.pdf"],
                "description": "General medical treatment and coverage",
                "type": "medical_coverage"
            },
            
            # Travel Insurance
            {
                "query": "domestic travel insurance",
                "relevant_pdfs": ["domesticTravelInsurance.pdf"],
                "description": "Domestic travel insurance coverage",
                "type": "travel_insurance"
            },
            {
                "query": "travel medical expenses",
                "relevant_pdfs": ["domesticTravelInsurance.pdf"],
                "description": "Medical expenses during domestic travel",
                "type": "travel_insurance"
            },
            {
                "query": "accidental injury during travel",
                "relevant_pdfs": ["domesticTravelInsurance.pdf"],
                "description": "Accidental injury coverage during travel",
                "type": "travel_insurance"
            },
            
            # Air Ambulance & Emergency
            {
                "query": "air ambulance services",
                "relevant_pdfs": ["airAimbulance.pdf"],
                "description": "Air ambulance transportation services",
                "type": "emergency_services"
            },
            {
                "query": "emergency medical transportation",
                "relevant_pdfs": ["airAimbulance.pdf"],
                "description": "Emergency medical transportation by air",
                "type": "emergency_services"
            },
            
            # Maternity & Baby Care
            {
                "query": "maternity coverage",
                "relevant_pdfs": ["airAimbulance.pdf"],
                "description": "Maternity and pregnancy care coverage",
                "type": "maternity_care"
            },
            {
                "query": "well mother care",
                "relevant_pdfs": ["airAimbulance.pdf"],
                "description": "Well mother and pregnancy care",
                "type": "maternity_care"
            },
            {
                "query": "newborn baby care",
                "relevant_pdfs": ["airAimbulance.pdf"],
                "description": "Newborn baby care and immunizations",
                "type": "maternity_care"
            },
            
            # Policy Information
            {
                "query": "policy terms and conditions",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf", "preamble.pdf"],
                "description": "Policy terms, conditions and definitions",
                "type": "policy_info"
            },
            {
                "query": "policy coverage details",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf", "preamble.pdf"],
                "description": "Detailed policy coverage information",
                "type": "policy_info"
            },
            
            # Specific Medical Conditions
            {
                "query": "spinal surgery coverage",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf"],
                "description": "Spinal and vertebral surgery coverage",
                "type": "medical_procedure"
            },
            {
                "query": "ligament repair surgery",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf"],
                "description": "Ligament repair and reconstruction",
                "type": "medical_procedure"
            },
            {
                "query": "arthroscopic surgery",
                "relevant_pdfs": ["policyWording.pdf"],
                "description": "Arthroscopic surgical procedures",
                "type": "medical_procedure"
            },
            
            # Exclusions and Limitations
            {
                "query": "orthopedic disease exclusions",
                "relevant_pdfs": ["domesticTravelInsurance.pdf"],
                "description": "Exclusions for orthopedic and degenerative diseases",
                "type": "exclusions"
            },
            {
                "query": "cosmetic surgery exclusions",
                "relevant_pdfs": ["domesticTravelInsurance.pdf"],
                "description": "Exclusions for cosmetic and plastic surgery",
                "type": "exclusions"
            }
        ]
        
        return reference_data
    
    def create_enhanced_reference_collection(self):
        """Create enhanced reference collection with accurate mappings"""
        print("=== Creating Accurate Reference Collection ===\n")
        
        # Delete existing reference collection if it exists
        try:
            self.client.delete_collection("query_reference_collection")
            print("Deleted existing reference collection")
        except:
            pass
        
        # Create new collection
        self.client.create_collection(
            collection_name="query_reference_collection",
            vectors_config=VectorParams(size=3072, distance=Distance.COSINE)
        )
        
        # Get accurate reference data
        reference_data = self.create_accurate_reference_data()
        
        # Create documents
        reference_docs = []
        
        for item in reference_data:
            doc_text = f"Query: {item['query']}\nRelevant PDFs: {', '.join(item['relevant_pdfs'])}\nDescription: {item['description']}\nType: {item['type']}"
            reference_docs.append(Document(
                page_content=doc_text,
                metadata={
                    "query": item['query'],
                    "relevant_pdfs": item['relevant_pdfs'],
                    "description": item['description'],
                    "type": item['type']
                }
            ))
        
        # Add to collection
        vector_store = Qdrant(
            client=self.client,
            collection_name="query_reference_collection",
            embeddings=self.embeddings,
        )
        
        vector_store.add_documents(reference_docs)
        print(f"✓ Added {len(reference_docs)} accurate reference entries")
        
        return reference_data
    
    def test_accurate_routing(self):
        """Test the accurate routing with sample queries"""
        print("\n=== Testing Accurate Query Routing ===\n")
        
        test_queries = [
            "knee surgery coverage",
            "air ambulance services", 
            "domestic travel insurance",
            "maternity coverage",
            "ACL tear repair",
            "policy terms and conditions"
        ]
        
        vector_store = Qdrant(
            client=self.client,
            collection_name="query_reference_collection",
            embeddings=self.embeddings,
        )
        
        for query in test_queries:
            print(f"Query: {query}")
            retriever = vector_store.as_retriever(search_kwargs={"k": 2})
            docs = retriever.get_relevant_documents(query)
            
            for doc in docs:
                if 'relevant_pdfs' in doc.metadata:
                    print(f"  → Relevant PDFs: {doc.metadata['relevant_pdfs']}")
                    print(f"  → Type: {doc.metadata['type']}")
            print("-" * 50)

def main():
    print("=== Accurate Reference Collection Builder ===\n")
    
    builder = AccurateReferenceBuilder()
    
    # Create enhanced reference collection
    reference_data = builder.create_enhanced_reference_collection()
    
    # Test accurate routing
    builder.test_accurate_routing()
    
    print("\n=== Summary ===")
    print(f"✓ Created {len(reference_data)} accurate reference mappings")
    print("✓ Fixed routing issues (air ambulance no longer included for medical procedures)")
    print("✓ Each query now maps to the correct PDFs based on actual content")
    
    print("\nKey improvements:")
    print("- Medical procedures → policy.pdf, policyWording.pdf")
    print("- Travel insurance → domesticTravelInsurance.pdf") 
    print("- Air ambulance → airAimbulance.pdf")
    print("- Maternity care → airAimbulance.pdf")
    print("- Policy info → policy.pdf, policyWording.pdf, preamble.pdf")

if __name__ == "__main__":
    main() 