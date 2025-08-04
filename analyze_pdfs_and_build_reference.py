#!/usr/bin/env python3
"""
Analyze all PDFs and build a comprehensive reference collection
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_community.vectorstores import Qdrant
import json

load_dotenv()

# Configuration
QDRANT_URL = "https://350dc263-8af2-4471-a8d5-48faba73cce4.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.GDKxyHHc5YujQhrzECbp0zEM0l6MDBt0nBbbMYq3ZIg"

# PDF files
PDF_FILES = [
    "policy.pdf",
    "policyWording.pdf", 
    "airAimbulance.pdf",
    "domesticTravelInsurance.pdf",
    "preamble.pdf"
]

class PDFAnalyzer:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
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
    
    def extract_pdf_content(self, pdf_path):
        """Extract and analyze content from a PDF"""
        try:
            print(f"Analyzing {pdf_path}...")
            
            # Load PDF
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            
            # Split into chunks
            splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
            chunks = splitter.split_documents(docs)
            
            # Extract key information
            full_text = " ".join([doc.page_content for doc in docs])
            
            # Analyze content using LLM
            analysis_prompt = f"""
            Analyze this PDF content and provide:
            1. Main topics/themes (5-10 key topics)
            2. Key terms and concepts
            3. Types of information covered
            4. Potential user questions this PDF could answer
            
            PDF Content (first 3000 characters):
            {full_text[:3000]}
            
            Provide the analysis in JSON format:
            {{
                "main_topics": ["topic1", "topic2", ...],
                "key_terms": ["term1", "term2", ...],
                "information_types": ["type1", "type2", ...],
                "potential_questions": ["question1", "question2", ...]
            }}
            """
            
            response = self.llm.invoke(analysis_prompt)
            analysis = json.loads(response.content)
            
            return {
                "pdf_name": pdf_path,
                "total_pages": len(docs),
                "total_chunks": len(chunks),
                "analysis": analysis,
                "sample_content": full_text[:500] + "..." if len(full_text) > 500 else full_text
            }
            
        except Exception as e:
            print(f"Error analyzing {pdf_path}: {e}")
            return None
    
    def analyze_all_pdfs(self):
        """Analyze all PDFs and return comprehensive analysis"""
        print("=== Analyzing All PDFs ===\n")
        
        all_analyses = {}
        for pdf in PDF_FILES:
            if os.path.exists(pdf):
                analysis = self.extract_pdf_content(pdf)
                if analysis:
                    all_analyses[pdf] = analysis
                    print(f"✓ Completed analysis of {pdf}")
            else:
                print(f"✗ {pdf} not found")
        
        return all_analyses
    
    def generate_smart_reference_data(self, analyses):
        """Generate smart reference data based on actual PDF content"""
        print("\n=== Generating Smart Reference Data ===\n")
        
        # Collect all topics and questions
        all_topics = []
        all_questions = []
        
        for pdf, analysis in analyses.items():
            all_topics.extend(analysis['analysis']['main_topics'])
            all_questions.extend(analysis['analysis']['potential_questions'])
        
        # Generate reference mappings
        reference_data = []
        
        # 1. Topic-based mappings
        for topic in set(all_topics):
            relevant_pdfs = []
            for pdf, analysis in analyses.items():
                if topic.lower() in str(analysis['analysis']['main_topics']).lower():
                    relevant_pdfs.append(pdf)
            
            if relevant_pdfs:
                reference_data.append({
                    "query": f"Information about {topic}",
                    "relevant_pdfs": relevant_pdfs,
                    "description": f"Coverage and details about {topic}",
                    "type": "topic_based"
                })
        
        # 2. Question-based mappings
        for question in set(all_questions):
            relevant_pdfs = []
            for pdf, analysis in analyses.items():
                if any(term.lower() in question.lower() for term in analysis['analysis']['key_terms']):
                    relevant_pdfs.append(pdf)
            
            if relevant_pdfs:
                reference_data.append({
                    "query": question,
                    "relevant_pdfs": relevant_pdfs,
                    "description": f"Answer to: {question}",
                    "type": "question_based"
                })
        
        # 3. Cross-PDF mappings (when multiple PDFs cover similar topics)
        cross_pdf_mappings = [
            {
                "query": "Policy coverage and benefits overview",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf"],
                "description": "Comprehensive policy coverage information",
                "type": "comprehensive"
            },
            {
                "query": "Medical and emergency services coverage",
                "relevant_pdfs": ["policy.pdf", "policyWording.pdf", "airAimbulance.pdf"],
                "description": "Medical coverage and emergency services",
                "type": "comprehensive"
            },
            {
                "query": "Travel insurance and coverage details",
                "relevant_pdfs": ["domesticTravelInsurance.pdf", "policy.pdf"],
                "description": "Travel insurance coverage and terms",
                "type": "comprehensive"
            }
        ]
        
        reference_data.extend(cross_pdf_mappings)
        
        return reference_data
    
    def create_enhanced_reference_collection(self, reference_data):
        """Create enhanced reference collection with smart mappings"""
        print("\n=== Creating Enhanced Reference Collection ===\n")
        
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
        
        # Create documents
        from langchain_core.documents import Document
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
        print(f"✓ Added {len(reference_docs)} smart reference entries")
        
        return reference_data
    
    def save_analysis_report(self, analyses, reference_data):
        """Save analysis report to file"""
        report = {
            "pdf_analyses": analyses,
            "reference_data": reference_data,
            "summary": {
                "total_pdfs": len(analyses),
                "total_reference_entries": len(reference_data),
                "topics_covered": list(set([topic for analysis in analyses.values() for topic in analysis['analysis']['main_topics']]))
            }
        }
        
        with open("pdf_analysis_report.json", "w") as f:
            json.dump(report, f, indent=2)
        
        print(f"\n✓ Analysis report saved to pdf_analysis_report.json")

def main():
    print("=== PDF Analysis and Smart Reference Collection Builder ===\n")
    
    analyzer = PDFAnalyzer()
    
    # Step 1: Analyze all PDFs
    analyses = analyzer.analyze_all_pdfs()
    
    if not analyses:
        print("No PDFs could be analyzed. Please check your PDF files.")
        return
    
    # Step 2: Generate smart reference data
    reference_data = analyzer.generate_smart_reference_data(analyses)
    
    # Step 3: Create enhanced reference collection
    analyzer.create_enhanced_reference_collection(reference_data)
    
    # Step 4: Save analysis report
    analyzer.save_analysis_report(analyses, reference_data)
    
    print("\n=== Analysis Complete ===")
    print(f"✓ Analyzed {len(analyses)} PDFs")
    print(f"✓ Created {len(reference_data)} smart reference mappings")
    print("✓ Enhanced reference collection is ready!")
    
    print("\nSample reference mappings:")
    for i, item in enumerate(reference_data[:5], 1):
        print(f"{i}. Query: {item['query']}")
        print(f"   PDFs: {', '.join(item['relevant_pdfs'])}")
        print(f"   Type: {item['type']}")
        print()

if __name__ == "__main__":
    main() 