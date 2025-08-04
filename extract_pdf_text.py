#!/usr/bin/env python3
"""
Extract text content from all PDFs for analysis
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# PDF files to extract
PDF_FILES = [
    "policy.pdf",
    "policyWording.pdf", 
    "airAimbulance.pdf",
    "domesticTravelInsurance.pdf",
    "preamble.pdf"
]

def extract_pdf_text(pdf_path):
    """Extract text content from a PDF"""
    try:
        print(f"Extracting text from {pdf_path}...")
        
        # Load PDF
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        
        # Extract full text
        full_text = ""
        for i, doc in enumerate(docs):
            full_text += f"\n--- Page {i+1} ---\n"
            full_text += doc.page_content
            full_text += "\n"
        
        return {
            "pdf_name": pdf_path,
            "total_pages": len(docs),
            "full_text": full_text,
            "summary": full_text[:1000] + "..." if len(full_text) > 1000 else full_text
        }
        
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return None

def save_text_to_file(pdf_name, text_content):
    """Save extracted text to a file"""
    filename = f"{pdf_name.replace('.pdf', '')}_content.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text_content)
    print(f"✓ Saved {filename}")

def main():
    print("=== PDF Text Extraction ===\n")
    
    all_extractions = {}
    
    for pdf in PDF_FILES:
        if os.path.exists(pdf):
            extraction = extract_pdf_text(pdf)
            if extraction:
                all_extractions[pdf] = extraction
                
                # Save to file
                save_text_to_file(pdf, extraction['full_text'])
                
                print(f"✓ Extracted {extraction['total_pages']} pages from {pdf}")
                print(f"  Text length: {len(extraction['full_text'])} characters")
                print(f"  Summary: {extraction['summary'][:200]}...")
                print()
        else:
            print(f"✗ {pdf} not found")
    
    # Create a combined summary file
    print("Creating combined summary...")
    with open("all_pdfs_summary.txt", "w", encoding="utf-8") as f:
        f.write("=== ALL PDFS CONTENT SUMMARY ===\n\n")
        
        for pdf, extraction in all_extractions.items():
            f.write(f"=== {pdf.upper()} ===\n")
            f.write(f"Pages: {extraction['total_pages']}\n")
            f.write(f"Text Length: {len(extraction['full_text'])} characters\n")
            f.write("Content Preview:\n")
            f.write(extraction['summary'])
            f.write("\n\n" + "="*50 + "\n\n")
    
    print("✓ Saved all_pdfs_summary.txt")
    
    print(f"\n=== Extraction Complete ===")
    print(f"✓ Extracted text from {len(all_extractions)} PDFs")
    print(f"✓ Individual files saved for each PDF")
    print(f"✓ Combined summary saved to all_pdfs_summary.txt")
    
    print("\nYou can now:")
    print("1. Check the individual .txt files for each PDF")
    print("2. Review all_pdfs_summary.txt for an overview")
    print("3. Share the content with me for analysis")

if __name__ == "__main__":
    main() 