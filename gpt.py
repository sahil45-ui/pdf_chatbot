import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Qdrant
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

PDF_COLLECTIONS = {
    "policy.pdf": "policy_collection",
    "policyWording.pdf": "policy_wording_collection", 
    "airAimbulance.pdf": "air_ambulance_collection",
    "domesticTravelInsurance.pdf": "domestic_travel_collection",
    "preamble.pdf": "preamble_collection"
}


class MultiCollectionRAG:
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
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def gather_all_chunks(self, query, k=3):
        all_chunks = []
        for pdf, collection in PDF_COLLECTIONS.items():
            vector_store = Qdrant(
                client=self.client,
                collection_name=collection,
                embeddings=self.embeddings
            )
            retriever = vector_store.as_retriever(search_kwargs={"k": k})
            docs = retriever.get_relevant_documents(query)
            for doc in docs:
                all_chunks.append({
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                    "collection": collection
                })
        return all_chunks

    def rerank_chunks(self, query, chunks, top_n=5):
        texts = [chunk['text'] for chunk in chunks]
        scores = self.reranker.predict([[query, text] for text in texts])
        scored_chunks = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored_chunks[:top_n]]

    def query_with_reranked_chunks(self, query):
        chunks = self.gather_all_chunks(query, k=5)
        if not chunks:
            return "No relevant chunks found from any collection."
        top_chunks = self.rerank_chunks(query, chunks, top_n=5)

        context = "\n\n---\n\n".join([
            f"From {chunk['metadata'].get('source_pdf', 'Unknown')}\n{chunk['text']}"
            for chunk in top_chunks
        ])

        prompt = f"""
You are a helpful assistant that answers questions based on the provided document chunks.

IMPORTANT RULES:
1. Answer ONLY using the chunks below.
2. If the chunks lack information, reply accordingly.
3. Avoid adding external or assumed content.
4. Quote specific lines if relevant.

Chunks:
{context}

Question: {query}

Answer based only on the chunks above:
"""

        response = self.llm.invoke(prompt)
        return response.content

def main():
    rag = MultiCollectionRAG()
    print("\n=== Multi-Collection RAG with Reranking Ready ===")
    while True:
        query = input("\nEnter your query (or 'exit'): ")
        if query.lower() == 'exit':
            break
        answer = rag.query_with_reranked_chunks(query)
        print(f"\nAnswer:\n{answer}")

if __name__ == "__main__":
    main()
