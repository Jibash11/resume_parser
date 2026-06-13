import os
import shutil
from typing import Optional, List
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.documents import Document
from app.config import settings
from app.core.llm import is_real_key

COLLECTION_NAME = "candidate_resumes"

def get_embeddings(provider: Optional[str] = None):
    """
    Initializes the embedding function.
    Returns OpenAI, Google Gemini, or FakeEmbeddings depending on key configurations.
    """
    if not provider:
        provider = settings.DEFAULT_PROVIDER
    provider = provider.lower()
    
    has_openai = is_real_key(settings.OPENAI_API_KEY)
    has_gemini = is_real_key(settings.GOOGLE_API_KEY)
    
    if provider == "openai" and has_openai:
        return OpenAIEmbeddings(openai_api_key=settings.OPENAI_API_KEY)
    elif provider == "gemini" and has_gemini:
        # Note: GoogleGenerativeAIEmbeddings expects model argument (e.g., models/text-embedding-004)
        return GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=settings.GOOGLE_API_KEY
        )
    else:
        # Fallback to FakeEmbeddings for offline/mock test executions to prevent network calls
        return FakeEmbeddings(size=1536)

class VectorStoreManager:
    def __init__(self, provider: Optional[str] = None):
        self.provider = provider
        self.embeddings = get_embeddings(provider)
        self.db = self._init_db()

    def _init_db(self) -> Chroma:
        """Helper to safely initialize ChromaDB storage."""
        os.makedirs(settings.CHROMA_DB_PATH, exist_ok=True)
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=settings.CHROMA_DB_PATH
        )

    def add_candidate_resume(self, text: str, metadata: dict) -> List[str]:
        """
        Splits the raw candidate resume text into chunks and embeds/indexes them in ChromaDB.
        Uses langchain.text_splitter for chunking.
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_text(text)
        
        documents = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_index"] = i
            documents.append(Document(page_content=chunk, metadata=chunk_metadata))
            
        ids = self.db.add_documents(documents)
        return ids

    def search_similar_chunks(self, query: str, k: int = 5) -> List[Document]:
        """Searches ChromaDB for similarity against query text."""
        return self.db.similarity_search(query, k=k)

    def get_candidate_contexts(self) -> str:
        """
        Retrieves and formats all stored candidate segments grouped by candidate
        to be used as RAG context for QA.
        """
        collection = self.db._collection
        results = collection.get()
        
        if not results or not results["documents"]:
            return "No candidate resumes found in the database."
            
        formatted_contexts = []
        candidates_data = {}
        
        for doc, meta in zip(results["documents"], results["metadatas"]):
            name = meta.get("candidate_name", "Unknown")
            email = meta.get("email", "N/A")
            skills = meta.get("skills", "")
            
            if name not in candidates_data:
                candidates_data[name] = {"email": email, "skills": skills, "chunks": []}
            candidates_data[name]["chunks"].append(doc)
            
        for name, data in candidates_data.items():
            chunks_text = "\n".join(data["chunks"])
            formatted_contexts.append(
                f"Candidate: {name}\n"
                f"Email: {data['email']}\n"
                f"Skills: {data['skills']}\n"
                f"Resume Content Snippets:\n{chunks_text}\n"
                f"---"
            )
            
        return "\n\n".join(formatted_contexts)

    def get_all_candidates_metadata(self) -> List[dict]:
        """Returns unique candidate metadatas registered in the db."""
        collection = self.db._collection
        results = collection.get()
        if not results or not results["metadatas"]:
            return []
            
        seen = set()
        candidates = []
        for meta in results["metadatas"]:
            name = meta.get("candidate_name")
            if name and name not in seen:
                seen.add(name)
                candidates.append(meta)
        return candidates

    def clear_database(self):
        """Resets/wipes the collection and local persistent files."""
        try:
            collection = self.db._collection
            results = collection.get()
            if results and results["ids"]:
                collection.delete(ids=results["ids"])
        except Exception as e:
            # Fallback: recreate db
            try:
                self.db.delete_collection()
                self.db = self._init_db()
            except Exception as inner_e:
                raise RuntimeError(f"Failed to clear database: {e}. Inner: {inner_e}")
