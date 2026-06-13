import json
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Header
from app.models.schemas import (
    MatchRequest,
    MatchResponse,
    QueryRequest,
    QueryResponse,
    CandidateProfile,
    CandidateListResponse
)
from app.core.matcher import MatcherEngine
from app.core.embedder import VectorStoreManager
from app.core.llm import answer_rag_question, is_real_key
from app.config import settings

router = APIRouter(prefix="/api")

def get_engine_and_manager(provider_override: Optional[str] = None):
    """Factory helper to fetch matching engine and vector manager using custom provider override."""
    provider = provider_override or settings.DEFAULT_PROVIDER
    return MatcherEngine(provider=provider), VectorStoreManager(provider=provider)

@router.post("/resumes/upload", response_model=CandidateListResponse)
async def upload_resumes(
    files: List[UploadFile] = File(...),
    x_provider: Optional[str] = Header(None, alias="X-Provider")
):
    """
    Uploads one or more candidate resumes (PDF or DOCX), parses and extracts candidate profiles,
    and indexes them in the ChromaDB vector store.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
        
    engine, _ = get_engine_and_manager(x_provider)
    parsed_candidates = []
    failed_files = []
    
    for file in files:
        try:
            content = await file.read()
            profile = engine.parse_and_register_candidate(file.filename, content)
            parsed_candidates.append(profile)
        except Exception as e:
            failed_files.append({"filename": file.filename, "error": str(e)})
            
    if failed_files and not parsed_candidates:
        raise HTTPException(
            status_code=422,
            detail=f"All upload parses failed: {failed_files}"
        )
        
    return CandidateListResponse(candidates=parsed_candidates)

@router.post("/match", response_model=MatchResponse)
async def match_candidates(
    request: MatchRequest,
    x_provider: Optional[str] = Header(None, alias="X-Provider")
):
    """
    Evaluates all registered candidates against a Job Description.
    Returns ranked match scoring breakdown and reasoning.
    """
    provider = request.provider or x_provider
    engine, _ = get_engine_and_manager(provider)
    
    try:
        response = engine.match_candidates(request.job_description)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Matching calculation failed: {str(e)}")

@router.post("/query", response_model=QueryResponse)
async def query_candidates(
    request: QueryRequest,
    x_provider: Optional[str] = Header(None, alias="X-Provider")
):
    """
    Retrieval-Augmented Generation (RAG) query.
    Answers natural language questions about all parsed candidate details.
    """
    provider = request.provider or x_provider
    _, manager = get_engine_and_manager(provider)
    
    try:
        # 1. Retrieve grouped context representing all resumes
        context = manager.get_candidate_contexts()
        
        # 2. Invoke QA answering using the context
        answer = answer_rag_question(context, request.question, provider)
        
        # 3. Retrieve source list (candidate names)
        metadatas = manager.get_all_candidates_metadata()
        sources = [m.get("candidate_name", "Unknown") for m in metadatas]
        
        return QueryResponse(answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG query answering failed: {str(e)}")

@router.get("/candidates", response_model=CandidateListResponse)
async def list_candidates():
    """Returns a list of all parsed candidate profiles registered in the system."""
    _, manager = get_engine_and_manager()
    candidates = []
    
    try:
        metadata_list = manager.get_all_candidates_metadata()
        for meta in metadata_list:
            profile_json = meta.get("profile_json")
            if profile_json:
                candidates.append(CandidateProfile(**json.loads(profile_json)))
            else:
                # Fallback build from headers
                candidates.append(CandidateProfile(
                    candidate_name=meta.get("candidate_name", "Unknown"),
                    email=meta.get("email") or None,
                    phone=meta.get("phone") or None,
                    location=meta.get("location") or None,
                    summary=meta.get("summary", ""),
                    technical_skills=[s.strip() for s in meta.get("skills", "").split(",") if s.strip()]
                ))
        return CandidateListResponse(candidates=candidates)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch candidate list: {str(e)}")

@router.delete("/candidates")
async def clear_candidates():
    """Resets the vector database and candidate records."""
    _, manager = get_engine_and_manager()
    try:
        manager.clear_database()
        return {"status": "success", "message": "Successfully cleared candidate database and vector index."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reset candidates: {str(e)}")

@router.get("/health")
async def health_check():
    """Health check endpoint indicating model provider configuration state."""
    return {
        "status": "healthy",
        "configured_providers": {
            "openai": is_real_key(settings.OPENAI_API_KEY),
            "gemini": is_real_key(settings.GOOGLE_API_KEY)
        },
        "default_provider": settings.DEFAULT_PROVIDER
    }
