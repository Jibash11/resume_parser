import json
from typing import Optional, List
from app.core.parser import parse_document
from app.core.llm import extract_candidate_profile, score_candidate_match, get_chat_model, is_real_key
from app.core.embedder import VectorStoreManager
from app.models.schemas import CandidateProfile, MatchResponse, MatchResult
from app.config import settings

def summarize_job_description(jd: str, provider: Optional[str] = None) -> str:
    """Generates a one-sentence summary of the job description."""
    if not (is_real_key(settings.OPENAI_API_KEY) or is_real_key(settings.GOOGLE_API_KEY)):
        words = jd.split()
        return " ".join(words[:12]) + "..." if len(words) > 12 else jd
        
    try:
        llm = get_chat_model(provider)
        prompt = f"Summarize the following job description in one brief sentence highlighting the role and key requirements:\n\n{jd}"
        res = llm.invoke(prompt)
        return res.content.strip()
    except Exception:
        words = jd.split()
        return " ".join(words[:12]) + "..."

class MatcherEngine:
    def __init__(self, provider: Optional[str] = None):
        self.provider = provider
        self.vector_manager = VectorStoreManager(provider)

    def parse_and_register_candidate(self, filename: str, file_content: bytes) -> CandidateProfile:
        """
        Extracts document text, runs LLM parser for structured candidate profile,
        stores the full profile and text chunks in the vector database.
        """
        # 1. Parse PDF/DOCX content to plain text
        raw_text = parse_document(filename, file_content)
        
        # 2. Extract structured profile
        profile = extract_candidate_profile(raw_text, self.provider)
        
        # 3. Index candidate in vector store
        # Store full profile JSON in metadata so matching can access full work experience/education
        metadata = {
            "candidate_name": profile.candidate_name,
            "email": profile.email or "",
            "phone": profile.phone or "",
            "location": profile.location or "",
            "skills": ", ".join(profile.technical_skills + profile.soft_skills),
            "summary": profile.summary,
            "profile_json": profile.model_dump_json()
        }
        self.vector_manager.add_candidate_resume(raw_text, metadata)
        
        return profile

    def match_candidates(self, job_description: str) -> MatchResponse:
        """
        Retrieves all candidate profiles from vector database, matches each candidate's profile
        against the Job Description, and returns ranked match results.
        """
        # 1. Retrieve candidate metadata list from Chroma
        candidates_meta = self.vector_manager.get_all_candidates_metadata()
        
        match_results = []
        jd_summary = summarize_job_description(job_description, self.provider)
        
        for meta in candidates_meta:
            name = meta.get("candidate_name")
            email = meta.get("email")
            profile_json = meta.get("profile_json")
            
            if not profile_json:
                # Fallback if profile_json is not stored
                summary = meta.get("summary", "")
                skills = meta.get("skills", "")
                profile_json = json.dumps({
                    "candidate_name": name,
                    "email": email,
                    "summary": summary,
                    "technical_skills": [s.strip() for s in skills.split(",") if s.strip()]
                })
            
            # Score candidate using LLM (or fallback heuristic)
            score_res = score_candidate_match(profile_json, job_description, self.provider)
            
            # Clean/fill response properties
            score_res.email = email if email else None
            score_res.candidate_name = name
            
            match_results.append(score_res)
            
        # 2. Sort candidates by overall match score descending
        match_results.sort(key=lambda x: x.overall_score, reverse=True)
        
        return MatchResponse(
            job_description_summary=jd_summary,
            match_results=match_results
        )
