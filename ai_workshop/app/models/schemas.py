from pydantic import BaseModel, Field
from typing import List, Optional

# --- Resume Parsing Schemas ---

class WorkExperience(BaseModel):
    job_title: str = Field(description="The title of the position held by the candidate")
    company: str = Field(description="Name of the company or organization")
    duration: str = Field(description="Duration or dates of employment, e.g., 'Jan 2021 - Present'")
    responsibilities: List[str] = Field(default=[], description="List of key responsibilities, achievements, or projects")

class Education(BaseModel):
    degree: str = Field(description="The degree earned, e.g., 'Bachelor of Science'")
    major: str = Field(description="The major or field of study, e.g., 'Computer Science'")
    institution: str = Field(description="The university, college, or school name")
    year: Optional[str] = Field(None, description="Graduation year or date range, e.g., '2020'")

class CandidateProfile(BaseModel):
    candidate_name: str = Field(description="Full name of the candidate")
    email: Optional[str] = Field(None, description="Email address of the candidate")
    phone: Optional[str] = Field(None, description="Phone number of the candidate")
    location: Optional[str] = Field(None, description="City, state, or country of residence")
    technical_skills: List[str] = Field(default=[], description="List of programming languages, tools, frameworks, and databases")
    soft_skills: List[str] = Field(default=[], description="List of soft skills, e.g., leadership, communication, team-work")
    experience: List[WorkExperience] = Field(default=[], description="List of professional work experiences")
    education: List[Education] = Field(default=[], description="List of educational qualifications")
    certifications: List[str] = Field(default=[], description="Certifications, licenses, or professional training certificates")
    summary: str = Field(description="A brief professional summary of the candidate's profile (2-3 sentences)")


# --- Candidate Matching & Scoring Schemas ---

class MatchResult(BaseModel):
    candidate_name: str = Field(description="Name of the matched candidate")
    email: Optional[str] = Field(None, description="Email of the matched candidate")
    overall_score: float = Field(description="Overall match score between 0 and 100 percentage")
    technical_skills_score: float = Field(description="Score for technical skills alignment between 0 and 100")
    soft_skills_score: float = Field(description="Score for soft skills alignment between 0 and 100")
    experience_score: float = Field(description="Score for work experience and relevance between 0 and 100")
    education_score: float = Field(description="Score for education alignment between 0 and 100")
    justification: str = Field(description="Detailed explanation/reasoning of the scores and fit")
    strengths: List[str] = Field(default=[], description="Key candidate strengths relative to the JD")
    gaps: List[str] = Field(default=[], description="Key gaps between candidate profile and JD")


# --- API Request / Response Schemas ---

class MatchRequest(BaseModel):
    job_description: str = Field(description="The text of the Job Description to evaluate candidates against")
    provider: Optional[str] = Field(None, description="LLM provider to use: 'openai' or 'gemini'. If None, uses default configuration.")

class MatchResponse(BaseModel):
    job_description_summary: str = Field(description="A brief summary of the job requirements")
    match_results: List[MatchResult] = Field(description="List of candidates matched and ranked by overall score")

class QueryRequest(BaseModel):
    question: str = Field(description="Natural language question to ask about the uploaded candidate resumes")
    provider: Optional[str] = Field(None, description="LLM provider to use: 'openai' or 'gemini'. If None, uses default configuration.")

class QueryResponse(BaseModel):
    answer: str = Field(description="Generated answer from RAG pipeline")
    sources: List[str] = Field(description="Source documents/candidate names used to answer the question")

class CandidateListResponse(BaseModel):
    candidates: List[CandidateProfile] = Field(description="List of all successfully parsed candidate profiles")
