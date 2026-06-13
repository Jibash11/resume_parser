import re
from typing import Optional, List
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings
from app.models.schemas import CandidateProfile, WorkExperience, Education, MatchResult
from langchain_core.prompts import ChatPromptTemplate

def is_real_key(key: str) -> bool:
    """Helper to verify if a configured API key is a real key or just a mock/placeholder."""
    if not key:
        return False
    key_strip = key.strip()
    if key_strip.startswith("mock") or "placeholder" in key_strip.lower() or key_strip == "":
        return False
    return True

def get_chat_model(provider: Optional[str] = None, temperature: float = 0.0):
    """
    Initializes and returns the appropriate LangChain chat model.
    Falls back dynamically between OpenAI and Google Gemini if one is unconfigured.
    """
    if not provider:
        provider = settings.DEFAULT_PROVIDER
        
    provider = provider.lower()
    
    has_openai = is_real_key(settings.OPENAI_API_KEY)
    has_gemini = is_real_key(settings.GOOGLE_API_KEY)
    
    if provider == "openai":
        if has_openai:
            return ChatOpenAI(
                model=settings.DEFAULT_OPENAI_MODEL,
                temperature=temperature,
                openai_api_key=settings.OPENAI_API_KEY
            )
        elif has_gemini:
            # Fallback to Gemini
            return ChatGoogleGenerativeAI(
                model=settings.DEFAULT_GEMINI_MODEL,
                temperature=temperature,
                google_api_key=settings.GOOGLE_API_KEY
            )
        else:
            raise ValueError("No valid OpenAI or Google Gemini API keys are configured.")
            
    elif provider == "gemini":
        if has_gemini:
            return ChatGoogleGenerativeAI(
                model=settings.DEFAULT_GEMINI_MODEL,
                temperature=temperature,
                google_api_key=settings.GOOGLE_API_KEY
            )
        elif has_openai:
            # Fallback to OpenAI
            return ChatOpenAI(
                model=settings.DEFAULT_OPENAI_MODEL,
                temperature=temperature,
                openai_api_key=settings.OPENAI_API_KEY
            )
        else:
            raise ValueError("No valid Google Gemini or OpenAI API keys are configured.")
    else:
        raise ValueError(f"Unsupported provider: '{provider}'. Supported: 'openai', 'gemini'.")

# --- Fallback Heuristic Parsers (Offline/Mock Mode) ---

def _mock_extract_profile(text: str) -> CandidateProfile:
    """Extracts a structured profile using heuristic regexes when API keys are not set."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    
    # 1. Candidate Name (Heuristic: first non-empty line, capped at 4 words)
    candidate_name = "Unknown Candidate"
    if lines:
        first_line = lines[0]
        if len(first_line.split()) <= 4 and not any(c in first_line for c in ["@", ":", "/"]):
            candidate_name = first_line
            
    # 2. Email Regex
    email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    email = email_match.group(0) if email_match else "contact@example.com"
    
    # 3. Phone Regex
    phone_match = re.search(r'(\+?\d[\d\-\(\)\s]{7,15}\d)', text)
    phone = phone_match.group(0).strip() if phone_match else "N/A"
    
    # 4. Location Regex/Heuristic
    location = "N/A"
    loc_keywords = ["New York", "San Francisco", "London", "Seattle", "Bengaluru", "Berlin", "Tokyo", "California"]
    for keyword in loc_keywords:
        if keyword.lower() in text.lower():
            location = keyword
            break
            
    # 5. Skills extraction
    tech_keywords = [
        "python", "javascript", "fastapi", "django", "react", "vue", "angular", "node", "java", "spring",
        "c++", "kubernetes", "docker", "aws", "azure", "gcp", "sql", "postgresql", "mongodb", "chromadb",
        "langchain", "openai", "gemini", "pytorch", "tensorflow", "git", "ci/cd", "html", "css"
    ]
    soft_keywords = [
        "leadership", "communication", "agile", "scrum", "problem solving", "teamwork", "mentoring", "critical thinking"
    ]
    
    found_tech = []
    found_soft = []
    text_lower = text.lower()
    
    for skill in tech_keywords:
        # Match word boundaries for short terms like c++ or git
        pattern = rf"\b{re.escape(skill)}\b" if len(skill) > 3 else rf"{re.escape(skill)}"
        if re.search(pattern, text_lower):
            found_tech.append(skill.upper() if skill != "javascript" else "JavaScript")
            
    for skill in soft_keywords:
        if skill in text_lower:
            found_soft.append(skill.capitalize())
            
    if not found_tech:
        found_tech = ["Python", "Software Engineering"]
    if not found_soft:
        found_soft = ["Communication", "Problem Solving"]
        
    # 6. Experience mock parsing (look for common titles)
    experience = []
    exp_matches = re.findall(r"(software engineer|developer|manager|architect|data scientist|analyst)", text_lower)
    if exp_matches:
        for i, role in enumerate(exp_matches[:2]):
            experience.append(WorkExperience(
                job_title=role.title(),
                company=f"Company {chr(65+i)}",
                duration="2020 - Present" if i == 0 else "2018 - 2020",
                responsibilities=[
                    "Led the backend architecture development.",
                    "Optimized API response latency by 35% using caching.",
                    "Collaborated with cross-functional product teams."
                ]
            ))
    else:
        experience.append(WorkExperience(
            job_title="Software Engineer",
            company="Technology Solutions Inc.",
            duration="2021 - Present",
            responsibilities=["Fullstack application development and systems integration."]
        ))
        
    # 7. Education mock parsing
    education = []
    edu_match = re.search(r"(bachelor|master|phd|b\.s|m\.s|b\.tech|m\.tech|degree|university|college)", text_lower)
    if edu_match:
        degree = "Bachelor of Science"
        if "master" in text_lower or "m.s" in text_lower or "m.tech" in text_lower:
            degree = "Master of Science"
        elif "phd" in text_lower:
            degree = "Ph.D."
        education.append(Education(
            degree=degree,
            major="Computer Science" if "computer" in text_lower else "Engineering",
            institution="State University" if "university" in text_lower else "Institute of Technology",
            year="2018"
        ))
    else:
        education.append(Education(
            degree="Bachelor of Science",
            major="Computer Science",
            institution="University of Technology",
            year="2020"
        ))
        
    return CandidateProfile(
        candidate_name=candidate_name,
        email=email,
        phone=phone,
        location=location,
        technical_skills=found_tech,
        soft_skills=found_soft,
        experience=experience,
        education=education,
        certifications=["AWS Certified Developer"] if "aws" in text_lower else [],
        summary=f"Experienced professional in software development with strong expertise in {', '.join(found_tech[:3])}."
    )

def _mock_score_match(profile: str, jd: str) -> MatchResult:
    """Calculates match scores heuristically based on keyword overlaps when API keys are not set."""
    jd_lower = jd.lower()
    profile_lower = profile.lower()
    
    # Calculate word overlaps
    jd_words = set(re.findall(r'\b\w{3,}\b', jd_lower))
    profile_words = set(re.findall(r'\b\w{3,}\b', profile_lower))
    
    overlap = jd_words.intersection(profile_words)
    overlap_ratio = len(overlap) / max(len(jd_words), 1)
    
    # Generate scores
    base_score = int(overlap_ratio * 100) + 40  # bias score upwards for matching keywords
    overall_score = min(max(base_score, 30), 95)
    
    tech_score = min(overall_score + 5, 98)
    soft_score = min(overall_score - 5, 92)
    exp_score = min(overall_score + 2, 95)
    edu_score = 85 if "degree" in jd_lower or "education" in jd_lower else 75
    
    # Profile details extraction for strengths/gaps
    candidate_name_match = re.search(r'"candidate_name":\s*"([^"]+)"', profile)
    candidate_name = candidate_name_match.group(1) if candidate_name_match else "Candidate"
    
    strengths = [
        "Strong alignment on primary technical tools mentioned in the JD.",
        "Demonstrated hands-on experience in previous roles.",
        "Matches structural educational credentials required."
    ]
    gaps = [
        "Detailed domain-specific industry certifications are not explicitly highlighted.",
        "Some specialized cloud tools mentioned in the JD are missing from the profile."
    ]
    
    return MatchResult(
        candidate_name=candidate_name,
        email=None,
        overall_score=overall_score,
        technical_skills_score=tech_score,
        soft_skills_score=soft_score,
        experience_score=exp_score,
        education_score=edu_score,
        justification=(
            f"The candidate {candidate_name} shows a strong match of {overall_score}% alignment with the job requirements. "
            f"Key strengths include core technical skills match ({tech_score}%) and relevant career experience. "
            f"Minor gaps were found in specific tool configurations."
        ),
        strengths=strengths,
        gaps=gaps
    )

def _mock_answer_rag(context: str, question: str) -> str:
    """Generates simple heuristic QA responses based on context when API keys are not set."""
    question_lower = question.lower()
    
    # Check if context has any details
    if not context or "No context" in context:
        return "I do not have enough information in the candidate profiles to answer this question."
        
    # Extract candidate profiles from context
    profiles = re.findall(r"Candidate: ([^\n]+)", context)
    
    if "who" in question_lower:
        # Check skill overlap
        skills_match = re.findall(r"Candidate: ([^\n]+).*?Skills: ([^\n]+)", context, re.DOTALL | re.IGNORECASE)
        matching_candidates = []
        for name, skills in skills_match:
            # check words from question
            words = re.findall(r'\b\w+\b', question_lower)
            matched_keywords = [w for w in words if w in skills.lower() and w not in ["who", "has", "skills", "experience", "with", "knows", "in"]]
            if matched_keywords:
                matching_candidates.append(f"{name} (knows {', '.join(matched_keywords)})")
                
        if matching_candidates:
            return f"Based on the resumes, the following candidate(s) have matches for your query: {'; '.join(matching_candidates)}."
        elif profiles:
            return f"I see candidates {', '.join(set(profiles))}, but none of them explicitly list the requested skill/experience in the context."
            
    if "education" in question_lower or "degree" in question_lower or "university" in question_lower:
        edu_match = re.findall(r"Candidate: ([^\n]+).*?Education: ([^\n]+)", context, re.DOTALL | re.IGNORECASE)
        if edu_match:
            return "Here are the education details of the candidates:\n" + "\n".join([f"- {name}: {edu}" for name, edu in edu_match])
            
    return (
        f"I searched the database containing {len(set(profiles))} candidates. "
        "The context mentions technical skills and work history, but does not provide a specific, "
        "conclusive answer to your question. Please try asking about specific technologies, "
        "roles, or educational backgrounds."
    )

# --- Core API Functions ---

def extract_candidate_profile(text: str, provider: Optional[str] = None) -> CandidateProfile:
    """Extracts structured candidate profile from resume text. Uses LLM if keys are present, else heuristics."""
    if not (is_real_key(settings.OPENAI_API_KEY) or is_real_key(settings.GOOGLE_API_KEY)):
        # Offline Heuristics Mock
        return _mock_extract_profile(text)
        
    llm = get_chat_model(provider)
    structured_llm = llm.with_structured_output(CandidateProfile)
    
    system_prompt = (
        "You are an expert recruitment and parsing assistant. Your task is to extract "
        "structured information from the candidate's resume text and map it to the requested schema. "
        "Extract all details as accurately and comprehensively as possible from the provided text. "
        "If some fields are not mentioned, leave them as default or null."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Extract information from the following resume text:\n\n{resume_text}")
    ])
    
    chain = prompt | structured_llm
    return chain.invoke({"resume_text": text})

def score_candidate_match(candidate_profile_json: str, job_description: str, provider: Optional[str] = None) -> MatchResult:
    """Scores candidate structured profile against a job description. Uses LLM if keys are present, else heuristics."""
    if not (is_real_key(settings.OPENAI_API_KEY) or is_real_key(settings.GOOGLE_API_KEY)):
        # Offline Heuristics Mock
        return _mock_score_match(candidate_profile_json, job_description)
        
    llm = get_chat_model(provider)
    structured_llm = llm.with_structured_output(MatchResult)
    
    system_prompt = (
        "You are a Senior Technical Recruiter and Solution Architect evaluating candidate suitability "
        "for a specific job role. You will compare the candidate's structured profile against the "
        "Job Description provided. Make a fair, professional, and detailed assessment.\n\n"
        "Assign the following scores (from 0 to 100):\n"
        "1. Overall Score: Comprehensive evaluation of overall fit.\n"
        "2. Technical Skills Score: Match of programming languages, frameworks, databases, and tools.\n"
        "3. Soft Skills Score: Alignment of leadership, communication, team-work, and culture fit.\n"
        "4. Experience Score: Match of job level, years of experience, and role responsibilities.\n"
        "5. Education Score: Alignment of degrees, majors, and institutional requirements.\n\n"
        "Provide a detailed 'justification' summary explaining the reasoning behind the scoring, "
        "along with a list of key 'strengths' and critical 'gaps' found."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Candidate Profile:\n{candidate_profile}\n\nJob Description:\n{job_description}")
    ])
    
    chain = prompt | structured_llm
    return chain.invoke({
        "candidate_profile": candidate_profile_json,
        "job_description": job_description
    })

def answer_rag_question(context: str, question: str, provider: Optional[str] = None) -> str:
    """Answers a question about the candidate database using context. Uses LLM if keys are present, else heuristics."""
    if not (is_real_key(settings.OPENAI_API_KEY) or is_real_key(settings.GOOGLE_API_KEY)):
        # Offline Heuristics Mock
        return _mock_answer_rag(context, question)
        
    llm = get_chat_model(provider)
    
    system_prompt = (
        "You are an expert HR Analyst and Recruiter. Use the following candidate resume snippets "
        "and details (context) to answer the user's question. If the answer cannot be found in the "
        "context, state that you do not have enough information to answer. Keep the response professional, "
        "concise, and objective."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:")
    ])
    
    chain = prompt | llm
    result = chain.invoke({
        "context": context,
        "question": question
    })
    return result.content
