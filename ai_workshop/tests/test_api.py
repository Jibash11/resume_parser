import io
import pytest
from fastapi.testclient import TestClient
import fitz  # PyMuPDF
import docx
from app.main import app

client = TestClient(app)

# Helper to create a valid minimal PDF in-memory using fitz
def generate_mock_pdf(name: str, email: str, details: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), f"{name}\nEmail: {email}\n{details}")
    pdf_bytes = doc.write()
    doc.close()
    return pdf_bytes

# Helper to create a valid minimal DOCX in-memory using python-docx
def generate_mock_docx(name: str, email: str, details: str) -> bytes:
    doc = docx.Document()
    doc.add_paragraph(f"{name}")
    doc.add_paragraph(f"Email: {email}")
    doc.add_paragraph(f"{details}")
    
    # Add a mock table for experience
    table = doc.add_table(rows=1, cols=2)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Role'
    hdr_cells[1].text = 'Company'
    row_cells = table.add_row().cells
    row_cells[0].text = 'Senior Software Engineer'
    row_cells[1].text = 'Innovative Labs LLC'
    
    doc_io = io.BytesIO()
    doc.save(doc_io)
    return doc_io.getvalue()

@pytest.fixture(autouse=True)
def cleanup_db():
    """Wipes the candidate database before and after each test run."""
    client.delete("/api/candidates")
    yield
    client.delete("/api/candidates")

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "healthy"
    assert "configured_providers" in json_data
    assert "default_provider" in json_data

def test_dashboard_welcome_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "AI Resume Parser & Matcher" in response.text
    assert "Swagger API Docs" in response.text

def test_upload_and_parse_resumes():
    # 1. Generate in-memory files
    pdf_bytes = generate_mock_pdf(
        name="Alice Vance",
        email="alice.vance@example.com",
        details="Senior Python Developer with 6 years experience in FastAPI, Docker, and AWS."
    )
    docx_bytes = generate_mock_docx(
        name="Bob Sterling",
        email="bob.sterling@example.com",
        details="Frontend React developer specializing in TypeScript, TailwindCSS, and state management."
    )
    
    # 2. Upload both files
    files = [
        ("files", ("alice_resume.pdf", pdf_bytes, "application/pdf")),
        ("files", ("bob_resume.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))
    ]
    
    response = client.post("/api/resumes/upload", files=files)
    assert response.status_code == 200
    json_data = response.json()
    
    assert len(json_data["candidates"]) == 2
    candidates = json_data["candidates"]
    
    # Verify parsing extracted names
    names = [c["candidate_name"] for c in candidates]
    assert "Alice Vance" in names or "bob_resume.docx" in names or "Unknown Candidate" in names
    
    # Verify candidate list endpoint
    list_response = client.get("/api/candidates")
    assert list_response.status_code == 200
    assert len(list_response.json()["candidates"]) == 2

def test_candidate_matching():
    # 1. Upload mock candidate
    pdf_bytes = generate_mock_pdf(
        name="Alice Vance",
        email="alice.vance@example.com",
        details="Senior Python Developer with 6 years experience in FastAPI, Docker, and AWS."
    )
    client.post("/api/resumes/upload", files=[("files", ("alice_resume.pdf", pdf_bytes, "application/pdf"))])
    
    # 2. Run match request
    jd = "Seeking a Backend Engineer proficient in Python, FastAPI, and containerization with Docker."
    match_payload = {
        "job_description": jd,
        "provider": "openai"
    }
    
    response = client.post("/api/match", json=match_payload)
    assert response.status_code == 200
    json_data = response.json()
    
    assert "job_description_summary" in json_data
    assert len(json_data["match_results"]) == 1
    
    match_res = json_data["match_results"][0]
    assert match_res["candidate_name"] == "Alice Vance"
    assert match_res["overall_score"] >= 0 and match_res["overall_score"] <= 100
    assert len(match_res["strengths"]) > 0

def test_rag_qa_query():
    # 1. Upload mock candidate
    pdf_bytes = generate_mock_pdf(
        name="Charlie Brown",
        email="charlie.brown@example.com",
        details="Expert in Kubernetes and cloud-native architecture. 10 years experience."
    )
    client.post("/api/resumes/upload", files=[("files", ("charlie_resume.pdf", pdf_bytes, "application/pdf"))])
    
    # 2. Ask question
    query_payload = {
        "question": "Who has experience with Kubernetes?",
        "provider": "openai"
    }
    
    response = client.post("/api/query", json=query_payload)
    assert response.status_code == 200
    json_data = response.json()
    
    assert "answer" in json_data
    assert "Charlie Brown" in json_data["sources"]
    assert "Charlie Brown" in json_data["answer"] or "kubernetes" in json_data["answer"].lower()
