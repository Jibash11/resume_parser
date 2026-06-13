import io
import os
import fitz  # PyMuPDF
import docx
from typing import Union

def parse_pdf(file_content: bytes) -> str:
    """Extracts raw text from a PDF file provided as bytes."""
    text = []
    # fitz.open with stream and filetype allows parsing directly from memory bytes
    with fitz.open(stream=file_content, filetype="pdf") as doc:
        for page in doc:
            text.append(page.get_text())
    return "\n".join(text)

def parse_docx(file_content: bytes) -> str:
    """Extracts text from paragraphs and tables in a DOCX file provided as bytes."""
    doc_file = io.BytesIO(file_content)
    doc = docx.Document(doc_file)
    full_text = []
    
    # Extract from paragraphs
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text.strip())
            
    # Extract from tables (candidates often use tables for experience/skills structuring)
    for table in doc.tables:
        for row in table.rows:
            row_text = []
            for cell in row.cells:
                cell_val = cell.text.strip()
                if cell_val:
                    row_text.append(cell_val)
            # Remove consecutive duplicate text from merged cells
            cleaned_row = []
            for val in row_text:
                if not cleaned_row or val != cleaned_row[-1]:
                    cleaned_row.append(val)
            if cleaned_row:
                full_text.append(" | ".join(cleaned_row))
                
    return "\n".join(full_text)

def parse_document(filename: str, file_content: bytes) -> str:
    """
    Main entrypoint to parse a document's content based on its filename extension.
    Supports PDF and DOCX formats.
    """
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        raw_text = parse_pdf(file_content)
    elif ext in [".docx", ".doc"]:
        raw_text = parse_docx(file_content)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Only .pdf and .docx are supported.")
    
    # Clean up and normalize whitespace
    lines = [line.strip() for line in raw_text.splitlines()]
    cleaned_lines = [line for line in lines if line]
    return "\n".join(cleaned_lines)
