from fastapi import FastAPI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
import chromadb
import fitz
from docx import Document
from dotenv import load_dotenv

print("All imports completed successfully!")
