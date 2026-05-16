"""
Endpoints:
  GET  /          -> health check
  POST /analyze   -> upload a resume PDF, get a structured analysis
  POST /compare   -> upload a resume PDF + paste a job description, get a match report
"""

from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from analyzer import analyze_resume, compare_with_job
from models import JobMatch, ResumeAnalysis
from pdf_utils import extract_text_from_pdf

load_dotenv()

app = FastAPI(
    title="Resume Analyzer",
    description="Upload a resume PDF and get an AI-powered analysis.",
    version="0.1.0",
)


@app.get("/")
def health() -> dict:
    """Tiny health-check route so you can confirm the server is up."""
    return {"status": "ok", "message": "Resume Analyzer is running."}


@app.post("/analyze", response_model=ResumeAnalysis)
async def analyze(resume: UploadFile = File(...)) -> ResumeAnalysis:
    if not resume.filename or not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await resume.read()
    text = extract_text_from_pdf(pdf_bytes)
    if not text:
        raise HTTPException(
            status_code=400,
            detail="Could not extract any text from this PDF (it may be scanned/image-only).",
        )

    return analyze_resume(text)


@app.post("/compare", response_model=JobMatch)
async def compare(resume: UploadFile = File(..., description="Resume PDF"), job_description: str = Form(..., description="Plain-text job description"),) -> JobMatch:
    if not resume.filename or not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await resume.read()
    text = extract_text_from_pdf(pdf_bytes)
    if not text:
        raise HTTPException(
            status_code=400,
            detail="Could not extract any text from this PDF (it may be scanned/image-only).",
        )

    return compare_with_job(text, job_description)
