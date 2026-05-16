"""
Pydantic models = the SHAPE of our data.

We use these for two things:
  1. Telling the LLM what JSON we want back (we describe the shape in the prompt).
  2. Validating + auto-documenting our FastAPI responses.

If the LLM returns JSON missing a field, Pydantic will raise a clear error
instead of silently giving us bad data.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ExperienceItem(BaseModel):
    company: str
    role: str
    duration: str  # free text, e.g. "Jan 2022 - Present" or "2 years"


class ResumeAnalysis(BaseModel):
    """Everything the analyzer returns for a single resume."""

    summary: str = Field(description="3-4 sentence overview of the candidate.")
    skills: list[str] = Field(description="Technical and soft skills found in the resume.")
    experience: list[ExperienceItem] = Field(description="Work experience entries.")
    improvements: list[str] = Field(description="Concrete suggestions to improve the resume.")
    score: int = Field(ge=0, le=100, description="Overall resume quality score, 0-100.")


class JobMatch(BaseModel):
    """Returned when the user uploads a resume AND a job description."""

    match_score: int = Field(ge=0, le=100, description="How well the resume matches the JD, 0-100.")
    matching_skills: list[str] = Field(description="Skills present in BOTH resume and JD.")
    missing_skills: list[str] = Field(description="Skills the JD asks for but the resume lacks.")
    recommendation: str = Field(description="Short hiring recommendation / advice for the candidate.")
