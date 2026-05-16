"""
All the LLM logic lives here.

We talk to Groq, but Groq exposes an OpenAI-compatible API, so we use the
official `openai` SDK and just point base_url at Groq. That means everything
you learn here transfers 1:1 to real OpenAI later — just remove the base_url
and switch the API key + model name.

Two functions are exported:
  - analyze_resume(text)            -> ResumeAnalysis
  - compare_with_job(text, jd_text) -> JobMatch

Both use "JSON mode" (response_format={"type": "json_object"}) so the model is
forced to return parseable JSON. We then hand the JSON to Pydantic for shape
validation.
"""

from __future__ import annotations
import json
import os
from openai import OpenAI
from models import JobMatch, ResumeAnalysis

MODEL = "openai/gpt-oss-120b"

def client() -> OpenAI:
    """Build an OpenAI client pointed at Groq's OpenAI-compatible endpoint."""
    return OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
    )


# --- Prompts -----------------------------------------------------------------
#
# We keep prompts as plain strings so they're easy to read and tweak.
# Notice we describe the EXACT JSON shape we want back; this is the simplest
# form of "structured output". For stricter contracts you can switch to
# OpenAI's tool/function calling, but for a beginner project this is enough.

ANALYZE_PROMPT = """You are an expert technical recruiter and resume reviewer.

Analyze the resume below. Respond with VALID JSON that matches this schema:

{{
  "summary": "3-4 sentence summary of the candidate",
  "skills": ["skill1", "skill2", "..."],
  "experience": [
    {{"company": "...", "role": "...", "duration": "..."}}
  ],
  "improvements": ["specific suggestion 1", "specific suggestion 2"],
  "score": 75
}}

Rules:
- score is an integer from 0 to 100 reflecting overall resume quality.
- Be specific in "improvements" (e.g. "Quantify achievements with numbers"),
  not generic ("make it better").
- Use only information present in the resume; do not invent jobs or skills.

Resume text:
---
{resume_text}
---
"""


COMPARE_PROMPT = """You are an expert recruiter. Compare the resume to the job description.

Respond with VALID JSON in this exact shape:

{{
  "match_score": 80,
  "matching_skills": ["skills present in BOTH resume and JD"],
  "missing_skills": ["skills the JD asks for but the resume lacks"],
  "recommendation": "1-3 sentence hiring/improvement recommendation"
}}

Rules:
- match_score is an integer 0-100.
- Only list skills that are ACTUALLY in the JD; don't invent requirements.

Resume:
---
{resume_text}
---

Job Description:
---
{job_description}
---
"""


# --- Public functions --------------------------------------------------------


def analyze_resume(resume_text: str) -> ResumeAnalysis:
    """Send the resume text to the LLM and return a parsed ResumeAnalysis."""
    response = client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You output only valid JSON. No prose, no markdown."},
            {"role": "user", "content": ANALYZE_PROMPT.format(resume_text=resume_text)},
        ],
        response_format={"type": "json_object"},
        # Low temperature -> more deterministic, less creative.
        temperature=0.2,
    )

    raw_json = response.choices[0].message.content or "{}"
    data = json.loads(raw_json) # Parse the JSON string into a Python dict.
    # Pydantic validates the shape AND coerces types (e.g. "75" -> 75).
    return ResumeAnalysis(**data) # Unpack the dict into keyword args for ResumeAnalysis constructor.


def compare_with_job(resume_text: str, job_description: str) -> JobMatch:
    """Compare a resume against a job description; return a parsed JobMatch."""
    response = client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You output only valid JSON. No prose, no markdown."},
            {"role": "user","content": COMPARE_PROMPT.format(resume_text=resume_text,job_description=job_description)},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    raw_json = response.choices[0].message.content or "{}"
    data = json.loads(raw_json)
    return JobMatch(**data)
