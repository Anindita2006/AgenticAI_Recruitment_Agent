"""
LLM integration for the TechVest Recruitment Agent.

All LLM calls are optional: if OPENAI_API_KEY is not set (or a call fails),
parse_resume, score_candidate, and the planner fall back to their
deterministic implementations. See tools.py and agent.py.
"""
import os
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def llm_available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def model_name() -> str:
    return DEFAULT_MODEL


@lru_cache(maxsize=1)
def get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=DEFAULT_MODEL, temperature=0)


# ─────────────────────────────────────────────────────────
# Structured output schemas for LLM calls
# ─────────────────────────────────────────────────────────

class LLMCriterionScore(BaseModel):
    criterion_name: str = Field(description="Exact rubric criterion name")
    score: int = Field(ge=0, le=5, description="Score 0-5")
    evidence: str = Field(description="Specific resume line/section supporting this score")


class LLMScoreOutput(BaseModel):
    criterion_scores: list[LLMCriterionScore] = Field(description="One entry per rubric criterion")


class AgentDecision(BaseModel):
    thought: str = Field(description="Reasoning for the chosen next action")
    action: str = Field(
        description="One of: parse_resume, score_candidate, check_availability, propose_interview, finalize"
    )
    candidate_id: Optional[str] = Field(default=None, description="Target candidate id, or null for finalize")
