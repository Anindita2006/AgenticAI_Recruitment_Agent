"""
Pydantic data models for the TechVest Recruitment Agent.
"""
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class Project(BaseModel):
    name: str = Field(description="Project name")
    description: str = Field(description="Project description")
    technologies: list[str] = Field(default_factory=list, description="Technologies used")


class CandidateProfile(BaseModel):
    candidate_id: str = Field(description="Unique identifier (priya/rahul/meera)")
    name: str = Field(description="Candidate name")
    education: str = Field(description="Education background")
    skills: list[str] = Field(description="List of skills")
    years_of_experience: int = Field(default=0, description="Years of experience")
    projects: list[Project] = Field(default_factory=list, description="Relevant projects")
    certifications: list[str] = Field(default_factory=list, description="Certifications")
    communication_notes: str = Field(default="", description="Communication skill assessment")


class Criterion(BaseModel):
    name: str = Field(description="Criterion name (e.g., python_proficiency)")
    weight: float = Field(description="Weight as decimal (e.g., 0.25 for 25%)")
    description: str = Field(description="What this criterion measures")
    source_in_jd: str = Field(description="Where this appears in JD: 'Required' or 'Nice-to-have'")


class Rubric(BaseModel):
    criteria: list[Criterion] = Field(description="All scoring criteria")


class CriterionScore(BaseModel):
    score: int = Field(ge=0, le=5, description="Score 0-5")
    weight: float = Field(description="Weight as decimal")
    evidence: str = Field(description="Specific resume line/section justifying the score")


class ScoreCard(BaseModel):
    candidate_id: str = Field(description="Candidate ID")
    scores: dict[str, CriterionScore] = Field(description="criterion_name -> score detail")
    weighted_total: float = Field(description="Weighted total score (0-100)")
    recommendation: str = Field(description="'interview', 'hold', or 'reject'")


class TimeSlot(BaseModel):
    date: str = Field(description="Date string YYYY-MM-DD")
    time: str = Field(description="Time string HH:MM")
    duration_minutes: int = Field(default=60, description="Duration in minutes")


class ProposedInterview(BaseModel):
    candidate_id: str = Field(description="Candidate ID")
    slot: TimeSlot = Field(description="Proposed time slot")
    status: str = Field(default="pending_approval", description="pending_approval | approved | rejected")
    confirmation_code: Optional[str] = Field(
        default=None, description="Set once a human approves and the booking tool confirms"
    )


class TrajectoryStep(BaseModel):
    step_number: int = Field(description="Sequential step number")
    thought: str = Field(description="Agent's reasoning before acting")
    action: str = Field(description="Tool name called")
    action_arguments: dict = Field(default_factory=dict, description="Arguments passed to tool")
    observation: str = Field(description="What the tool returned")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="When step occurred")
    role: str = Field(
        default="",
        description="Which specialised role performed this step: Résumé Analyst | Scorer | "
                    "Coordinator | Auditor | Guardrail"
    )


class GuardrailStatus(BaseModel):
    human_in_loop_active: bool = Field(default=True, description="Human gate is active")
    step_cap_reached: bool = Field(default=False, description="Iteration cap hit")
    injection_detected: bool = Field(default=False, description="Prompt injection attempt caught")
    fairness_verified: bool = Field(default=False, description="Fairness check passed")
    audit_logged: bool = Field(default=False, description="Decision audit persisted")


class AgentState(BaseModel):
    """The full state of the Recruitment Agent."""
    job_description: str = Field(default="", description="Raw JD text")
    rubric: Optional[Rubric] = Field(default=None, description="Scoring rubric")
    candidates: list[str] = Field(default_factory=list, description="List of candidate IDs")
    resume_texts: dict[str, str] = Field(
        default_factory=dict,
        description="Raw resume text keyed by candidate_id, including dynamically added candidates"
    )
    profiles: dict[str, Optional[CandidateProfile]] = Field(
        default_factory=lambda: {"priya": None, "rahul": None, "meera": None},
        description="Parsed profiles keyed by candidate_id"
    )
    scorecards: dict[str, Optional[ScoreCard]] = Field(
        default_factory=lambda: {"priya": None, "rahul": None, "meera": None},
        description="Scorecards keyed by candidate_id"
    )
    shortlist: list[dict] = Field(default_factory=list, description="Ranked candidates list")
    availability: dict[str, Optional[list[TimeSlot]]] = Field(
        default_factory=lambda: {"priya": None, "rahul": None, "meera": None},
        description="Available slots keyed by candidate_id"
    )
    proposed_interviews: list[ProposedInterview] = Field(
        default_factory=list,
        description="Pending interview proposals"
    )
    trajectory: list[TrajectoryStep] = Field(
        default_factory=list,
        description="Full reasoning trace"
    )
    guardrail_status: GuardrailStatus = Field(
        default_factory=GuardrailStatus,
        description="Status of all guardrails"
    )
    iteration_count: int = Field(default=0, description="Current iteration number")
    max_iterations: int = Field(default=20, description="Hard cap on iterations")
    status: str = Field(default="running", description="running | complete | error")
    error_message: str = Field(default="", description="Error message if status=error")
    second_opinion: Optional[dict] = Field(
        default=None,
        description="Results of the optional second-LLM re-ranking pass (stretch goal 14.4), if run"
    )

    # ── LangGraph routing (transient) ──
    # Written by the `decide` node and read by the conditional edge that
    # routes to `parse` / `score` / `schedule` / `audit`. Not meaningful
    # outside of a single graph run.
    pending_action: str = Field(default="", description="Action chosen by the planner for this turn")
    pending_candidate_id: Optional[str] = Field(
        default=None, description="Candidate targeted by pending_action, if any"
    )