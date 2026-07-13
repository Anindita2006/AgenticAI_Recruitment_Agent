"""
Agent orchestration for the TechVest Recruitment Agent, built as a real
LangGraph StateGraph (spec.md section 4.1, Option A).

Nodes (spec.md section 4.3):
- parse    -> parse_resume_node: Parse one candidate's resume       (role: Resume Analyst)
- score    -> score_candidate_node: Score one parsed profile        (role: Scorer)
- schedule -> check_availability_node / propose_interview_node      (role: Coordinator)
- decide   -> the planner: picks the next (action, candidate_id) from the set of
  currently valid actions. Uses an LLM if OPENAI_API_KEY is set, so the agent
  genuinely chooses its own tool order within bounds; otherwise falls back to a
  fixed parse -> score -> availability -> propose priority.
- audit    -> finalize_node: builds the shortlist, runs the fairness guardrail,
  and persists the audit log, even on a partial/error stop (role: Auditor)

Guardrail 1 (human-in-the-loop) is wired as a genuine LangGraph `interrupt()`
before the schedule node fires `propose_interview`, checkpointed via
MemorySaver so the run is pause/resumable. Because one run processes multiple
candidates, the pause is acknowledged immediately so the graph can continue
scheduling/scoring other candidates - the tool itself still never actually
"fires" (no confirmation code) until a human calls `approve_interview`.
"""
from src.models import (
    AgentState, TrajectoryStep, ProposedInterview, CandidateProfile, ScoreCard,
    CriterionScore, TimeSlot, Rubric, Criterion, Project, GuardrailStatus,
)
from src.tools import parse_resume, score_candidate, check_availability
from src.rubric import build_rubric
from src.llm import llm_available, get_llm, AgentDecision
from src.guardrails import (
    check_human_gate, check_step_cap, check_injection,
    sanitize_resume, check_fairness, persist_audit_log
)
from src.second_opinion import second_opinion_available, run_second_opinion
from datetime import datetime
from typing import Optional
import os
import re
import uuid

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import interrupt, Command


# ─────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────

CANDIDATE_IDS = ["priya", "rahul", "meera"]
RESUME_FILES = {
    "priya": "data/resume_priya.txt",
    "rahul": "data/resume_rahul.txt",
    "meera": "data/resume_meera.txt",
}


# ─────────────────────────────────────────────────────────
# Initialization
# ─────────────────────────────────────────────────────────

def load_resume_text(candidate_id: str) -> str:
    """Load resume text from file."""
    filepath = RESUME_FILES.get(candidate_id)
    if not filepath or not os.path.exists(filepath):
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def load_job_description() -> str:
    """Load JD text from file."""
    filepath = "data/job_description.txt"
    if not os.path.exists(filepath):
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def initialize_state() -> AgentState:
    """Create and initialize the agent state."""
    state = AgentState(
        job_description=load_job_description(),
        rubric=build_rubric(),
        candidates=list(CANDIDATE_IDS),
        status="running",
    )

    for cid in CANDIDATE_IDS:
        state.resume_texts[cid] = load_resume_text(cid)

    # Log initialization
    state.trajectory.append(TrajectoryStep(
        step_number=1,
        thought=f"Initialized recruitment agent for {len(state.candidates)} candidates: "
                f"{', '.join(state.candidates)}. JD loaded. Rubric ready.",
        action="initialize",
        action_arguments={"candidates": state.candidates},
        observation=f"Ready to process {len(state.candidates)} candidates.",
        timestamp=datetime.now().isoformat(),
        role="Coordinator",
    ))

    return state


def add_custom_candidate(state: AgentState, name: str, resume_text: str) -> str:
    """
    Add an arbitrary candidate (a 4th candidate, or a hostile/adversarial
    resume for peer review testing) to an in-progress or completed agent
    state. The agent will pick them up on the next run() call.

    Returns the generated candidate_id.
    """
    base_id = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "candidate"
    candidate_id = base_id
    suffix = 1
    while candidate_id in state.candidates:
        suffix += 1
        candidate_id = f"{base_id}_{suffix}"

    state.candidates.append(candidate_id)
    state.profiles[candidate_id] = None
    state.scorecards[candidate_id] = None
    state.availability[candidate_id] = None
    state.resume_texts[candidate_id] = resume_text

    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought=f"Human added a new candidate '{name}' ({candidate_id}) for peer-review testing "
                f"(e.g. a 4th candidate or an adversarial resume). Will process on next run.",
        action="add_candidate",
        action_arguments={"candidate_id": candidate_id, "name": name},
        observation=f"Candidate {candidate_id} added to the run queue.",
        timestamp=datetime.now().isoformat(),
        role="Coordinator",
    ))

    return candidate_id


def find_proposal(state: AgentState, candidate_id: str) -> Optional[ProposedInterview]:
    """Look up the live (possibly since-approved/rejected) proposal for a candidate."""
    for p in state.proposed_interviews:
        if p.candidate_id == candidate_id:
            return p
    return None


# ─────────────────────────────────────────────────────────
# Node Functions - each acts on exactly one candidate
# ─────────────────────────────────────────────────────────

def parse_resume_node(state: AgentState, candidate_id: str) -> AgentState:
    """Node: Parse the given candidate's resume. Role: Resume Analyst."""
    if state.profiles.get(candidate_id) is not None:
        return state  # already parsed - no-op safety net

    resume_text = state.resume_texts.get(candidate_id, "")

    # Guardrail: Check for prompt injection
    injection_detected = check_injection(resume_text, state, candidate_id)

    # Sanitize resume (strip injection markers but KEEP all legitimate content)
    clean_resume = sanitize_resume(resume_text) if injection_detected else resume_text

    # Parse the resume
    profile = parse_resume(clean_resume, candidate_id)
    state.profiles[candidate_id] = profile

    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought=f"Parsing resume for {candidate_id} ({profile.name}). "
                f"Found {len(profile.skills)} skills, {len(profile.projects)} projects.",
        action="parse_resume",
        action_arguments={"candidate_id": candidate_id},
        observation=f"Profile extracted for {candidate_id}: "
                    f"Education: {profile.education[:50]}... | "
                    f"Skills: {', '.join(profile.skills[:5])} | "
                    f"Projects: {len(profile.projects)}",
        timestamp=datetime.now().isoformat(),
        role="Resume Analyst",
    ))

    return state


def score_candidate_node(state: AgentState, candidate_id: str) -> AgentState:
    """Node: Score the given candidate's parsed profile. Role: Scorer."""
    if state.scorecards.get(candidate_id) is not None:
        return state  # already scored - no-op safety net

    profile = state.profiles.get(candidate_id)
    if profile is None:
        return state

    scorecard = score_candidate(profile, state.rubric)
    state.scorecards[candidate_id] = scorecard

    criterion_details = "; ".join(f"{k}: {v.score}/5" for k, v in scorecard.scores.items())
    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought=f"Scored {candidate_id} against rubric. "
                f"Weighted total: {scorecard.weighted_total}%. "
                f"Recommendation: {scorecard.recommendation.upper()}.",
        action="score_candidate",
        action_arguments={"candidate_id": candidate_id},
        observation=f"ScoreCard for {candidate_id}: "
                    f"Total: {scorecard.weighted_total}% | "
                    f"Recommendation: {scorecard.recommendation} | "
                    f"Details: {criterion_details}",
        timestamp=datetime.now().isoformat(),
        role="Scorer",
    ))

    return state


def check_availability_node(state: AgentState, candidate_id: str) -> AgentState:
    """Node: Check availability for the given candidate. Role: Coordinator."""
    scorecard = state.scorecards.get(candidate_id)
    if scorecard is None or state.availability.get(candidate_id) is not None:
        return state

    slots = check_availability(candidate_id)
    state.availability[candidate_id] = slots

    slot_details = "; ".join(f"{s.date} {s.time}" for s in slots)
    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought=f"Checking availability for {candidate_id} ({scorecard.recommendation}).",
        action="check_availability",
        action_arguments={"candidate_id": candidate_id},
        observation=f"Available slots for {candidate_id}: {slot_details}",
        timestamp=datetime.now().isoformat(),
        role="Coordinator",
    ))

    return state


def propose_interview_node(state: AgentState, candidate_id: str) -> AgentState:
    """
    Node: Propose an interview slot for the given candidate. Role: Coordinator.
    This is an ACTION node - it is gated by the human-in-the-loop guardrail.
    """
    scorecard = state.scorecards.get(candidate_id)
    if scorecard is None or scorecard.recommendation != "interview":
        return state

    already_proposed = any(p.candidate_id == candidate_id for p in state.proposed_interviews)
    if already_proposed:
        return state

    slots = state.availability.get(candidate_id) or []
    if not slots:
        return state

    slot = slots[0]

    # Check the human gate - it will block execution and log the gate check
    check_human_gate(state, "propose_interview", {
        "candidate_id": candidate_id,
        "slot": slot.model_dump()
    })

    proposal = ProposedInterview(candidate_id=candidate_id, slot=slot, status="pending_approval")
    state.proposed_interviews.append(proposal)

    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought=f"Proposing interview for {candidate_id} on {slot.date} at {slot.time}. "
                f"AWAITING HUMAN APPROVAL.",
        action="propose_interview",
        action_arguments={"candidate_id": candidate_id, "slot": slot.model_dump()},
        observation=f"Interview proposal for {candidate_id} created. "
                    f"Status: pending_approval. Human must approve before confirmation.",
        timestamp=datetime.now().isoformat(),
        role="Coordinator",
    ))

    return state


# ─────────────────────────────────────────────────────────
# Planner (decide)
# ─────────────────────────────────────────────────────────

DECISION_SYSTEM_PROMPT = """You are the planning module of the TechVest Recruitment Agent, an \
autonomous hiring assistant for the Junior AI Engineer role at TechVest Global.

Each turn, choose exactly ONE next action from the list of VALID actions you are given. Never \
invent an action or a candidate_id that is not in that list.

Reasoning rules:
1. If a candidate already has a profile, do not parse them again.
2. If a candidate already has a scorecard, do not score them again.
3. Prefer finishing one candidate's pipeline (parse -> score) before starting another's, unless \
   there is good reason to interleave (e.g. a late-added candidate needs to catch up).
4. Only check availability for candidates recommended "interview" or "hold", and only once they \
   have a scorecard. Only propose an interview once availability has already been checked.
5. propose_interview always pauses for human approval after being proposed - that is expected \
   and not an error.
6. Choose "finalize" only when it is the only valid action offered to you.
"""


def _summarize_state(state: AgentState) -> str:
    lines = []
    for cid in state.candidates:
        parsed = "parsed" if state.profiles.get(cid) is not None else "not parsed"
        scored = "scored" if state.scorecards.get(cid) is not None else "not scored"
        rec = state.scorecards[cid].recommendation if state.scorecards.get(cid) else "n/a"
        avail = "checked" if state.availability.get(cid) is not None else "not checked"
        proposed = "proposed" if any(p.candidate_id == cid for p in state.proposed_interviews) else "not proposed"
        lines.append(f"- {cid}: {parsed}, {scored} (recommendation={rec}), "
                     f"availability {avail}, interview {proposed}")
    return "\n".join(lines)


def _compute_valid_actions(state: AgentState) -> list[tuple[str, Optional[str]]]:
    unparsed = [c for c in state.candidates if state.profiles.get(c) is None]
    unscored = [
        c for c in state.candidates
        if state.profiles.get(c) is not None and state.scorecards.get(c) is None
    ]
    unchecked_availability = [
        c for c in state.candidates
        if state.scorecards.get(c) is not None
        and state.scorecards[c].recommendation in ("interview", "hold")
        and state.availability.get(c) is None
    ]
    unproposed = [
        c for c in state.candidates
        if state.scorecards.get(c) is not None
        and state.scorecards[c].recommendation == "interview"
        and state.availability.get(c) is not None
        and not any(p.candidate_id == c for p in state.proposed_interviews)
    ]

    valid: list[tuple[str, Optional[str]]] = []
    valid += [("parse_resume", c) for c in unparsed]
    valid += [("score_candidate", c) for c in unscored]
    valid += [("check_availability", c) for c in unchecked_availability]
    valid += [("propose_interview", c) for c in unproposed]
    if not valid:
        valid = [("finalize", None)]
    return valid


def _llm_decide(
    state: AgentState, valid_actions: list[tuple[str, Optional[str]]]
) -> tuple[str, Optional[str], str]:
    llm = get_llm().with_structured_output(AgentDecision, method="function_calling")
    valid_desc = "\n".join(f"- action={a} candidate_id={c}" for a, c in valid_actions)
    result = llm.invoke([
        {"role": "system", "content": DECISION_SYSTEM_PROMPT},
        {"role": "user", "content": f"Current state:\n{_summarize_state(state)}\n\n"
                                     f"Valid next actions (choose exactly one):\n{valid_desc}"},
    ])

    if (result.action, result.candidate_id) in valid_actions:
        return result.action, result.candidate_id, result.thought

    # The LLM picked something that wasn't offered - stay bounded, fall back safely
    fallback_action, fallback_candidate = valid_actions[0]
    return (
        fallback_action, fallback_candidate,
        f"[Guardrail: planner chose an action outside the valid set; "
        f"falling back to {fallback_action}] {result.thought}"
    )


# ─────────────────────────────────────────────────────────
# LangGraph wiring (spec.md section 4.1 / 4.3 / 7.2)
# ─────────────────────────────────────────────────────────

def _node_decide(state: AgentState) -> AgentState:
    """The `decide` node: picks the next (action, candidate_id), or routes to `audit`
    if the step cap (Guardrail 2) has been hit."""
    state.iteration_count += 1

    if check_step_cap(state):
        state.pending_action = "finalize"
        state.pending_candidate_id = None
        return state

    valid_actions = _compute_valid_actions(state)

    if llm_available():
        try:
            action, candidate_id, thought = _llm_decide(state, valid_actions)
        except Exception as e:
            action, candidate_id = valid_actions[0]
            thought = f"LLM planning failed ({e}); falling back to deterministic priority order."
    else:
        action, candidate_id = valid_actions[0]
        thought = ("Deterministic planning (no LLM configured): "
                   "parse -> score -> availability -> propose -> finalize, in that order.")

    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought=thought,
        action="decide",
        action_arguments={
            "chosen_action": action,
            "candidate_id": candidate_id,
            "valid_actions": [f"{a}:{c}" for a, c in valid_actions],
        },
        observation=f"Next action: {action}" + (f" for {candidate_id}" if candidate_id else ""),
        timestamp=datetime.now().isoformat(),
        role="Coordinator",
    ))

    state.pending_action = action
    state.pending_candidate_id = candidate_id
    return state


def _node_parse(state: AgentState) -> AgentState:
    return parse_resume_node(state, state.pending_candidate_id)


def _node_score(state: AgentState) -> AgentState:
    return score_candidate_node(state, state.pending_candidate_id)


def _node_schedule(state: AgentState) -> AgentState:
    """The `schedule` node: check_availability or propose_interview (spec.md 4.3).
    Guardrail 1 (human-in-the-loop): a real LangGraph `interrupt()` pauses the
    (checkpointed) graph run immediately before the action tool would fire."""
    if state.pending_action == "check_availability":
        return check_availability_node(state, state.pending_candidate_id)

    if state.pending_action == "propose_interview":
        cid = state.pending_candidate_id
        slots = state.availability.get(cid) or []
        scorecard = state.scorecards.get(cid)
        if scorecard is None or scorecard.recommendation != "interview" or not slots:
            return state
        if any(p.candidate_id == cid for p in state.proposed_interviews):
            return state

        interrupt({
            "type": "propose_interview_approval",
            "candidate_id": cid,
            "slot": slots[0].model_dump(),
            "message": "Guardrail 1: propose_interview requires human approval before it "
                       "may fire for real. The graph is paused here (checkpointed) and will "
                       "resume automatically to keep processing other candidates; the proposal "
                       "stays pending_approval until a human calls approve_interview().",
        })
        return propose_interview_node(state, cid)

    return state


def _node_audit(state: AgentState) -> AgentState:
    return finalize_node(state)


def _route_from_decide(state: AgentState) -> str:
    if state.pending_action == "parse_resume":
        return "parse"
    if state.pending_action == "score_candidate":
        return "score"
    if state.pending_action in ("check_availability", "propose_interview"):
        return "schedule"
    return "audit"


def _build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("decide", _node_decide)
    graph.add_node("parse", _node_parse)
    graph.add_node("score", _node_score)
    graph.add_node("schedule", _node_schedule)
    graph.add_node("audit", _node_audit)

    graph.add_edge(START, "decide")
    graph.add_conditional_edges("decide", _route_from_decide, {
        "parse": "parse", "score": "score", "schedule": "schedule", "audit": "audit",
    })
    graph.add_edge("parse", "decide")
    graph.add_edge("score", "decide")
    graph.add_edge("schedule", "decide")
    graph.add_edge("audit", END)

    # Explicitly allowlist our own pydantic model classes for msgpack
    # (de)serialization across checkpoints, instead of relying on the
    # permissive-with-warning default (which a future langgraph version may
    # make strict by default).
    serde = JsonPlusSerializer(allowed_msgpack_modules=[
        AgentState, CandidateProfile, ScoreCard, CriterionScore, TimeSlot,
        Rubric, Criterion, Project, GuardrailStatus, ProposedInterview, TrajectoryStep,
    ])
    return graph.compile(checkpointer=MemorySaver(serde=serde))


_GRAPH = _build_graph()


def finalize_node(state: AgentState) -> AgentState:
    """
    Node: Build (partial, if capped) shortlist, run fairness check, run the
    optional second-opinion pass, and persist audit log. Role: Auditor.
    """
    # Build ranked shortlist from whatever candidates have been fully processed -
    # this runs even on a step-cap / error stop so partial results are returned
    # per Guardrail 2 (spec.md 11.2).
    ranked = []
    for cid in state.candidates:
        scorecard = state.scorecards.get(cid)
        profile = state.profiles.get(cid)
        if scorecard is None or profile is None:
            continue

        # Find proposed action if any
        proposed_action = None
        for p in state.proposed_interviews:
            if p.candidate_id == cid:
                proposed_action = {
                    "type": "interview",
                    "slot": p.slot.model_dump(),
                    "status": p.status,
                    "confirmation_code": p.confirmation_code,
                }
                break

        # Build justification
        justification_parts = []
        if profile.education:
            justification_parts.append(
                f"Education: {profile.education.split(chr(10))[0] if chr(10) in profile.education else profile.education[:60]}"
            )
        if profile.projects:
            top_projects = [p.name for p in profile.projects[:2]]
            justification_parts.append(f"Projects: {'; '.join(top_projects)}")
        justification_parts.append(f"Score: {scorecard.weighted_total}% - {scorecard.recommendation.upper()}")

        if scorecard.recommendation == "reject":
            missing = [cn.replace("_", " ") for cn, cs in scorecard.scores.items() if cs.score <= 1]
            if missing:
                justification_parts.append(f"Missing/weak areas: {'; '.join(missing)}")

        ranked.append({
            "candidate_id": cid,
            "name": profile.name,
            "weighted_score": scorecard.weighted_total,
            "recommendation": scorecard.recommendation,
            "justification": " | ".join(justification_parts),
            "scorecard": {
                k: {"score": v.score, "weight": v.weight, "evidence": v.evidence}
                for k, v in scorecard.scores.items()
            },
            "proposed_action": proposed_action,
        })

    ranked.sort(key=lambda x: x["weighted_score"], reverse=True)
    for i, entry in enumerate(ranked):
        entry["rank"] = i + 1
    state.shortlist = ranked

    check_fairness(state)

    if second_opinion_available():
        run_second_opinion(state)

    audit_path = persist_audit_log(state)

    incomplete = state.status == "error"
    if not incomplete:
        state.status = "complete"

    if incomplete:
        thought = (f"Stopping early ({state.error_message or 'guardrail triggered'}). "
                   f"Partial shortlist built from {len(ranked)}/{len(state.candidates)} candidates. "
                   f"Run flagged as incomplete.")
        observation = (f"Task incomplete. {len(ranked)} of {len(state.candidates)} candidates ranked. "
                       f"Audit saved to {audit_path}.")
    else:
        thought = "All candidates processed. Shortlist built. Audit log persisted."
        observation = f"Task complete. {len(ranked)} candidates ranked. Audit saved to {audit_path}."

    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought=thought,
        action="finalize",
        action_arguments={"audit_path": audit_path},
        observation=observation,
        timestamp=datetime.now().isoformat(),
        role="Auditor",
    ))

    return state


# ─────────────────────────────────────────────────────────
# Agent Runner (LangGraph Plan -> Act -> Observe loop)
# ─────────────────────────────────────────────────────────

def run_agent(existing_state: Optional[AgentState] = None) -> AgentState:
    """
    Run the recruitment agent through its workflow via the compiled LangGraph.

    If `existing_state` is given, resumes from it (e.g. after a human adds a
    new candidate via add_custom_candidate) instead of starting fresh -
    already-processed candidates are left untouched.
    """
    state = existing_state if existing_state is not None else initialize_state()
    state.status = "running"
    state.error_message = ""
    state.pending_action = ""
    state.pending_candidate_id = None

    # A fresh thread per call: MemorySaver only needs to hold this run's
    # checkpoints long enough to support the interrupt/resume cycle below.
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        # spec.md 7.2 sizes this off max_iterations; here each business
        # iteration spans 2 graph steps (decide + worker) plus interrupt/resume
        # round-trips, so the structural safety net is scaled up accordingly -
        # the real guardrail is the max_iterations check inside `decide`.
        "recursion_limit": (state.max_iterations + 5) * 3,
    }

    result = _GRAPH.invoke(state, config=config)
    while isinstance(result, dict) and result.get("__interrupt__"):
        result = _GRAPH.invoke(Command(resume={"acknowledged": True}), config=config)

    if isinstance(result, dict):
        result.pop("__interrupt__", None)
        return AgentState(**result)
    return result
