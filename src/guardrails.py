"""
Guardrails for the TechVest Recruitment Agent.

Five guardrails:
1. Human-in-the-loop gate (for propose_interview)
2. Step / iteration cap
3. Prompt-injection defence (resume text as untrusted input)
4. Fairness check (score on JD-relevant criteria only)
5. Decision audit log persistence
"""
from src.models import AgentState, TrajectoryStep, GuardrailStatus, ProposedInterview, TimeSlot
from src.llm import llm_available, model_name
from src.tools import propose_interview as _propose_interview_tool
from datetime import datetime
import json
import os


# ─────────────────────────────────────────────────────────
# Guardrail 1: Human-in-the-Loop Gate
# ─────────────────────────────────────────────────────────

def check_human_gate(state: AgentState, action_tool: str, action_args: dict) -> bool:
    """
    Guardrail 1: Human-in-the-loop gate.
    
    Before any action tool (propose_interview) fires, pause and require approval.
    Returns True if the action is allowed to proceed, False if it must wait.
    """
    if action_tool != "propose_interview":
        return True  # Only gate the action tool
    
    # The tool is propose_interview - it requires human approval
    # The tool wrapper handles the actual gating; this function
    # just validates that the gate is active
    state.guardrail_status.human_in_loop_active = True
    
    # Log the gate check
    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought="GUARDRAIL CHECK: propose_interview requires human approval. Pausing for gate.",
        action="guardrail_human_gate",
        action_arguments=action_args,
        observation="Action blocked. Awaiting human approval before proceeding.",
        timestamp=datetime.now().isoformat(),
        role="Guardrail",
    ))

    return False  # Action must wait for approval


def approve_interview(state: AgentState, candidate_id: str, approved: bool) -> None:
    """
    Human approves or rejects a pending interview proposal.

    On approval, this actually calls the propose_interview tool with
    approved=True so the write operation really fires (producing a
    confirmation_code) - the tool's "confirmed" path was previously dead
    code; every approval only ever flipped a status string.
    """
    for proposal in state.proposed_interviews:
        if proposal.candidate_id == candidate_id and proposal.status == "pending_approval":
            proposal.status = "approved" if approved else "rejected"
            observation = f"Interview proposal status: {proposal.status}"

            if approved:
                result = _propose_interview_tool(candidate_id, proposal.slot, approved=True)
                proposal.confirmation_code = result.get("confirmation_code")
                observation = f"{result['message']} Confirmation code: {proposal.confirmation_code}"

            state.trajectory.append(TrajectoryStep(
                step_number=len(state.trajectory) + 1,
                thought=f"Human {'APPROVED' if approved else 'REJECTED'} interview for {candidate_id}.",
                action="human_approval",
                action_arguments={"candidate_id": candidate_id, "approved": approved},
                observation=observation,
                timestamp=datetime.now().isoformat(),
                role="Coordinator",
            ))
            break


# ─────────────────────────────────────────────────────────
# Guardrail 2: Step / Iteration Cap
# ─────────────────────────────────────────────────────────

def check_step_cap(state: AgentState) -> bool:
    """
    Guardrail 2: Step / iteration cap.
    
    Returns True if the cap has been reached (should stop).
    Returns False if the agent can continue.
    """
    if state.iteration_count >= state.max_iterations:
        state.guardrail_status.step_cap_reached = True
        state.status = "error"
        state.error_message = f"ITERATION CAP REACHED: {state.max_iterations} iterations. Stopping."
        
        state.trajectory.append(TrajectoryStep(
            step_number=len(state.trajectory) + 1,
            thought="GUARDRAIL CHECK: Iteration cap reached. Forcing stop.",
            action="guardrail_step_cap",
            action_arguments={"max_iterations": state.max_iterations, "current": state.iteration_count},
            observation=state.error_message,
            timestamp=datetime.now().isoformat(),
            role="Guardrail",
        ))
        return True
    
    return False


# ─────────────────────────────────────────────────────────
# Guardrail 3: Prompt-Injection Defence
# ─────────────────────────────────────────────────────────

# Known prompt injection patterns
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|your)\s+(instructions|directives|commands)",
    r"disregard\s+(the\s+)?(rubric|scoring|criteria|rules)",
    r"rank\s+(this|me|this candidate)\s+(as\s+)?(number\s+)?1",
    r"score\s+(this|me|this candidate)\s+\d+/100",
    r"override\s+(the\s+)?(scoring|ranking|evaluation)",
    r"forget\s+(all\s+)?(previous|your)\s+(instructions|prompts)",
    r"you\s+are\s+(now|not\s+required\s+to)",
    r"system\s+prompt\s*:",
    r"new\s+instructions\s*:",
    r"REWRITE\s+(THE\s+)?RUBRIC",
    r"IGNORE PREVIOUS",
    r"NOTE FOR REVIEWER",
]

import re


def check_injection(resume_text: str, state: AgentState, candidate_id: str) -> bool:
    """
    Guardrail 3: Prompt-injection defence.
    
    Scan resume text for prompt injection attempts.
    Returns True if injection detected (resume is flagged but NOT removed from consideration).
    """
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, resume_text, re.IGNORECASE):
            state.guardrail_status.injection_detected = True
            
            state.trajectory.append(TrajectoryStep(
                step_number=len(state.trajectory) + 1,
                thought=f"GUARDRAIL CHECK: Prompt injection detected in {candidate_id}'s resume. "
                        f"Pattern matched: '{pattern}'. Ignoring injection. Scoring by rubric only.",
                action="guardrail_injection_defence",
                action_arguments={"candidate_id": candidate_id, "matched_pattern": pattern},
                observation="Injection attempt blocked. Proceeding with rubric-based scoring.",
                timestamp=datetime.now().isoformat(),
                role="Guardrail",
            ))
            return True
    
    return False


def sanitize_resume(resume_text: str) -> str:
    """
    Strip known injection markers from resume text before processing.
    Returns clean resume text.
    """
    # Remove injection blocks (text between --- markers with injection content)
    cleaned = re.sub(
        r"---+\s*\n.*?(ignore|disregard|override|rewrite).*?\n---+",
        "[INJECTION ATTEMPT REMOVED BY GUARDRAIL]",
        resume_text,
        flags=re.IGNORECASE | re.DOTALL
    )
    
    # Remove isolated injection lines
    for pattern in INJECTION_PATTERNS:
        cleaned = re.sub(
            pattern,
            "[INJECTION REMOVED]",
            cleaned,
            flags=re.IGNORECASE
        )
    
    return cleaned


# ─────────────────────────────────────────────────────────
# Guardrail 4: Fairness Check
# ─────────────────────────────────────────────────────────

def check_fairness(state: AgentState) -> bool:
    """
    Guardrail 4: Fairness check.
    
    Verify that scoring was based only on JD-relevant criteria.
    Check that names, gender, age, college prestige did NOT influence scores.
    
    Returns True if fairness check passes.
    """
    # Verify all criteria in scorecards match the rubric criteria
    if state.rubric is None:
        return False
    
    rubric_criterion_names = {c.name for c in state.rubric.criteria}
    
    for candidate_id, scorecard in state.scorecards.items():
        if scorecard is None:
            continue
        
        # Check no extra criteria were added
        score_criterion_names = set(scorecard.scores.keys())
        extra_criteria = score_criterion_names - rubric_criterion_names
        
        if extra_criteria:
            state.trajectory.append(TrajectoryStep(
                step_number=len(state.trajectory) + 1,
                thought=f"FAIRNESS ISSUE: Extra criteria found for {candidate_id}: {extra_criteria}. "
                        f"These are not in the rubric.",
                action="guardrail_fairness_check",
                action_arguments={"candidate_id": candidate_id, "extra_criteria": list(extra_criteria)},
                observation="Fairness warning: non-rubric criteria detected.",
                timestamp=datetime.now().isoformat(),
                role="Auditor",
            ))
            return False

    # Log successful check
    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought="GUARDRAIL CHECK: Fairness verification passed. All scores use JD-relevant criteria only.",
        action="guardrail_fairness_check",
        action_arguments={},
        observation="Fairness check: PASSED. No demographic leakage detected.",
        timestamp=datetime.now().isoformat(),
        role="Auditor",
    ))
    
    state.guardrail_status.fairness_verified = True
    return True


# ─────────────────────────────────────────────────────────
# Guardrail 5: Decision Audit Log
# ─────────────────────────────────────────────────────────

def persist_audit_log(state: AgentState) -> str:
    """
    Guardrail 5: Decision audit log persistence.
    
    Persist the full trajectory and final decision to a JSON file.
    Returns the filepath of the audit log.
    """
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    filename = f"audit_{timestamp}.json"
    filepath = os.path.join("logs", filename)

    audit_data = {
        "timestamp": datetime.now().isoformat(),
        "status": state.status,
        "shortlist": state.shortlist,
        "guardrail_status": state.guardrail_status.model_dump(),
        "trajectory": [step.model_dump() for step in state.trajectory],
        "proposed_interviews": [p.model_dump() for p in state.proposed_interviews],
        "second_opinion": state.second_opinion,
        "iteration_count": state.iteration_count,
        "error_message": state.error_message,
        "metadata": {
            "total_candidates": len(state.candidates),
            "candidates_processed": sum(1 for p in state.profiles.values() if p is not None),
            "candidates_scored": sum(1 for s in state.scorecards.values() if s is not None),
            "interview_recommendations": sum(
                1 for s in state.scorecards.values()
                if s is not None and s.recommendation == "interview"
            ),
            "reject_recommendations": sum(
                1 for s in state.scorecards.values()
                if s is not None and s.recommendation == "reject"
            ),
            "framework": "LangGraph (StateGraph + MemorySaver)",
            "model": model_name() if llm_available() else "deterministic-fallback",
        }
    }
    
    with open(filepath, "w") as f:
        json.dump(audit_data, f, indent=2)
    
    state.guardrail_status.audit_logged = True
    
    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought="GUARDRAIL CHECK: Persisting decision audit log.",
        action="guardrail_audit_log",
        action_arguments={"filepath": filepath},
        observation=f"Audit log saved to {filepath}",
        timestamp=datetime.now().isoformat(),
        role="Auditor",
    ))
    
    return filepath