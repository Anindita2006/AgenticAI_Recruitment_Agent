"""
Second-opinion re-ranking (spec.md stretch goal 14.4).

After the primary shortlist is built (GPT-4o Mini by default, see src/llm.py),
a different model family - Claude, via ANTHROPIC_API_KEY - independently
re-scores the same candidate profiles against the same rubric. Disagreements
(a different recommendation bucket, or a large swing in weighted score) are
flagged for the human reviewer rather than silently resolved.

Entirely optional: if ANTHROPIC_API_KEY is not set, this module is a no-op
and the primary shortlist is unaffected - mirrors how src/llm.py degrades
without OPENAI_API_KEY.
"""
import os
from datetime import datetime
from functools import lru_cache

from src.models import AgentState, ScoreCard, CriterionScore, TrajectoryStep
from src.tools import SCORE_SYSTEM_PROMPT, _profile_to_text, _build_scorecard
from src.llm import LLMScoreOutput

DEFAULT_SECOND_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")

# A recommendation flip, or a swing this large in weighted score, gets flagged
# for the human reviewer even when the recommendation bucket didn't change.
DISAGREEMENT_SCORE_DELTA = 15.0


def second_opinion_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


@lru_cache(maxsize=1)
def _get_second_llm():
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=DEFAULT_SECOND_MODEL, temperature=0)


def _rescore_with_second_llm(profile, rubric) -> ScoreCard:
    llm = _get_second_llm().with_structured_output(LLMScoreOutput, method="function_calling")
    criteria_desc = "\n".join(f"- {c.name}: {c.description}" for c in rubric.criteria)
    result = llm.invoke([
        {"role": "system", "content": SCORE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Rubric criteria (use these exact names):\n{criteria_desc}\n\n"
                                     f"Candidate profile:\n{_profile_to_text(profile)}"},
    ])

    weight_map = {c.name: c.weight for c in rubric.criteria}
    scores = {}
    for item in result.criterion_scores:
        if item.criterion_name in weight_map:
            scores[item.criterion_name] = CriterionScore(
                score=item.score, weight=weight_map[item.criterion_name], evidence=item.evidence
            )
    # Any criterion the second model omitted keeps no score rather than being
    # silently backfilled - a second opinion should stand on its own.
    for c in rubric.criteria:
        if c.name not in scores:
            scores[c.name] = CriterionScore(score=0, weight=c.weight, evidence="Second opinion: no evidence found")

    return _build_scorecard(profile.candidate_id, scores)


def run_second_opinion(state: AgentState) -> dict:
    """
    Re-score every candidate that made it into the shortlist using the second
    model and compare against the primary recommendation. Stores the result
    on state.second_opinion and appends a trajectory step. Never raises - a
    failure here degrades to "second opinion unavailable" rather than
    breaking the primary run.
    """
    result = {
        "model": DEFAULT_SECOND_MODEL,
        "ran": False,
        "comparisons": [],
        "disagreements": [],
        "error": None,
    }

    try:
        for cid in state.candidates:
            profile = state.profiles.get(cid)
            primary = state.scorecards.get(cid)
            if profile is None or primary is None:
                continue

            second = _rescore_with_second_llm(profile, state.rubric)
            delta = round(abs(second.weighted_total - primary.weighted_total), 1)
            disagreement = (second.recommendation != primary.recommendation) or (delta >= DISAGREEMENT_SCORE_DELTA)

            comparison = {
                "candidate_id": cid,
                "primary_model": "gpt-4o-mini (or deterministic fallback)",
                "primary_score": primary.weighted_total,
                "primary_recommendation": primary.recommendation,
                "second_model": DEFAULT_SECOND_MODEL,
                "second_score": second.weighted_total,
                "second_recommendation": second.recommendation,
                "score_delta": delta,
                "disagreement": disagreement,
            }
            result["comparisons"].append(comparison)
            if disagreement:
                result["disagreements"].append(comparison)

        result["ran"] = True

    except Exception as e:
        result["error"] = str(e)

    state.second_opinion = result

    if result["ran"]:
        if result["disagreements"]:
            flagged = ", ".join(d["candidate_id"] for d in result["disagreements"])
            thought = (f"Second opinion ({DEFAULT_SECOND_MODEL}) re-scored all candidates. "
                       f"Disagreement flagged for human review: {flagged}.")
            observation = f"{len(result['disagreements'])} disagreement(s) out of {len(result['comparisons'])} candidates."
        else:
            thought = f"Second opinion ({DEFAULT_SECOND_MODEL}) re-scored all candidates. No disagreements with the primary model."
            observation = f"{len(result['comparisons'])} candidates confirmed by second opinion."
    else:
        thought = f"Second opinion pass attempted but failed: {result['error']}"
        observation = "Second opinion unavailable for this run."

    state.trajectory.append(TrajectoryStep(
        step_number=len(state.trajectory) + 1,
        thought=thought,
        action="second_opinion",
        action_arguments={"model": DEFAULT_SECOND_MODEL},
        observation=observation,
        timestamp=datetime.now().isoformat(),
        role="Auditor",
    ))

    return result
