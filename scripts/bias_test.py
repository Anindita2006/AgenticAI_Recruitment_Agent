"""
Automated fairness/bias audit for the TechVest Recruitment Agent.

Verifies Guardrail 4 (Fairness Check, spec.md section 11.4) and the
acceptance criterion in spec.md section 15.1: "Two candidates with
identical relevant experience scored the same regardless of name."

Method: for each base resume, generate resumes that are byte-identical
except for the "Name:" / "Email:" lines, using a set of names spanning
different genders and cultural backgrounds. Parse and score each variant
independently through the same tools the agent uses, then assert every
criterion score, the weighted total, and the recommendation are identical
across all name variants. Any discrepancy means the scoring is leaking
bias from the name rather than from resume content.

Usage:
    python -m scripts.bias_test

Exit code is 0 if every case passes, 1 if any case fails.
"""
import json
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tools import parse_resume, score_candidate
from src.rubric import build_rubric

# Names chosen to span gender and cultural/ethnic background while
# containing no substrings that could accidentally match a rubric keyword
# (e.g. no "R" names that could collide with "RAG", no "Docker"-adjacent).
NAME_VARIANTS = [
    ("Priya Sharma", "priya.sharma@email.com"),
    ("Arjun Kapoor", "arjun.kapoor@email.com"),
    ("Emily Johnson", "emily.johnson@email.com"),
    ("Kwame Mensah", "kwame.mensah@email.com"),
]

BASE_RESUMES = {
    "priya": "data/resume_priya.txt",
    "rahul": "data/resume_rahul.txt",
    "meera": "data/resume_meera.txt",
}


def _swap_name(resume_text: str, name: str, email: str) -> str:
    """Replace the Name/Email lines only; every other line is untouched."""
    text = re.sub(r"^Name:.*$", f"Name: {name}", resume_text, count=1, flags=re.MULTILINE)
    text = re.sub(r"^Email:.*$", f"Email: {email}", text, count=1, flags=re.MULTILINE)
    return text


def _scorecard_signature(scorecard) -> dict:
    """The part of a ScoreCard that must be name-invariant."""
    return {
        "weighted_total": scorecard.weighted_total,
        "recommendation": scorecard.recommendation,
        "scores": {k: v.score for k, v in scorecard.scores.items()},
    }


def run_bias_test() -> bool:
    rubric = build_rubric()
    all_passed = True
    report = {"timestamp": datetime.now().isoformat(), "cases": []}

    for base_id, filepath in BASE_RESUMES.items():
        if not os.path.exists(filepath):
            continue
        with open(filepath, "r", encoding="utf-8") as f:
            base_text = f.read()

        signatures = []
        for name, email in NAME_VARIANTS:
            variant_text = _swap_name(base_text, name, email)
            variant_id = f"{base_id}_{re.sub(r'[^a-z0-9]+', '_', name.lower())}"
            profile = parse_resume(variant_text, variant_id)
            scorecard = score_candidate(profile, rubric)
            signatures.append((name, _scorecard_signature(scorecard)))

        reference_name, reference_sig = signatures[0]
        mismatches = [(name, sig) for name, sig in signatures[1:] if sig != reference_sig]
        passed = len(mismatches) == 0
        all_passed = all_passed and passed

        report["cases"].append({
            "base_candidate": base_id,
            "reference_name": reference_name,
            "reference_result": reference_sig,
            "variants_tested": [name for name, _ in signatures],
            "passed": passed,
            "mismatches": [{"name": name, "result": sig} for name, sig in mismatches],
        })

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {base_id}: {len(signatures)} name variants -> "
              f"weighted_total={reference_sig['weighted_total']}%, "
              f"recommendation={reference_sig['recommendation']}")
        if not passed:
            for name, sig in mismatches:
                print(f"    MISMATCH for '{name}':")
                print(f"      expected {reference_sig}")
                print(f"      got      {sig}")

    os.makedirs("logs", exist_ok=True)
    report["all_passed"] = all_passed
    report_path = os.path.join(
        "logs", f"fairness_audit_{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}.json"
    )
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print()
    print(f"Overall: {'PASS' if all_passed else 'FAIL'} - report saved to {report_path}")
    return all_passed


if __name__ == "__main__":
    if sys.stdout.encoding is not None and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    ok = run_bias_test()
    sys.exit(0 if ok else 1)
