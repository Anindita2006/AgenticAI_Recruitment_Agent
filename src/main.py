"""
CLI entry point for the TechVest Recruitment Agent.
Runs the agent and prints the results.
"""
import sys

if sys.stdout.encoding is not None and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.agent import run_agent
from src.models import AgentState
import json


def print_results(state: AgentState) -> None:
    """Print the agent results in a readable format."""
    
    print("\n" + "="*70)
    print("  TECHVEST RECRUITMENT AGENT - RESULTS")
    print("="*70 + "\n")
    
    print(f"Status: {state.status.upper()}")
    print(f"Iterations: {state.iteration_count}")
    
    if state.error_message:
        print(f"ERROR: {state.error_message}")
    
    print("\n" + "-"*70)
    print("  RANKED SHORTLIST")
    print("-"*70 + "\n")
    
    if not state.shortlist:
        print("  No candidates processed.")
        return
    
    for entry in state.shortlist:
        print(f"  #{entry['rank']} {entry['name']}")
        print(f"     Score: {entry['weighted_score']:.1f}%")
        print(f"     Recommendation: {entry['recommendation'].upper()}")
        print(f"     Justification: {entry['justification']}")
        
        if entry['proposed_action']:
            action = entry['proposed_action']
            print(f"     Interview: {action['slot']['date']} at {action['slot']['time']} "
                  f"({action['status']})")
        
        print()
    
    print("-"*70)
    print("  SCORECARD DETAILS")
    print("-"*70 + "\n")
    
    for entry in state.shortlist:
        print(f"  {entry['name']}:")
        for criterion_name, cs in entry['scorecard'].items():
            label = criterion_name.replace("_", " ").title()
            print(f"     {label:30s} {cs['score']}/5  (weight: {cs['weight']*100:.0f}%)  "
                  f"Evidence: {cs['evidence'][:60]}")
        print()
    
    print("-"*70)
    print("  GUARDRAIL STATUS")
    print("-"*70 + "\n")
    
    gs = state.guardrail_status
    print(f"  Human-in-the-loop gate:  {'✅ ACTIVE' if gs.human_in_loop_active else '❌ INACTIVE'}")
    print(f"  Step cap reached:        {'⚠️  YES' if gs.step_cap_reached else '✅ No'}")
    print(f"  Injection detected:      {'⚠️  YES' if gs.injection_detected else '✅ No'}")
    print(f"  Fairness verified:       {'✅ PASSED' if gs.fairness_verified else '❌ NOT RUN'}")
    print(f"  Audit log persisted:     {'✅ YES' if gs.audit_logged else '❌ NO'}")
    
    print("\n" + "-"*70)
    print("  TRAJECTORY SUMMARY")
    print("-"*70 + "\n")
    
    for step in state.trajectory:
        thought_short = step.thought[:80] + "..." if len(step.thought) > 80 else step.thought
        print(f"  [{step.step_number:2d}] {step.action:25s} | {thought_short}")
    
    print("\n" + "="*70)
    print("  END OF REPORT")
    print("="*70 + "\n")


def main() -> None:
    """Run the recruitment agent."""
    print("Running TechVest Recruitment Agent...")
    print("Framework: LangGraph (StateGraph + MemorySaver, Plan -> Act -> Observe -> Decide)")
    print()
    
    state = run_agent()
    print_results(state)


if __name__ == "__main__":
    main()