"""
Scoring rubric for the TechVest Recruitment Agent.
Defines criteria derived from the JD with weights and scoring guidance.
"""
from src.models import Rubric, Criterion


def build_rubric() -> Rubric:
    """
    Build the scoring rubric from the JD requirements.
    
    Criteria are weighted by importance:
    - Core required skills get highest weights
    - Nice-to-have skills get lower weights
    """
    criteria = [
        Criterion(
            name="python_proficiency",
            weight=0.25,
            description="Python programming proficiency - core required skill",
            source_in_jd="Required"
        ),
        Criterion(
            name="langchain_experience",
            weight=0.20,
            description="LangChain framework experience - core required skill",
            source_in_jd="Required"
        ),
        Criterion(
            name="rag_knowledge",
            weight=0.20,
            description="RAG (Retrieval-Augmented Generation) knowledge - core required skill",
            source_in_jd="Required"
        ),
        Criterion(
            name="vector_database_familiarity",
            weight=0.10,
            description="Familiarity with vector databases (ChromaDB, FAISS) - required skill",
            source_in_jd="Required"
        ),
        Criterion(
            name="communication_skills",
            weight=0.10,
            description="Good communication skills - required soft skill",
            source_in_jd="Required"
        ),
        Criterion(
            name="langgraph_experience",
            weight=0.05,
            description="LangGraph experience - nice to have",
            source_in_jd="Nice-to-have"
        ),
        Criterion(
            name="docker_ci_cd",
            weight=0.05,
            description="Docker and CI/CD experience - nice to have",
            source_in_jd="Nice-to-have"
        ),
        Criterion(
            name="projects_education",
            weight=0.05,
            description="Relevant projects and education background",
            source_in_jd="Implicit"
        ),
    ]
    
    return Rubric(criteria=criteria)