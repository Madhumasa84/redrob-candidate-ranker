import yaml
from dataclasses import dataclass
from typing import List, Dict, Any

CRITICAL_KEYWORDS = [
    "sentence-transformers", "openai embeddings", "bge", "e5", "retrieval", "embeddings",
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss", "vector database",
    "python",
    "ndcg", "mrr", "map", "a/b testing", "ranking evaluation"
]

NICE_TO_HAVE_KEYWORDS = [
    "llm fine-tuning", "lora", "qlora", "peft",
    "learning-to-rank", "xgboost", "lambdamart",
    "hr-tech", "recruiting tech", "marketplace",
    "distributed systems", "inference optimization",
    "open-source",
    "nlp", "pytorch", "tensorflow", "mlops", "docker", "kubernetes"
]

DISQUALIFIER_SIGNALS = [
    "pure research without production deployment",
    "ai experience only from recent langchain/openai projects",
    "senior engineer not writing code",
    "title-chasers",
    "only consulting firms career",
    "primary expertise in cv/speech/robotics without nlp/ir",
    "5+ years proprietary systems without external validation"
]

@dataclass
class JDProfile:
    title: str
    company: str
    location_preferences: List[str]
    experience_range: tuple
    critical_skills: List[str]
    nice_to_have_skills: List[str]
    disqualifiers: List[str]
    implicit_requirements: List[str]
    full_text: str

    @property
    def critical_keywords(self) -> List[str]:
        return self.critical_skills

def parse_jd() -> JDProfile:
    full_text = """Job Description: Senior AI Engineer — Founding Team
Company: Redrob AI (Series A AI-native talent intelligence platform)
Location: Pune/Noida, India (Hybrid)
Experience: 5-9 years

EXPLICIT REQUIREMENTS (must-have skills):
- Production experience with embeddings-based retrieval systems (sentence-transformers, OpenAI embeddings, BGE, E5)
- Production experience with vector databases or hybrid search (Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS)
- Strong Python
- Evaluation frameworks for ranking systems (NDCG, MRR, MAP, A/B testing)

NICE-TO-HAVE:
- LLM fine-tuning (LoRA, QLoRA, PEFT)
- Learning-to-rank models (XGBoost-based or neural)
- HR-tech / recruiting tech / marketplace products
- Distributed systems / large-scale inference
- Open-source contributions in AI/ML

DISQUALIFIERS:
- Pure research without production deployment
- AI experience only from recent LangChain/OpenAI projects (<12 months)
- Senior engineer not writing code (moved to pure architecture/tech-lead)
- Title-chasers switching every 1.5 years for title upgrades
- Only consulting firms career (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini)
- Primary expertise in CV/speech/robotics without NLP/IR exposure
- 5+ years proprietary systems without external validation

IMPLICIT REQUIREMENTS (culture/behavioral):
- Growth mindset, startup mentality
- Product-engineering attitude ('shipper' not just 'researcher')
- Willingness to work async-first
- Strong written communication
- Can mentor junior engineers
- 3+ year tenure mindset
"""
    return JDProfile(
        title="Senior AI Engineer — Founding Team",
        company="Redrob AI",
        location_preferences=["Pune", "Noida", "Hyderabad", "Mumbai", "Delhi NCR", "Bangalore"],
        experience_range=(5, 9),
        critical_skills=CRITICAL_KEYWORDS,
        nice_to_have_skills=NICE_TO_HAVE_KEYWORDS,
        disqualifiers=DISQUALIFIER_SIGNALS,
        implicit_requirements=[
            "Growth mindset", "Product-engineering attitude", "Async-first",
            "Strong written communication", "Mentor junior engineers", "Long tenure mindset"
        ],
        full_text=full_text
    )

def generate_jd_embedding_text(jd: JDProfile) -> str:
    return jd.full_text
