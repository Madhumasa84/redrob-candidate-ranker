import math
import numpy as np
from typing import List, Dict, Any
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from profile_extractor import CandidateProfile
from jd_parser import JDProfile, CRITICAL_KEYWORDS, NICE_TO_HAVE_KEYWORDS, DISQUALIFIER_SIGNALS

NON_ML_TITLES = [
    # Explicit JD disqualifiers
    "mechanical engineer", "civil engineer", "operations manager",
    "project manager", "business analyst", "hr manager", "human resource",
    "accountant", "finance manager", "sales", "marketing", "content writer",
    "customer support", "customer success", "qa engineer", "quality assurance",
    # Adjacent tech but wrong domain
    "frontend engineer", "frontend developer", "mobile developer",
    "android developer", "ios developer", ".net developer", "java developer",
    # Infra roles with no ML signal
    "devops engineer", "cloud engineer", "site reliability", "network engineer",
    "database administrator", "dba",
    # Non-technical entirely
    "data analyst",  # not data scientist / ML engineer
]

# Titles that are adjacent but need NLP/IR skill confirmation to pass
NEEDS_NLP_CONFIRMATION = [
    "computer vision", "cv engineer", "robotics", "speech",
    "hardware engineer", "embedded",
]

def apply_disqualifier_penalty(comp, disqualifiers, config):
    if not disqualifiers:
        return comp
    
    # Hard elimination for title disqualifiers — these should never appear in top 100
    if any("Hard title disqualifier" in d or "CV/Robotics" in d or "research/academic" in d 
           for d in disqualifiers):
        return 0.02  # near-zero, not quite zero so sorting still works
    
    # Soft penalty for consulting-only (still possible if other signals are exceptional)
    penalty = config.get('disqualifiers', {}).get('penalty_per_signal', 0.30)
    return comp * (penalty ** len(disqualifiers))

@dataclass
class ScoredCandidate:
    candidate_id: str
    composite_score: float
    semantic_score: float
    skills_score: float
    career_score: float
    domain_score: float
    behavioral_score: float
    platform_score: float
    is_disqualified: bool
    disqualifier_reasons: List[str]
    is_honeypot: bool
    honeypot_reasons: List[str]
    candidate: CandidateProfile

class CandidateScorer:
    def __init__(self, jd: JDProfile, config: dict):
        self.jd = jd
        self.config = config
        
        # Initialize semantic layer
        model_name = self.config.get("embedding", {}).get("model_name", "all-MiniLM-L6-v2")
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.jd_embedding = self.model.encode([jd.full_text])[0]
        
    def score_fast_heuristic(self, candidate: CandidateProfile) -> float:
        """Fast pre-scoring to filter down the 100K pool before expensive embedding."""
        if candidate.is_honeypot:
            return 0.0
        skills = self._score_skills(candidate)
        career = self._score_career(candidate)
        domain = self._score_domain(candidate)
        return (skills * 0.5) + (career * 0.3) + (domain * 0.2)
        
    def score_full(self, candidate: CandidateProfile) -> ScoredCandidate:
        if candidate.is_honeypot:
            return ScoredCandidate(candidate.candidate_id, 0.0, 0, 0, 0, 0, 0, 0, False, [], True, candidate.honeypot_reasons, candidate)
            
        # 1. Semantic Score (Cosine similarity of profile text vs JD)
        cand_embedding = self.model.encode([candidate.profile_text])[0]
        semantic_score = cosine_similarity([self.jd_embedding], [cand_embedding])[0][0]
        # Normalize semantic score roughly to 0-1
        semantic_score = max(0.0, min(1.0, (semantic_score + 1) / 2))
        
        # 2. Heuristic Dimension Scores
        skills_score = self._score_skills(candidate)
        career_score = self._score_career(candidate)
        domain_score = self._score_domain(candidate)
        behavioral_score = self._score_behavioral(candidate)
        platform_score = self._score_platform(candidate)
        
        disqualifiers = self._check_disqualifiers(candidate)
        is_disq = len(disqualifiers) > 0
        
        # Weighted composite from config
        w = self.config.get('scoring_weights', {
            'skills': 0.30, 'career': 0.25, 'domain': 0.20, 'behavioral': 0.15, 'platform': 0.10
        })
        
        # Blend semantic score into skills/career fit
        base_score = (
            semantic_score * 0.4 +
            skills_score * w.get('skills', 0.30) +
            career_score * w.get('career', 0.25) +
            domain_score * w.get('domain', 0.20) +
            behavioral_score * w.get('behavioral', 0.15) +
            platform_score * w.get('platform', 0.10)
        )
        
        # Normalize out of max possible to 0-1 range
        comp = min(1.0, base_score / 1.4)
        
        comp = apply_disqualifier_penalty(comp, disqualifiers, self.config)
            
        return ScoredCandidate(
            candidate.candidate_id, comp, semantic_score, skills_score, career_score, domain_score, 
            behavioral_score, platform_score, is_disq, disqualifiers, False, [], candidate
        )
        
    def _score_skills(self, cand: CandidateProfile) -> float:
        score = 0.0
        sn = " ".join(cand.skill_names).lower()
        crit_match = sum(1 for k in CRITICAL_KEYWORDS if k in sn)
        nice_match = sum(1 for k in NICE_TO_HAVE_KEYWORDS if k in sn)
        
        c_score = crit_match / max(1, len(CRITICAL_KEYWORDS))
        n_score = nice_match / max(1, len(NICE_TO_HAVE_KEYWORDS))
        
        if crit_match < 2:
            return 0.1
        return min(1.0, (c_score * 0.7) + (n_score * 0.3))

    def _score_career(self, cand: CandidateProfile) -> float:
        score = 0.5
        
        # --- NEW: title-role alignment ---
        ct = cand.current_title.lower()
        ml_native_titles = [
            "ml engineer", "machine learning engineer", "ai engineer", "nlp engineer",
            "senior ai", "staff ml", "lead ml", "recommendation systems",
            "ai research engineer", "data scientist",  # data scientist borderline but acceptable
            "senior software engineer (ml)", "software engineer (ml)",
        ]
        adjacent_titles = [
            "backend engineer", "software engineer", "full stack", "data engineer",
            "senior software engineer",
        ]
        
        if any(t in ct for t in ml_native_titles):
            score += 0.25  # strong positive signal
        elif any(t in ct for t in adjacent_titles):
            score += 0.05  # weak positive — can still make top 100 if skills are strong
        else:
            score -= 0.20  # non-ML title is a significant negative even without hard disqualification
        # --- END NEW ---
        
        if cand.has_only_consulting_experience:
            score -= 0.3
        if cand.has_product_company_experience:
            score += 0.2
            
        if cand.avg_tenure_months < 18:
            score -= 0.2
        elif cand.avg_tenure_months > 30:
            score += 0.1  # reduced from 0.2 — long tenure alone isn't decisive
            
        return max(0.0, min(1.0, score))
        
    def _score_domain(self, cand: CandidateProfile) -> float:
        score = 0.5
        loc = cand.location.lower()
        loc_score = 0.3
        if "pune" in loc or "noida" in loc:
            loc_score = 1.0
        elif any(c in loc for c in ["hyderabad", "mumbai", "delhi", "bangalore"]):
            loc_score = 0.8
        elif "india" in cand.country.lower():
            loc_score = 0.6
            
        yoe = cand.years_of_experience
        exp_score = 1.0
        if yoe < 4:
            exp_score = 0.4
        elif yoe > 11:
            exp_score = 0.6
            
        return (loc_score * 0.5) + (exp_score * 0.5)
        
    def _score_behavioral(self, cand: CandidateProfile) -> float:
        sig = cand.redrob_signals
        score = 0.5
        resp_rate = sig.get("recruiter_response_rate", 0.5)
        score += (resp_rate - 0.5) * 0.4
        if sig.get("open_to_work_flag"):
            score += 0.1
        return max(0.0, min(1.0, score))
        
    def _score_platform(self, cand: CandidateProfile) -> float:
        sig = cand.redrob_signals
        gh = sig.get("github_activity_score", -1)
        if gh == -1:
            return 0.3
        return max(0.0, min(1.0, gh / 100.0))
        
    def _check_disqualifiers(self, cand) -> list:
        disq = []
        
        # Check consulting-only background
        if cand.has_only_consulting_experience:
            disq.append("Only consulting firm experience (TCS/Infosys/Wipro etc.)")
        
        ct = cand.current_title.lower()
        sn = " ".join(cand.skill_names).lower()
        
        # Hard title disqualifiers — these candidates cannot be relevant regardless of skills
        for bad_title in NON_ML_TITLES:
            if bad_title in ct:
                disq.append(f"Hard title disqualifier: '{cand.current_title}'")
                break  # one is enough
        
        # Adjacent titles that need NLP/IR confirmation
        for adj_title in NEEDS_NLP_CONFIRMATION:
            if adj_title in ct:
                has_nlp = any(k in sn for k in [
                    "nlp", "natural language", "text", "llm", "retrieval",
                    "search", "embeddings", "information retrieval", "rag"
                ])
                if not has_nlp:
                    disq.append(f"CV/Robotics/Speech focused without NLP/IR exposure: '{cand.current_title}'")
                break
        
        # Pure research background (no production deployment signal)
        # Heuristic: if ALL companies in career history are universities/research labs
        if cand.has_only_research_background:  # add this flag to profile_extractor (see Patch 2)
            disq.append("Career entirely in research/academic environments — no production deployment signal")
        
        return disq
