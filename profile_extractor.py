import json
import gzip
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class CandidateProfile:
    candidate_id: str
    name: str
    headline: str
    summary: str
    years_of_experience: float
    current_title: str
    current_company: str
    current_industry: str
    location: str
    country: str
    
    career_trajectory: str
    avg_tenure_months: float
    has_product_company_experience: bool
    has_only_consulting_experience: bool
    has_only_research_background: bool
    
    skill_names: List[str]
    skill_details: List[Dict[str, Any]]
    
    education_tier: str
    education_text: str
    certifications_text: str
    
    profile_text: str
    
    behavioral_score: float
    is_active: bool
    is_honeypot: bool
    honeypot_reasons: List[str]
    
    redrob_signals: Dict[str, Any]
    career_history: List[Dict[str, Any]]


RESEARCH_INSTITUTION_SIGNALS = [
    "university", "institute of technology", "iit", "iisc", "research lab",
    "research centre", "research center", "academia", "mit ", "stanford",
    "carnegie mellon", "phd student", "postdoc", "research intern"
]

def detect_research_background(career_history):
    if not career_history:
        return False
    research_jobs = 0
    for job in career_history:
        cname = job.get("company", "").lower()
        title = job.get("title", "").lower()
        if any(sig in cname for sig in RESEARCH_INSTITUTION_SIGNALS):
            research_jobs += 1
        elif "research" in title and ("intern" in title or "student" in title):
            research_jobs += 1
    # Only flag if ALL or nearly all roles are research
    return research_jobs >= len(career_history) * 0.8 and len(career_history) > 0

def build_profile_text(headline, summary, career_history, skill_names):
    parts = []
    
    if headline:
        parts.append(f"Professional headline: {headline}")
    if summary:
        parts.append(f"Summary: {summary}")
    
    # Career section — titles repeated for embedding weight
    for job in career_history:
        title = job.get('title', '')
        company = job.get('company', '')
        desc = job.get('description', '')
        dur = job.get('duration_months', 0)
        # Repeat title to give it more embedding weight vs description keywords
        parts.append(
            f"Role: {title} at {company} ({dur} months). "
            f"Title: {title}. "  # intentional repetition
            f"Work: {desc}"
        )
    
    # Skills section — but explicitly labeled as self-reported
    parts.append(f"Self-reported skills: {', '.join(skill_names)}")
    
    return "\n".join(parts)

def extract_profile(raw_data: Dict[str, Any]) -> CandidateProfile:
    # 1. Basic info
    candidate_id = raw_data.get("candidate_id", "")
    prof = raw_data.get("profile", {})
    name = prof.get("anonymized_name", "")
    headline = prof.get("headline", "")
    summary = prof.get("summary", "")
    yoe = float(prof.get("years_of_experience", 0))
    curr_title = prof.get("current_title", "")
    curr_comp = prof.get("current_company", "")
    curr_ind = prof.get("current_industry", "")
    loc = prof.get("location", "")
    country = prof.get("country", "")
    
    # 2. Career
    career_history = raw_data.get("career_history", [])
    has_product = False
    has_only_consulting = True
    total_months = 0
    consulting_firms = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", "hcl", "tech mahindra", "mindtree", "mphasis", "lti", "hexaware", "zensar"}
    
    for job in career_history:
        cname = job.get("company", "").lower()
        if cname and not any(cf in cname for cf in consulting_firms):
            has_only_consulting = False
            # simplistic heuristic for product company
            if job.get("industry", "").lower() in ["software", "internet", "technology", "saas", "product", "e-commerce", "fintech"]:
                has_product = True
                
        duration = job.get("duration_months", 0)
        total_months += duration
        
    avg_tenure = total_months / max(1, len(career_history))
    if not career_history:
        has_only_consulting = False
        
    career_trajectory = "lateral" # simplified
    
    has_only_research = detect_research_background(career_history)
    
    # 3. Skills
    skills = raw_data.get("skills", [])
    skill_names = [s.get("name", "").lower() for s in skills]
    
    # 4. Education
    edu = raw_data.get("education", [])
    edu_texts = []
    best_tier = "tier_4"
    tier_rank = {"tier_1": 1, "tier_2": 2, "tier_3": 3, "tier_4": 4, "unknown": 5}
    for e in edu:
        tier = e.get("tier", "unknown")
        if tier_rank.get(tier, 5) < tier_rank.get(best_tier, 5):
            best_tier = tier
        edu_texts.append(f"{e.get('degree', '')} in {e.get('field_of_study', '')} from {e.get('institution', '')}")
    
    # 5. Certs
    certs = raw_data.get("certifications", [])
    cert_texts = [f"{c.get('name', '')} by {c.get('issuer', '')}" for c in certs]
    
    # 6. Signals & Behavioral
    signals = raw_data.get("redrob_signals", {})
    is_active = signals.get("last_active_date", "") > "2023-01-01" # simplified recency check
    
    # Honeypot detection
    is_honeypot = False
    honeypot_reasons = []
    
    expert_zero_months = 0
    total_skill_months = 0
    expert_skills = []
    for s in skills:
        dur = s.get("duration_months", 0)
        prof_lvl = s.get("proficiency", "")
        if prof_lvl == "expert":
            expert_skills.append(s.get("name", ""))
            if dur == 0:
                expert_zero_months += 1
        total_skill_months += dur
                
    if expert_zero_months >= 3:
        is_honeypot = True
        honeypot_reasons.append(f"{expert_zero_months} expert skills with 0 months duration")
        
    if total_months > 0 and (total_skill_months / max(1, len(skills))) > total_months * 3:
        # If average skill duration is crazy high compared to career
        is_honeypot = True
        honeypot_reasons.append("Claimed skill durations far exceed career length")
        
    career_years = total_months / 12
    if yoe > career_years + 3:
        is_honeypot = True
        honeypot_reasons.append(f"Years of experience ({yoe}) exceeds career history ({career_years:.1f})")

    if yoe < 3 and len(expert_skills) > 5:
        is_honeypot = True
        honeypot_reasons.append("Junior candidate with too many expert skills")
        
    # Build text
    profile_text = build_profile_text(headline, summary, career_history, skill_names)
        
    return CandidateProfile(
        candidate_id=candidate_id,
        name=name,
        headline=headline,
        summary=summary,
        years_of_experience=yoe,
        current_title=curr_title,
        current_company=curr_comp,
        current_industry=curr_ind,
        location=loc,
        country=country,
        career_trajectory=career_trajectory,
        avg_tenure_months=avg_tenure,
        has_product_company_experience=has_product,
        has_only_consulting_experience=has_only_consulting,
        has_only_research_background=has_only_research,
        skill_names=skill_names,
        skill_details=skills,
        education_tier=best_tier,
        education_text="; ".join(edu_texts),
        certifications_text="; ".join(cert_texts),
        profile_text=profile_text,
        behavioral_score=0.0,
        is_active=is_active,
        is_honeypot=is_honeypot,
        honeypot_reasons=honeypot_reasons,
        redrob_signals=signals,
        career_history=career_history
    )

def load_candidates(filepath: str):
    open_func = gzip.open if filepath.endswith('.gz') else open
    mode = 'rt' if filepath.endswith('.gz') else 'r'
    with open_func(filepath, mode, encoding='utf-8') as f:
        # could be json array or jsonl
        first_char = f.read(1)
        f.seek(0)
        if first_char == '[':
            data = json.load(f)
            for item in data:
                yield extract_profile(item)
        else:
            for line in f:
                if line.strip():
                    yield extract_profile(json.loads(line))
