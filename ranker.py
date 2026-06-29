import csv
from typing import List
from scorer import ScoredCandidate

def generate_reasoning(scored_cand, jd_profile) -> str:
    c = scored_cand.candidate
    sig = c.redrob_signals
    
    resp_rate = sig.get("recruiter_response_rate", 0)
    github = sig.get("github_activity_score", -1)
    notice = sig.get("notice_period_days", -1)
    last_active = sig.get("last_active_date", "")
    open_to_work = sig.get("open_to_work_flag", False)
    
    # Build fit statement
    core_skills = [s for s in c.skill_names if s in [k.lower() for k in jd_profile.critical_keywords]]
    skill_str = ", ".join(core_skills[:3]) if core_skills else "general ML background"
    
    # Determine fit tier language
    score = scored_cand.composite_score
    if score >= 0.90:
        fit = f"Strong fit: {c.years_of_experience:.1f} yrs as {c.current_title}"
    elif score >= 0.82:
        fit = f"Good candidate: {c.years_of_experience:.1f} yrs as {c.current_title}"
    else:
        fit = f"Borderline: {c.years_of_experience:.1f} yrs as {c.current_title}"
    
    # Core skills mention
    skills_line = f"Core skills match: {skill_str}."
    
    # Product company signal
    product_line = "Product company background." if c.has_product_company_experience else "No confirmed product company background — risk flag."
    
    # Behavioral signals — be specific
    behavioral_parts = []
    if resp_rate >= 0.7:
        behavioral_parts.append(f"responsive (rate {resp_rate:.2f})")
    elif resp_rate < 0.4:
        behavioral_parts.append(f"low recruiter response rate ({resp_rate:.2f}) — availability concern")
    
    if github >= 70:
        behavioral_parts.append(f"active GitHub ({github:.0f}/100)")
    elif github == -1:
        behavioral_parts.append("no GitHub linked")
    
    behavioral_line = "; ".join(behavioral_parts) if behavioral_parts else "behavioral signals neutral"
    
    # Concerns / gaps
    concerns = []
    if notice > 60:
        concerns.append(f"{notice}-day notice (JD prefers <30, buyout up to 30)")
    if not open_to_work:
        concerns.append("not marked open-to-work")
    if resp_rate < 0.35:
        concerns.append("very low response rate — may not be actively looking")
    if scored_cand.disqualifier_reasons:
        concerns.extend(scored_cand.disqualifier_reasons)
    
    concern_line = f" Concerns: {'; '.join(concerns)}." if concerns else ""
    
    return f"{fit}. {skills_line} {product_line} Engagement: {behavioral_line}.{concern_line}"

def rank_and_save(scored_candidates: List[ScoredCandidate], output_path: str, jd_profile):
    # Normalize scores to 0.40 - 0.95 range for better visual spread
    if scored_candidates:
        max_score = max(sc.composite_score for sc in scored_candidates)
        min_score = min(sc.composite_score for sc in scored_candidates)
        range_score = max_score - min_score if max_score > min_score else 1.0
        
        for sc in scored_candidates:
            # Min-max scaling
            normalized = (sc.composite_score - min_score) / range_score
            # Map to 0.40 - 0.95
            sc.composite_score = 0.40 + (normalized * 0.55)
            sc.composite_score = round(sc.composite_score, 4)
            
    scored_candidates.sort(key=lambda x: (-x.composite_score, x.candidate_id))
    
    top_100 = scored_candidates[:100]
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        
        for i, sc in enumerate(top_100):
            rank = i + 1
            reasoning = generate_reasoning(sc, jd_profile)
            writer.writerow([sc.candidate_id, rank, sc.composite_score, reasoning])
