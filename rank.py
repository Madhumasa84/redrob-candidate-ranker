import argparse
import time
from jd_parser import parse_jd
from profile_extractor import load_candidates
from scorer import CandidateScorer
from ranker import rank_and_save
import yaml
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    
    start_time = time.time()
    
    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except:
        config = {}
        
    jd = parse_jd()
    
    print("Initializing semantic scoring model...")
    scorer = CandidateScorer(jd, config)
    
    print("Stage 1: Fast filtering 100K candidates...")
    # We load candidates and keep only the top N via heuristic scoring to save time
    # This ensures we don't compute expensive sentence embeddings for 100K candidates
    fast_scored = []
    count = 0
    
    for cand in load_candidates(args.candidates):
        count += 1
        fast_score = scorer.score_fast_heuristic(cand)
        if fast_score > 0.4:  # Threshold to keep
            fast_scored.append((fast_score, cand))
            
        if count % 10000 == 0:
            print(f"Processed {count} candidates... (Kept {len(fast_scored)})")
            
    # Sort and take top 2000 for semantic scoring
    fast_scored.sort(key=lambda x: x[0], reverse=True)
    top_candidates = [c[1] for c in fast_scored[:2000]]
    
    print(f"\nStage 1 complete in {time.time() - start_time:.2f} seconds.")
    print(f"Total processed: {count}, selected top {len(top_candidates)} for semantic scoring.")
    
    print("\nStage 2: Semantic scoring...")
    scored = []
    for i, cand in enumerate(top_candidates):
        sc = scorer.score_full(cand)
        scored.append(sc)
        if (i + 1) % 500 == 0:
            print(f"Semantically scored {i + 1} candidates...")
            
    print("\nRanking and saving...")
    rank_and_save(scored, args.out, jd)
    
    print(f"Done in {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    main()
