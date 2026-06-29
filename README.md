# Redrob Challenge: Intelligent Candidate Discovery & Ranking 

This repository contains our team's submission for the Redrob AI Hackathon. It is a highly optimized, two-stage candidate ranking system built to discover the top 100 AI engineering candidates from a pool of 100,000, all within a strict 5-minute CPU-only compute budget.

##  Methodology & Architecture

Our approach recognizes that calling large language models (LLMs) on 100K profiles isn't feasible within the 5-minute CPU constraint. Therefore, we architected a pipeline that balances speed with semantic depth:

```mermaid
graph TD
    A[candidates.jsonl<br>100,000 Profiles] --> B(Profile Extractor)
    JD[Job Description] --> C(JD Parser)
    
    B --> D{Stage 1: Fast Filter<br>Heuristic Scoring}
    C --> D
    
    D -- Top 2,000 Candidates --> E{Stage 2: Semantic Layer<br>all-MiniLM-L6-v2}
    C --> E
    
    E -- Cosine Similarity --> F(Composite Scorer)
    D -- Heuristic Scores --> F
    
    config[config.yaml<br>Weights & Penalties] -.-> F
    
    F --> G(Ranker & Reasoning Engine)
    G --> H[submission.csv<br>Top 100 Ranked Candidates]
    
    classDef default fill:#2D3748,color:#fff,stroke:#4A5568,stroke-width:2px;
    classDef data fill:#2A4365,color:#fff,stroke:#63B3ED,stroke-width:2px;
    classDef config fill:#7B341E,color:#fff,stroke:#F6AD55,stroke-width:2px;
    
    class A,JD,H data;
    class config config;
```

1. **Stage 1 (Heuristic Fast-Filtering):** 
   - A rapid scanner evaluates raw JSON features (skills matching, years of experience, current titles, location, and behavioral metrics like GitHub activity and recruiter response rates).
   - This phase intentionally disqualifies specific profiles (e.g., non-ML roles, purely academic backgrounds lacking production signals) and drops known "honeypots."
   - The top 2,000 candidates are passed to the next stage, saving massive compute overhead.

2. **Stage 2 (Semantic Layer):**
   - We utilize `sentence-transformers` (`all-MiniLM-L6-v2`) to generate local embeddings for the job description and candidate profiles.
   - We calculate cosine similarity to measure deep, contextual alignment between the JD's requirements and the candidate's actual work history.

3. **Composite Scoring & Reasoning Engine:**
   - The semantic score is blended with dimensional heuristics (configured in `config.yaml`) to output a final 0-1 rank.
   - An intelligent reasoning generator dynamically constructs 1-2 sentence justifications based entirely on the candidate's factual data (zero hallucination risk), ensuring all concerns (e.g., long notice periods) are accurately flagged.

##  Setup and Installation

**Prerequisites:** 
- Python 3.9+ 
- 16GB RAM (as per hackathon constraints)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Madhumasa84/redrob-candidate-ranker.git
   cd redrob-candidate-ranker
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Unix/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *Note: On the first run, the `sentence-transformers` model weights (~80MB) will be downloaded automatically.*

##  Reproduction Command

To run the pipeline and generate the top 100 candidate rankings, run the following exact command from the root of this repository:

```bash
python rank.py --candidates /path/to/candidates.jsonl --out submission.csv
```
*(Replace `/path/to/candidates.jsonl` with the absolute or relative path to the dataset).*

**Performance Expectation:** On a standard CPU, this script successfully ranks 100,000 candidates and saves the output to `submission.csv` in under 2-3 minutes.

##  Configuration

We’ve fully decoupled the scoring logic from the code. All weights, penalties, and embedding models are defined in `config.yaml`. To tweak how much weight is given to `github_activity_score` versus `semantic_similarity`, simply edit this YAML file. No code changes are required.

