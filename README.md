
# CodeQL False-Positive Suppression — Azure OpenAI PoC

Fast-turnaround PoC that uses **Azure OpenAI embeddings + LLM** to identify likely **false positives (FPs)** in CodeQL alerts and provide brief rationales. Includes:
- Data ingestion & cleaning
- Embedding index build (FP & optional TP sets)
- Scoring pipeline with calibrated thresholds
- Optional rationale generation (few-shot)
- Streamlit dashboard with suppression toggle

## 1) Prereqs
- Python 3.10+
- `pip install -r requirements.txt`
- Azure OpenAI resource with **Embeddings** and **Chat** deployments

## 2) Configure
Copy `.env.example` to `.env` and fill values:
```
cp .env.example .env
```

## 3) Data
Provide a CSV with the agreed schema (e.g., `clean_codeql_min.csv` from earlier step). Place it in `data/`.
- You can mix FPs and TPs using `label` column (FP/TP).

## 4) Build Index
```
python ingest.py --csv data/clean_codeql_min.csv --out_dir artifacts
```

## 5) Score New Alerts
```
python score.py --csv data/new_alerts.csv --artifacts_dir artifacts --out scored/scored_alerts.csv
```

## 6) Run Dashboard
```
streamlit run streamlit_app.py
```

## Notes
- If you don't have TPs yet, the pipeline works with **FP library only** (one-class). 
- Adjust thresholds in `config.yaml`.
