
import argparse, os, json, yaml, pandas as pd, numpy as np
from utils import embed_texts
from dotenv import load_dotenv

load_dotenv()

def build_text(row, fields):
    parts = []
    for f in fields:
        val = row.get(f, "")
        if pd.isna(val): continue
        s = str(val).strip()
        if s:
            parts.append(s)
    return " | ".join(parts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Clean CSV with 'label' and 'text' or fields for text build")
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cfg = yaml.safe_load(open(args.config))
    text_fields = cfg.get("text_fields", ["rule_id","severity","file_path","function_name","message","code_snippet"])

    df = pd.read_csv(args.csv)
    if "text" not in df.columns:
        df["text"] = df.apply(lambda r: build_text(r, text_fields), axis=1)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column with FP/TP")

    # Split libraries
    df_fp = df[df["label"] == "FP"].copy()
    df_tp = df[df["label"] == "TP"].copy()

    emb_deploy = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")

    if len(df_fp) == 0:
        raise ValueError("No FP rows found. Provide at least some FP examples.")

    fp_emb = embed_texts(df_fp["text"].tolist(), emb_deploy)
    np.save(os.path.join(args.out_dir, "fp_emb.npy"), fp_emb)
    df_fp[["alert_id","text"]].to_csv(os.path.join(args.out_dir, "fp_meta.csv"), index=False)

    if len(df_tp) > 0:
        tp_emb = embed_texts(df_tp["text"].tolist(), emb_deploy)
        np.save(os.path.join(args.out_dir, "tp_emb.npy"), tp_emb)
        df_tp[["alert_id","text"]].to_csv(os.path.join(args.out_dir, "tp_meta.csv"), index=False)

    with open(os.path.join(args.out_dir, "config_snapshot.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"[OK] Built embeddings. FP: {len(df_fp)}  TP: {len(df_tp)}  -> {args.out_dir}/")

if __name__ == "__main__":
    main()
