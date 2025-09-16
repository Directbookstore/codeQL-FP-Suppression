
import argparse, os, json, yaml, pandas as pd, numpy as np
from utils import embed_texts, cosine_sim_matrix
from dotenv import load_dotenv

load_dotenv()

def load_artifacts(d):
    fp = np.load(os.path.join(d, "fp_emb.npy"))
    fp_meta = pd.read_csv(os.path.join(d, "fp_meta.csv"))
    tp = None
    tp_meta = None
    tp_path = os.path.join(d, "tp_emb.npy")
    tp_meta_path = os.path.join(d, "tp_meta.csv")
    if os.path.exists(tp_path):
        tp = np.load(tp_path)
        tp_meta = pd.read_csv(tp_meta_path)
    cfg = json.load(open(os.path.join(d, "config_snapshot.json")))
    return fp, fp_meta, tp, tp_meta, cfg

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
    ap.add_argument("--csv", required=True, help="New alerts CSV (no label required)")
    ap.add_argument("--artifacts_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    fp, fp_meta, tp, tp_meta, cfg_snap = load_artifacts(args.artifacts_dir)
    cfg = yaml.safe_load(open(args.config))

    text_fields = cfg.get("text_fields", ["rule_id","severity","file_path","function_name","message","code_snippet"])
    df = pd.read_csv(args.csv)
    if "text" not in df.columns:
        df["text"] = df.apply(lambda r: build_text(r, text_fields), axis=1)

    emb_deploy = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
    X = embed_texts(df["text"].tolist(), emb_deploy)

    # Similarities
    S_fp = cosine_sim_matrix(X, fp)  # n x n_fp
    max_fp = S_fp.max(axis=1)
    argmax_fp = S_fp.argmax(axis=1)

    if tp is not None:
        S_tp = cosine_sim_matrix(X, tp)
        max_tp = S_tp.max(axis=1)
    else:
        S_tp = None
        max_tp = np.zeros(len(df))

    thr = cfg["similarity"]["fp_threshold"]
    margin = cfg["similarity"]["tp_margin"]

    preds = []
    for i in range(len(df)):
        label = "FP" if (max_fp[i] >= thr and (max_fp[i] > (max_tp[i] + margin))) else "REVIEW"
        preds.append(label)

    out = df.copy()
    out["pred"] = preds
    out["fp_sim"] = max_fp
    out["tp_sim"] = max_tp

    nn_idx = argmax_fp
    out["nearest_fp_alert_id"] = fp_meta.loc[nn_idx, "alert_id"].values
    out["nearest_fp_text"] = fp_meta.loc[nn_idx, "text"].values

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[OK] Scored {len(out)} alerts -> {args.out}")

if __name__ == "__main__":
    main()
