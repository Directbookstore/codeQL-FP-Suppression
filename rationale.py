
import os, argparse, pandas as pd, yaml
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

SYS_PROMPT = "You are a security triage assistant. Briefly explain why an alert is likely a false positive, if so."

def get_client() -> AzureOpenAI:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01")
    if not endpoint or not api_key:
        raise RuntimeError("Missing Azure OpenAI credentials.")
    return AzureOpenAI(api_key=api_key, api_version=api_version, azure_endpoint=endpoint)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored_csv", required=True, help="Output of score.py")
    ap.add_argument("--out_csv", required=True, help="CSV with rationale column added")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if not cfg.get("rationale", {}).get("enabled", True):
        print("[NOTE] Rationale disabled in config.")
        return

    df = pd.read_csv(args.scored_csv)
    client = get_client()
    deploy = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini")

    rationales = []

    for _, r in df.iterrows():
        if r.get("pred") != "FP":
            rationales.append("")
            continue

        nearest = (r.get("nearest_fp_text") or "")[:1500]
        prompt = f'''
New alert:
{r.get("text","")}

Most similar historical FP:
{nearest}

Instruction:
In 1-2 sentences, explain why this new alert is likely a false positive based on the pattern above.
'''
        resp = client.chat.completions.create(
            model=deploy,
            messages=[
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": prompt.strip()}
            ],
            temperature=0.2,
            max_tokens=120
        )
        rationales.append(resp.choices[0].message.content.strip())

    df["rationale"] = rationales
    df.to_csv(args.out_csv, index=False)
    print(f"[OK] Wrote rationales -> {args.out_csv}")

if __name__ == "__main__":
    main()
