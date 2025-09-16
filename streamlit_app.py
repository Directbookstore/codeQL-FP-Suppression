'''
import streamlit as st
import pandas as pd

st.set_page_config(page_title="CodeQL FP Suppression PoC", layout="wide")

st.title("CodeQL False-Positive Suppression — PoC")

uploaded = st.file_uploader("Upload scored CSV (from score.py or rationale.py)", type=["csv"])

suppress = st.toggle("Suppress likely FPs (hide)", value=True)
conf_thr = st.slider("Confidence threshold (FP similarity)", 0.0, 1.0, 0.80, 0.01)

if uploaded:
    df = pd.read_csv(uploaded)
    if suppress:
        view = df[~((df["pred"]=="FP") & (df["fp_sim"]>=conf_thr))].copy()
    else:
        view = df.copy()

    st.caption(f"Showing {len(view)} of {len(df)} alerts")
    st.dataframe(view, use_container_width=True, height=600)

    st.download_button("Download filtered CSV", data=view.to_csv(index=False), file_name="filtered_alerts.csv")
else:
    st.info("Upload a scored CSV to view results.")
'''

import streamlit as st
import pandas as pd

st.set_page_config(page_title="CodeQL FP Suppression — PoC", layout="wide")
st.title("CodeQL False-Positive Suppression — PoC (Dynamic)")

uploaded = st.file_uploader("Upload scored CSV (from score.py or rationale.py)", type=["csv"])

with st.sidebar:
    st.header("Decision policy")
    # Slider focused near 1.0 because your FP sims cluster ~1.0
    conf_thr = st.slider("FP similarity threshold", 0.95, 1.00, 0.99, 0.0005)
    tp_margin = st.slider("FP must exceed TP by (margin)", 0.00, 0.20, 0.05, 0.005)
    never_suppress_critical = st.checkbox("Never suppress critical severity", value=True)
    suppress_toggle = st.toggle("Suppress likely FPs (hide)", value=True)

def decide(row, thr, margin, never_crit=True):
    sev = str(row.get("severity", "")).strip().lower()
    if never_crit and sev == "critical":
        return "REVIEW"
    fp_sim = float(row.get("fp_sim", 0.0) or 0.0)
    tp_sim = float(row.get("tp_sim", 0.0) or 0.0)
    return "FP" if (fp_sim >= thr and (fp_sim > tp_sim + margin)) else "REVIEW"

if uploaded:
    df = pd.read_csv(uploaded)

    # Compute dynamic prediction from sims (ignore precomputed 'pred')
    df["dyn_pred"] = df.apply(lambda r: decide(r, conf_thr, tp_margin, never_suppress_critical), axis=1)

    # Optional filters to explore
    cols = [c for c in ["rule_id", "severity"] if c in df.columns]
    if cols:
        with st.expander("Filters"):
            for c in cols:
                vals = sorted([v for v in df[c].dropna().unique()])
                pick = st.multiselect(f"Filter {c}", vals, default=vals)
                df = df[df[c].isin(pick)]

    # Before/after counts
    # Before/after counts (fixed)
    total = len(df)
    fp_cnt = int((df["dyn_pred"] == "FP").sum())
    rev_cnt = total - fp_cnt
    supp_rate = (fp_cnt / total * 100) if total else 0.0
    st.markdown(
        f"**Total alerts:** {total} &nbsp;&nbsp; | &nbsp;&nbsp; "
        f"**Suppressed (FP):** {fp_cnt} &nbsp;&nbsp; | &nbsp;&nbsp; "
        f"**Shown (REVIEW):** {rev_cnt} &nbsp;&nbsp; | &nbsp;&nbsp; "
        f"**Suppression rate:** {supp_rate:.1f}%"
    )


    # Optional quick summaries
    left, right = st.columns(2)
    with left:
        st.subheader("By decision")
        st.dataframe(df["dyn_pred"].value_counts().rename_axis("decision").to_frame("count"))
    with right:
        if "rule_id" in df.columns:
            st.subheader("Top rules by FP count")
            by_rule = df.groupby(["rule_id", "dyn_pred"]).size().unstack(fill_value=0)
            by_rule = by_rule.sort_values("FP", ascending=False)
            st.dataframe(by_rule.head(15))

    # Hide/show logic
    view = df if not suppress_toggle else df[df["dyn_pred"] != "FP"].copy()

    st.divider()
    st.subheader("Alerts")
    st.caption(f"Showing {len(view)} of {total} alerts at "
               f"FP similarity ≥ {conf_thr:.4f} and margin {tp_margin:.3f}"
               + (" (critical never suppressed)" if never_suppress_critical else ""))

    # Keep columns tidy for display
    display_cols = [c for c in [
        "alert_id","rule_id","severity","file_path","function_name",
        "message","fp_sim","tp_sim","dyn_pred","rationale","nearest_fp_alert_id"
    ] if c in view.columns]
    st.dataframe(view[display_cols], use_container_width=True, height=560)

    # Download filtered view
    st.download_button(
        "Download current view (CSV)",
        data=view.to_csv(index=False),
        file_name="filtered_alerts.csv"
    )

else:
    st.info("Upload a scored CSV (e.g., `scored/scored_alerts.csv` or `scored/scored_with_rationale.csv`).")
