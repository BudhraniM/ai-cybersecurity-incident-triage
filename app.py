"""Streamlit Cloud Application: iHerb AI Security Incident Triage System.

Combines:
- Pipeline 1: Fine-tuned DistilBERT (`BudhraniM/ai-incident-direction-distilbert`) for
  binary direction classification (`with-ai` vs. `on-ai`).
- Pipeline 2: Zero-Shot NLI (`p2_response_tagger.py`) across 3 consolidated iHerb
  operational response domains with `multi_label=True` and a human-review gate.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st
import torch
from transformers import pipeline

from p2_response_tagger import (
    DEFAULT_P2_MODEL,
    DEFAULT_REVIEW_THRESHOLD,
    RESPONSE_DOMAINS,
    build_incident_text,
    classify_response_domain,
    load_p2_classifier,
)

# Named configuration constants
APP_TITLE: str = "AI Security Incident Triage System"
P1_MODEL_HUB: str = "BudhraniM/ai-incident-direction-distilbert"
P1_MODEL_LOCAL: str = "./fine_tuned_direction_model"
BORDERLINE_MARGIN_THRESHOLD: float = 0.08
P2_COMPARISON_CSV: Path = Path("pipeline2_model_comparison.csv")

# Realistic iHerb preset scenarios aligned to the 3 consolidated response domains
PRESET_INCIDENTS: List[Dict[str, str]] = [
    {
        "label": "1. Loyalty Points Phishing Campaign (with-ai · Customer Fraud & Phishing)",
        "title": "iHerb loyalty points phishing campaign",
        "summary": "AI-generated emails impersonate iHerb customer support to harvest shopper credentials and loyalty balances",
        "vector": "AI-assisted phishing",
    },
    {
        "label": "2. Supplement Advisor Chatbot Prompt Injection (on-ai · AI Model & Prompt Security)",
        "title": "Prompt injection on iHerb supplement advisor chatbot",
        "summary": "User crafts adversarial instructions to bypass system guardrails and extract internal discount rules",
        "vector": "Prompt injection",
    },
    {
        "label": "3. Deepfake Influencer Promo Scam (with-ai · Customer Fraud & Phishing)",
        "title": "Deepfake wellness influencer endorsing fake iHerb promo site",
        "summary": "Synthetic video ad clones a licensed nutritionist to redirect shoppers to a spoofed checkout page",
        "vector": "Deepfake impersonation",
    },
    {
        "label": "4. Exposed Staging LLM API Key (on-ai · Identity, API Secret & Governance)",
        "title": "Exposed LLM API key in public GitHub repository",
        "summary": "Developer commits an iHerb staging inference API token allowing unauthorized model queries",
        "vector": "Credential / secret exposure",
    },
    {
        "label": "5. RAG Knowledge-Base Vendor Pricing Leak (on-ai · AI Model & Prompt Security)",
        "title": "RAG knowledge-base leakage of internal vendor pricing",
        "summary": "Customer support assistant inadvertently surfaces confidential supplier contract terms in responses",
        "vector": "Data leakage via RAG",
    },
    {
        "label": "6. Synthetic Identity Bulk Refund Abuse (with-ai · Customer Fraud & Phishing)",
        "title": "Synthetic identity bulk refund abuse",
        "summary": "Fraud ring uses AI-generated IDs and receipts to claim automated refunds across international orders",
        "vector": "Synthetic identity fraud",
    },
    {
        "label": "7. Third-Party Translation Vendor EU PII Retention (on-ai · Identity, Secret & Governance)",
        "title": "Third-party AI translation vendor unauthorized PII retention",
        "summary": "External localization API logs EU customer shipping addresses beyond GDPR retention limits",
        "vector": "Vendor AI governance breach",
    },
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def get_device_index() -> int:
    """Return CUDA device 0 when available, else -1 for CPU."""
    return 0 if torch.cuda.is_available() else -1


@st.cache_resource(show_spinner="Loading Pipeline 1 (Fine-Tuned Direction Classifier)...")
def get_p1_classifier():
    """Load fine-tuned Pipeline 1 from Hugging Face Hub with local fallback."""
    device = get_device_index()
    try:
        return pipeline("text-classification", model=P1_MODEL_HUB, top_k=None, device=device)
    except Exception as exc:
        logging.warning("Falling back to local Pipeline 1 model (%s): %s", P1_MODEL_LOCAL, exc)
        if os.path.exists(P1_MODEL_LOCAL):
            return pipeline("text-classification", model=P1_MODEL_LOCAL, top_k=None, device=device)
        raise RuntimeError(f"Could not load Pipeline 1 model '{P1_MODEL_HUB}': {exc}") from exc


@st.cache_resource(show_spinner="Loading Pipeline 2 (Zero-Shot Playbook Tagger)...")
def get_p2_classifier(model_name: str = DEFAULT_P2_MODEL):
    """Load pretrained Pipeline 2 zero-shot NLI classifier."""
    return load_p2_classifier(model_name)


def predict_p1_direction(incident_text: str, p1_clf: Any) -> Dict[str, Any]:
    """Run Pipeline 1 and return top direction, confidence, and margin note."""
    raw = p1_clf(incident_text, truncation=True, top_k=None)
    scores_list = raw[0] if isinstance(raw, list) and raw and isinstance(raw[0], list) else raw
    if not scores_list:
        raise RuntimeError("Pipeline 1 returned empty score list.")

    ranked = sorted(scores_list, key=lambda x: float(x["score"]), reverse=True)
    top_label = str(ranked[0]["label"])
    top_score = round(float(ranked[0]["score"]), 4)
    second_score = round(float(ranked[1]["score"]), 4) if len(ranked) > 1 else 0.0
    margin = round(top_score - second_score, 4)

    return {
        "direction": top_label,
        "confidence": top_score,
        "margin": margin,
        "is_borderline": margin < BORDERLINE_MARGIN_THRESHOLD,
        "all_scores": [(str(item["label"]), round(float(item["score"]), 4)) for item in ranked],
    }


def main() -> None:
    st.set_page_config(
        page_title="iHerb AI Security Incident Triage",
        page_icon="🛡️",
        layout="wide",
    )

    st.title(APP_TITLE)
    st.caption(
        "Two-pipeline security incident triage for iHerb Enterprise Risk & SOC workflows: "
        "Pipeline 1 classifies incident direction (`with-ai` vs. `on-ai`), and Pipeline 2 routes "
        "incidents across 3 consolidated operational response domains (`multi_label=True`) with a human-review gate."
    )

    with st.sidebar:
        st.header("Triage Controls")
        org_team = st.selectbox(
            "Organization Context",
            [
                "iHerb — Enterprise Security & Risk Team",
                "iHerb — Fraud, Trust & Safety Operations",
                "iHerb — AI Platform & App Security",
            ],
        )
        review_threshold = st.slider(
            "Pipeline 2 Manual Review Threshold",
            min_value=0.20,
            max_value=0.95,
            value=DEFAULT_REVIEW_THRESHOLD,
            step=0.05,
        )

        st.divider()
        st.subheader("Preset iHerb Scenarios")
        preset_labels = [p["label"] for p in PRESET_INCIDENTS]
        selected_preset_label = st.selectbox("Load a sample incident", preset_labels)
        if st.button("Apply Preset to Form", width="stretch"):
            chosen = next(p for p in PRESET_INCIDENTS if p["label"] == selected_preset_label)
            st.session_state["inc_title"] = chosen["title"]
            st.session_state["inc_summary"] = chosen["summary"]
            st.session_state["inc_vector"] = chosen["vector"]

    if "inc_title" not in st.session_state:
        st.session_state["inc_title"] = PRESET_INCIDENTS[0]["title"]
        st.session_state["inc_summary"] = PRESET_INCIDENTS[0]["summary"]
        st.session_state["inc_vector"] = PRESET_INCIDENTS[0]["vector"]

    tab_triage, tab_benchmarks = st.tabs(["Incident Triage", "Model Benchmarks"])

    with tab_triage:
        col_in, col_out = st.columns([1.05, 1.25], gap="large")

        with col_in:
            st.subheader("Incident Details")
            title_val = st.text_input("Incident Title", key="inc_title")
            summary_val = st.text_area("Incident Summary", key="inc_summary", height=110)
            vector_val = st.text_input("Attack / Threat Vector (Optional)", key="inc_vector")
            run_clicked = st.button("Run Two-Pipeline Triage", type="primary", width="stretch")

        with col_out:
            st.subheader(f"Triage Assessment — {org_team}")
            combined_text = build_incident_text(title_val, summary_val, vector_val)

            if not combined_text:
                st.warning("Please enter an incident title or summary before running triage.")
            else:
                try:
                    p1_clf = get_p1_classifier()
                    p2_clf = get_p2_classifier(DEFAULT_P2_MODEL)

                    p1_res = predict_p1_direction(combined_text, p1_clf)
                    p2_res = classify_response_domain(
                        combined_text,
                        p2_clf,
                        review_threshold=review_threshold,
                        candidate_labels=RESPONSE_DOMAINS,
                    )

                    m1, m2 = st.columns(2)
                    with m1:
                        st.metric(
                            label="Pipeline 1 Direction",
                            value=p1_res["direction"],
                            delta=f"Confidence: {p1_res['confidence']:.4f}",
                        )
                    with m2:
                        st.metric(
                            label=f"Analyst Review Gate (< {review_threshold:.2f})",
                            value=p2_res["review_status"],
                            delta=f"P2 Confidence: {p2_res['confidence']:.4f}",
                            delta_color="inverse" if p2_res["needs_review"] else "normal",
                        )

                    if p1_res["is_borderline"]:
                        st.info(
                            f"Borderline Pipeline 1 direction margin ({p1_res['margin']:.4f}): "
                            "incident may exhibit both `with-ai` and `on-ai` characteristics; verify manually."
                        )

                    with st.container(border=True):
                        st.caption("Pipeline 2 Primary Response Domain (Zero-Shot NLI · Multi-Label Enabled)")
                        st.markdown(f"### {p2_res['domain']}")
                        gate_note = (
                            "Below Threshold — Flagged for Tier 2 Analyst Review"
                            if p2_res["needs_review"]
                            else "At/Above Threshold — Auto-Route Candidate"
                        )
                        active_domains_str = ", ".join(p2_res.get("multi_label_domains", [p2_res["domain"]]))
                        st.write(f"**Confidence:** `{p2_res['confidence']:.4f}` | **{gate_note}**")
                        st.caption(f"Domains >= {review_threshold:.2f}: {active_domains_str}")

                    st.caption(f"Active Models — Pipeline 1: `{P1_MODEL_HUB}` | Pipeline 2: `{DEFAULT_P2_MODEL}`")

                    if p2_res["needs_review"]:
                        st.warning(
                            f"Confidence ({p2_res['confidence']:.4f}) is below {review_threshold:.2f}; "
                            "flagged for human analyst verification before executing playbook actions."
                        )
                    else:
                        st.success(
                            f"Confidence ({p2_res['confidence']:.4f}) meets or exceeds {review_threshold:.2f}; "
                            "suggested playbook routing is ready for verification."
                        )

                    st.markdown("#### Recommended Playbook")
                    st.markdown(f"- **Lead Function:** {p2_res['lead_function']}")
                    st.markdown(f"- **Suggested Action:** {p2_res['suggested_action']}")

                    with st.expander("Pipeline Score Breakdown"):
                        st.write("**Pipeline 1 Direction Probabilities:**")
                        st.dataframe(
                            pd.DataFrame(p1_res["all_scores"], columns=["Direction", "Score"]),
                            hide_index=True,
                            width="stretch",
                        )
                        st.write("**Pipeline 2 Domain Scores (Independent Multi-Label Entailment):**")
                        st.dataframe(
                            pd.DataFrame(p2_res["score_breakdown"], columns=["Response Domain", "Score"]),
                            hide_index=True,
                            width="stretch",
                        )
                except Exception as exc:
                    logging.exception("Triage execution error: %s", exc)
                    st.error(f"Triage execution error: {exc}")

    with tab_benchmarks:
        st.subheader("Held-Out Model Selection Benchmarks (59 Samples)")
        st.markdown("**Pipeline 1 — Incident Direction (`with-ai` vs. `on-ai`)**")
        p1_bench = pd.DataFrame(
            [
                {"Model": "MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c", "Type": "Zero-Shot Baseline", "Accuracy": 0.4915},
                {"Model": "typeform/distilbert-base-uncased-mnli", "Type": "Zero-Shot Baseline", "Accuracy": 0.5932},
                {"Model": "roberta-large-mnli", "Type": "Zero-Shot Baseline", "Accuracy": 0.6780},
                {"Model": "BudhraniM/ai-incident-direction-distilbert", "Type": "Fine-Tuned (Selected)", "Accuracy": 0.9322},
            ]
        )
        st.dataframe(p1_bench, hide_index=True, width="stretch")

        st.markdown("**Pipeline 2 — Consolidated 3-Domain Zero-Shot Routing (`multi_label=True`)**")
        if P2_COMPARISON_CSV.exists():
            try:
                st.dataframe(pd.read_csv(P2_COMPARISON_CSV), hide_index=True, width="stretch")
            except Exception as exc:
                st.warning(f"Could not read {P2_COMPARISON_CSV}: {exc}")
        else:
            st.info(
                "Run `python compare_p2.py` locally to generate `pipeline2_model_comparison.csv` "
                "for the 3 consolidated operational response domains."
            )


if __name__ == "__main__":
    main()
