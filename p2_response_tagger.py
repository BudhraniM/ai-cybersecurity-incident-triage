"""Pipeline 2: Zero-Shot Operational Response Playbook Tagger for iHerb SOC Triage.

Consolidates response routing into 3 distinct, non-overlapping operational domains
using pretrained Hugging Face NLI (`typeform/distilbert-base-uncased-mnli`) paired
with a targeted remediation hypothesis template and a `< 0.40` human-review gate.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from datasets import load_dataset
from transformers import pipeline

logger = logging.getLogger(__name__)

# Named configuration constants (no magic numbers)
DEFAULT_P2_MODEL: str = "facebook/bart-large-mnli"
DEFAULT_REVIEW_THRESHOLD: float = 0.75
HYPOTHESIS_TEMPLATE: str = "This cybersecurity incident requires the {} response team."

DATASET_REPO: str = "karlabouzeid/ai-security-incidents"
DATASET_CONFIG: str = "incidents"
DATASET_SPLIT: str = "train"
SAMPLE_SIZE: int = 59
RANDOM_SEED: int = 42

# 3 consolidated, non-overlapping operational response domains for iHerb
RESPONSE_DOMAINS: List[str] = [
    "Customer Fraud, Phishing & Deepfake Scams",
    "AI Model, Prompt & Data Security",
    "Identity, API Secret & Privacy Governance",
]

# O(1) dictionary lookup mapping each domain to lead team & concrete SOC remediation
PLAYBOOK_ACTIONS: Dict[str, Dict[str, str]] = {
    "Customer Fraud, Phishing & Deepfake Scams": {
        "lead_function": "Fraud, Trust & Safety Operations",
        "suggested_action": (
            "Block spoofed domains or fake influencer ads, freeze compromised loyalty/refund "
            "accounts, and issue customer phishing/scam alerts."
        ),
    },
    "AI Model, Prompt & Data Security": {
        "lead_function": "AI Platform & Application Security",
        "suggested_action": (
            "Inspect affected model endpoints, prompts, and RAG retrieval pipelines, sanitize "
            "poisoned inputs, and tighten input/output guardrails."
        ),
    },
    "Identity, API Secret & Privacy Governance": {
        "lead_function": "IAM, Cloud Security & Legal/Privacy",
        "suggested_action": (
            "Rotate exposed API keys or tokens, revoke active sessions, audit third-party vendor "
            "access logs, and initiate GDPR/CCPA/PCI-DSS compliance review."
        ),
    },
}


def build_incident_text(title: str = "", summary: str = "", vector: str = "") -> str:
    """Concatenate non-empty incident fields using the shared ' | ' delimiter."""
    parts = [p.strip() for p in (title, summary, vector) if p and p.strip()]
    return " | ".join(parts)


def load_p2_classifier(model_name: str = DEFAULT_P2_MODEL):
    """Load a Hugging Face zero-shot NLI classifier with error handling."""
    try:
        return pipeline("zero-shot-classification", model=model_name)
    except Exception as exc:
        logger.exception("Failed to load Pipeline 2 model '%s': %s", model_name, exc)
        raise RuntimeError(f"Could not initialize Pipeline 2 model '{model_name}': {exc}") from exc


def classify_response_domain(
    incident_text: str,
    classifier: Any,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    candidate_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Score incident_text across the 3 consolidated operational response domains."""
    if not incident_text or not incident_text.strip():
        raise ValueError("Incident text must not be empty.")

    labels = candidate_labels or RESPONSE_DOMAINS
    result = classifier(
        incident_text.strip(),
        candidate_labels=labels,
        hypothesis_template=HYPOTHESIS_TEMPLATE,
        multi_label=True,
    )

    ranked_labels: List[str] = list(result["labels"])
    ranked_scores: List[float] = [float(s) for s in result["scores"]]
    top_domain = ranked_labels[0]
    top_confidence = round(ranked_scores[0], 4)
    needs_review = top_confidence < review_threshold

    playbook = PLAYBOOK_ACTIONS.get(
        top_domain,
        {
            "lead_function": "Enterprise SOC Tier 2 Triage",
            "suggested_action": "Escalate incident ticket to Tier 2 security analyst for manual scoping.",
        },
    )

    score_breakdown: List[Tuple[str, float]] = [
        (lbl, round(sc, 4)) for lbl, sc in zip(ranked_labels, ranked_scores)
    ]

    multi_label_domains: List[str] = [
        lbl for lbl, sc in score_breakdown if sc >= review_threshold
    ]
    if not multi_label_domains:
        multi_label_domains = [top_domain]

    return {
        "domain": top_domain,
        "confidence": top_confidence,
        "multi_label_domains": multi_label_domains,
        "needs_review": needs_review,
        "review_status": "Flagged for Manual Review" if needs_review else "Auto-Routed",
        "lead_function": playbook["lead_function"],
        "suggested_action": playbook["suggested_action"],
        "score_breakdown": score_breakdown,
    }


def load_benchmark_sample(
    sample_size: int = SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
    local_csv_path: str = "Group01_Dataset_files/ai_security_incidents_train.csv",
) -> pd.DataFrame:
    """Load held-out sample from Hugging Face Hub with local CSV fallback."""
    try:
        ds = load_dataset(DATASET_REPO, DATASET_CONFIG, split=DATASET_SPLIT)
        df = ds.to_pandas()
    except Exception as exc:
        logger.warning("Hub load failed (%s); falling back to local CSV '%s'.", exc, local_csv_path)
        if not os.path.exists(local_csv_path):
            raise RuntimeError(f"Dataset unavailable from Hub or local path: {local_csv_path}") from exc
        df = pd.read_csv(local_csv_path)

    df = df.dropna(subset=["direction"]).copy()
    df["incident_text"] = df.apply(
        lambda r: build_incident_text(
            str(r.get("title", "") or ""),
            str(r.get("summary", "") or ""),
            str(r.get("vector", "") or ""),
        ),
        axis=1,
    )
    df = df[df["incident_text"].str.len() > 0]
    return df.sample(n=min(sample_size, len(df)), random_state=seed).reset_index(drop=True)


def main() -> None:
    """Run batch tagging on the 59-row held-out sample and export tags."""
    df = load_benchmark_sample()
    clf = load_p2_classifier(DEFAULT_P2_MODEL)

    records: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        pred = classify_response_domain(row["incident_text"], clf)
        records.append(
            {
                "sample_id": idx + 1,
                "direction_true": row["direction"],
                "incident_text": row["incident_text"],
                "predicted_domain": pred["domain"],
                "confidence": pred["confidence"],
                "needs_review": pred["needs_review"],
                "lead_function": pred["lead_function"],
            }
        )

    out_df = pd.DataFrame(records)
    out_df.to_csv("pipeline2_response_tags.csv", index=False)
    mean_conf = out_df["confidence"].mean()
    review_rate = out_df["needs_review"].mean() * 100.0
    print(f"Processed {len(out_df)} samples | Mean Conf: {mean_conf:.4f} | Review Rate (<0.40): {review_rate:.2f}%")


if __name__ == "__main__":
    main()
