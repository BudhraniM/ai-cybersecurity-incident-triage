from collections.abc import Mapping
import logging
from pathlib import Path
import time
from typing import Any, Dict, List
from datasets import load_dataset
import pandas as pd
import torch
from transformers import pipeline

# Named constants (avoids magic numbers and centralizes configuration)
DATASET_REPO = "karlabouzeid/ai-security-incidents"
DATASET_CONFIG = "incidents"
DATASET_SPLIT = "train"
DEFAULT_P2_MODEL = "typeform/distilbert-base-uncased-mnli"
OUTPUT_P2_CSV = Path("results/pipeline2_response_tags.csv")

SAMPLE_LIMIT = 59
BATCH_SIZE = 16
RANDOM_SEED = 42
LOW_CONFIDENCE_THRESHOLD = 0.40

HYPOTHESIS_TEMPLATE = (
    "The primary operational response domain for this security incident is {}."
)

# Dictionaries chosen for O(1) lookup from response domain to definition and playbook action
RESPONSE_DOMAINS: Dict[str, str] = {
    "Fraud, Deepfake & Scam Mitigation": (
        "financial fraud, deepfake impersonation, romance or investment scams, "
        "and social engineering abuse"
    ),
    "AI Model, Data & Prompt Security": (
        "compromising AI models or weights, poisoning or extracting training/inference data, "
        "and adversarial prompt or agent manipulation"
    ),
    "Access, Identity & Secret Hardening": (
        "stolen API keys or tokens, unauthorized account or vendor access, "
        "and credential or session compromise"
    ),
    "Governance, Legal & Incident Escalation": (
        "regulatory investigations, statutory breach reporting, law-enforcement coordination, "
        "and formal risk/compliance escalation"
    ),
}

RESPONSE_PLAYBOOK: Dict[str, str] = {
    "Fraud, Deepfake & Scam Mitigation": (
        "Coordinate with Fraud/Trust & Safety to block synthetic vectors, "
        "warn affected users, and share threat indicators."
    ),
    "AI Model, Data & Prompt Security": (
        "Coordinate with AI Platform/Security to inspect model/data exposure, "
        "restrict affected endpoints, and harden input/output guardrails."
    ),
    "Access, Identity & Secret Hardening": (
        "Coordinate with IAM/Cloud Security to rotate exposed credentials, "
        "revoke active sessions, and audit access/vendor logs."
    ),
    "Governance, Legal & Incident Escalation": (
        "Escalate to Legal, Risk & Compliance for regulatory reporting, "
        "law-enforcement coordination, and formal incident governance."
    ),
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def build_incident_text(row: Mapping[str, Any]) -> str:
  """Combine non-empty descriptive fields for downstream triage analysis."""
  parts: List[str] = []
  for field in ("title", "summary", "vector"):
    val = row.get(field)
    if val is not None and str(val).strip():
      parts.append(str(val).strip())
  return " | ".join(parts)


def load_sample_incidents(limit: int = SAMPLE_LIMIT) -> pd.DataFrame:
  """Load incident records cleanly and return a reproducible sample slice."""
  ds = load_dataset(DATASET_REPO, DATASET_CONFIG)[DATASET_SPLIT]
  rows: List[Dict[str, str]] = []

  for idx, row in enumerate(ds):
    if not isinstance(row, Mapping):
      continue
    text = build_incident_text(row)
    if text:
      raw_id = row.get("id")
      raw_title = row.get("title")
      raw_direction = row.get("direction")
      rows.append({
          "incident_id": str(raw_id) if raw_id else f"row_{idx}",
          "title": str(raw_title) if raw_title is not None else "",
          "actual_direction": (
              str(raw_direction) if raw_direction is not None else ""
          ),
          "text": text,
      })

  if not rows:
    raise ValueError("No valid incident text rows found in dataset.")

  df = pd.DataFrame(rows)
  sampled_df = df.sample(n=min(limit, len(df)), random_state=RANDOM_SEED).copy()
  return sampled_df.reset_index(drop=True)


def run_response_tagging(
    df: pd.DataFrame, model_id: str = DEFAULT_P2_MODEL
) -> pd.DataFrame:
  """Run zero-shot response domain classification, attach playbook, and flag low confidence."""
  device = 0 if torch.cuda.is_available() else -1
  clf = pipeline(
      task="zero-shot-classification",
      model=model_id,
      device=device,
  )

  texts = df["text"].tolist()
  # Pass descriptive domain text to NLI while mapping cleanly back to canonical labels
  description_to_label: Dict[str, str] = {
      desc: label for label, desc in RESPONSE_DOMAINS.items()
  }
  candidate_descriptions = list(description_to_label.keys())

  start_time = time.perf_counter()
  outputs = clf(
      texts,
      candidate_labels=candidate_descriptions,
      hypothesis_template=HYPOTHESIS_TEMPLATE,
      batch_size=BATCH_SIZE,
      truncation=True,
  )
  elapsed_sec = time.perf_counter() - start_time

  if not isinstance(outputs, list):
    raise RuntimeError(
        "Unexpected zero-shot pipeline output format; expected a list."
    )

  top_labels: List[str] = []
  top_scores: List[float] = []
  review_flags: List[bool] = []
  playbooks: List[str] = []

  for item in outputs:
    if (
        not isinstance(item, Mapping)
        or "labels" not in item
        or "scores" not in item
    ):
      continue
    labels_list = list(item["labels"])
    scores_list = list(item["scores"])
    best_desc = str(labels_list[0])
    best_score = round(float(scores_list[0]), 4)
    canonical_label = description_to_label.get(best_desc, best_desc)

    top_labels.append(canonical_label)
    top_scores.append(best_score)
    review_flags.append(best_score < LOW_CONFIDENCE_THRESHOLD)
    playbooks.append(
        RESPONSE_PLAYBOOK.get(
            canonical_label,
            "Review manually with Security Operations and Risk.",
        )
    )

  result_df = df[["incident_id", "title", "actual_direction"]].copy()
  result_df["recommended_response_domain"] = top_labels
  result_df["confidence"] = top_scores
  result_df["needs_manual_review"] = review_flags
  result_df["suggested_action"] = playbooks
  result_df["batch_runtime_sec"] = round(elapsed_sec, 3)
  return result_df


def main() -> None:
  try:
    sample_df = load_sample_incidents(SAMPLE_LIMIT)
    tagged_df = run_response_tagging(sample_df, DEFAULT_P2_MODEL)

    OUTPUT_P2_CSV.parent.mkdir(parents=True, exist_ok=True)
    tagged_df.to_csv(OUTPUT_P2_CSV, index=False)

    flagged_count = int(tagged_df["needs_manual_review"].sum())
    print("\n=== Pipeline 2 Sample Response Triage ===")
    print(
        tagged_df[[
            "incident_id",
            "recommended_response_domain",
            "confidence",
            "needs_manual_review",
        ]]
        .head(10)
        .to_string(index=False)
    )
    print(
        f"\nSaved {len(tagged_df)} rows to {OUTPUT_P2_CSV} | Flagged for"
        f" review (<{LOW_CONFIDENCE_THRESHOLD:.2f}): {flagged_count}/"
        f"{len(tagged_df)} | Runtime: {tagged_df['batch_runtime_sec'].iloc[0]}s"
    )
  except Exception as exc:
    logging.error("Pipeline 2 response tagging failed: %s", exc)
    raise


if __name__ == "__main__":
  main()