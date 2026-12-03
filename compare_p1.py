import logging
from pathlib import Path
import time
from typing import Dict, List
from datasets import load_dataset
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import torch
from transformers import pipeline

# Named constants to keep configuration explicit and avoid magic numbers
DATASET_REPO = "karlabouzeid/ai-security-incidents"
DATASET_CONFIG = "incidents"
DATASET_SPLIT = "train"
TARGET_COLUMN = "direction"
FINETUNED_MODEL_DIR = Path("models/pipeline1_finetuned")
OUTPUT_CSV_PATH = Path("results/pipeline1_model_comparison.csv")

TEST_SPLIT_RATIO = 0.20
RANDOM_SEED = 42
BATCH_SIZE = 16

# Dictionary for O(1) mapping between dataset values and clear candidate labels
CANDIDATE_LABELS: List[str] = ["with-ai", "on-ai"]
HYPOTHESIS_TEMPLATE = (
    "This AI security incident involves {} AI systems or capabilities."
)

# Three comparable pretrained models + local fine-tuned model for side-by-side comparison
MODEL_CONFIGS: List[Dict[str, str]] = [
    {
        "stage": "Pretrained (Zero-Shot)",
        "model_id": "MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c",
        "pipeline_task": "zero-shot-classification",
    },
    {
        "stage": "Pretrained (Zero-Shot)",
        "model_id": "typeform/distilbert-base-uncased-mnli",
        "pipeline_task": "zero-shot-classification",
    },
    {
        "stage": "Pretrained (Zero-Shot)",
        "model_id": "FacebookAI/roberta-large-mnli",
        "pipeline_task": "zero-shot-classification",
    },
    {
        "stage": "Fine-Tuned",
        "model_id": str(FINETUNED_MODEL_DIR),
        "pipeline_task": "text-classification",
    },
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def build_incident_text(row: Dict[str, object]) -> str:
  """Combine relevant non-empty text fields cleanly without leaking target labels."""
  parts: List[str] = []
  for field in ("title", "summary", "vector"):
    val = row.get(field)
    if val is not None and str(val).strip():
      parts.append(str(val).strip())
  return " | ".join(parts)


def load_held_out_test_set() -> tuple[List[str], List[str]]:
  """Load dataset, filter valid rows, and return the held-out test split."""
  ds = load_dataset(DATASET_REPO, DATASET_CONFIG)[DATASET_SPLIT]
  records = []

  for row in ds:
    label = row.get(TARGET_COLUMN)
    if label in CANDIDATE_LABELS:
      text = build_incident_text(row)
      if text:
        records.append({"text": text, "label": str(label)})

  if not records:
    raise ValueError("No valid records found after filtering target labels.")

  df = pd.DataFrame(records)
  _, test_df = train_test_split(
      df,
      test_size=TEST_SPLIT_RATIO,
      random_state=RANDOM_SEED,
      stratify=df["label"],
  )
  return test_df["text"].tolist(), test_df["label"].tolist()


def evaluate_model(
    cfg: Dict[str, str],
    texts: List[str],
    true_labels: List[str],
) -> Dict[str, object]:
  """Run a Hugging Face pipeline on test texts and return accuracy, F1, and runtime."""
  device = 0 if torch.cuda.is_available() else -1
  task = cfg["pipeline_task"]
  model_id = cfg["model_id"]

  clf = pipeline(task=task, model=model_id, device=device)

  start_time = time.perf_counter()
  if task == "zero-shot-classification":
    outputs = clf(
        texts,
        candidate_labels=CANDIDATE_LABELS,
        hypothesis_template=HYPOTHESIS_TEMPLATE,
        batch_size=BATCH_SIZE,
        truncation=True,
    )
    pred_labels = [item["labels"][0] for item in outputs]
  else:
    outputs = clf(
        texts,
        batch_size=BATCH_SIZE,
        truncation=True,
    )
    pred_labels = [item["label"] for item in outputs]

  elapsed_sec = time.perf_counter() - start_time
  acc = accuracy_score(true_labels, pred_labels)
  weighted_f1 = f1_score(
      true_labels, pred_labels, average="weighted", zero_division=0
  )

  return {
      "stage": cfg["stage"],
      "model_id": model_id,
      "task": task,
      "test_samples": len(texts),
      "accuracy": round(float(acc), 4),
      "weighted_f1": round(float(weighted_f1), 4),
      "runtime_sec": round(elapsed_sec, 3),
      "avg_ms_per_item": round((elapsed_sec / max(len(texts), 1)) * 1000, 2),
  }


def main() -> None:
  """Execute systematic model comparison and save results for reporting."""
  try:
    test_texts, test_labels = load_held_out_test_set()
    results: List[Dict[str, object]] = []

    for cfg in MODEL_CONFIGS:
      try:
        logging.info("Evaluating [%s] %s", cfg["stage"], cfg["model_id"])
        metrics = evaluate_model(cfg, test_texts, test_labels)
        results.append(metrics)
      except Exception as model_exc:
        logging.warning(
            "Could not evaluate %s: %s", cfg["model_id"], model_exc
        )

    if not results:
      raise RuntimeError("No models were successfully evaluated.")

    results_df = pd.DataFrame(results)
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_CSV_PATH, index=False)

    print("\n=== Pipeline 1 Model Comparison Results ===")
    print(results_df.to_string(index=False))

  except Exception as exc:
    logging.error("Model comparison failed: %s", exc)
    raise


if __name__ == "__main__":
  main()