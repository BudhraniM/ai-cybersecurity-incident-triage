"""Compare 3 Pretrained Hugging Face Zero-Shot Models for Pipeline 2 (3 Consolidated Domains).

Evaluates mean top-label confidence, < 0.60 human-review rate, and CPU inference runtime
on the 59-sample held-out set and saves results to `pipeline2_model_comparison.csv`.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

import pandas as pd

from p2_response_tagger import (
    DEFAULT_REVIEW_THRESHOLD,
    RESPONSE_DOMAINS,
    classify_response_domain,
    load_benchmark_sample,
    load_p2_classifier,
)

logger = logging.getLogger(__name__)

CANDIDATE_P2_MODELS: List[str] = [
    "typeform/distilbert-base-uncased-mnli",
    "MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c",
    "facebook/bart-large-mnli",
]


def benchmark_p2_models(
    models: List[str] = CANDIDATE_P2_MODELS,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
) -> pd.DataFrame:
    """Systematically benchmark each candidate pretrained NLI model on the 59-row sample."""
    sample_df = load_benchmark_sample()
    texts: List[str] = sample_df["incident_text"].tolist()

    summary_rows: List[Dict[str, Any]] = []
    for model_name in models:
        print(f"Benchmarking Pipeline 2 candidate: {model_name} ...")
        try:
            clf = load_p2_classifier(model_name)
            # Warmup call so model loading overhead is separated from inference runtime
            _ = classify_response_domain(texts[0], clf, review_threshold=review_threshold)

            start_t = time.perf_counter()
            confidences: List[float] = []
            flagged_count = 0

            for txt in texts:
                out = classify_response_domain(
                    txt,
                    clf,
                    review_threshold=review_threshold,
                    candidate_labels=RESPONSE_DOMAINS,
                )
                confidences.append(out["confidence"])
                if out["needs_review"]:
                    flagged_count += 1

            elapsed_sec = round(time.perf_counter() - start_t, 2)
            mean_conf = round(sum(confidences) / len(confidences), 4)
            review_rate_pct = round((flagged_count / len(texts)) * 100.0, 2)

            summary_rows.append(
                {
                    "model_name": model_name,
                    "num_samples": len(texts),
                    "mean_confidence": mean_conf,
                    "review_rate_pct": review_rate_pct,
                    "flagged_count": flagged_count,
                    "runtime_sec": elapsed_sec,
                    "sec_per_item": round(elapsed_sec / len(texts), 4),
                }
            )
            print(
                f"  -> Mean Conf: {mean_conf:.4f} | Review Rate (<{review_threshold:.2f}): "
                f"{review_rate_pct:.2f}% | Runtime: {elapsed_sec:.2f}s"
            )
        except Exception as exc:
            logger.exception("Error benchmarking '%s': %s", model_name, exc)
            summary_rows.append(
                {
                    "model_name": model_name,
                    "num_samples": len(texts),
                    "mean_confidence": None,
                    "review_rate_pct": None,
                    "flagged_count": None,
                    "runtime_sec": None,
                    "error": str(exc),
                }
            )

    results_df = pd.DataFrame(summary_rows)
    results_df.to_csv("pipeline2_model_comparison.csv", index=False)
    return results_df


if __name__ == "__main__":
    df_out = benchmark_p2_models()
    print("\n=== Pipeline 2 Model Comparison Summary ===")
    print(df_out.to_string(index=False))
