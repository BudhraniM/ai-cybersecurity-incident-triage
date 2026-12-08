from collections.abc import Mapping
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple
from datasets import load_dataset
import pandas as pd
import streamlit as st
import torch
from transformers import pipeline

# Named constants (avoids magic numbers and centralizes configuration)
APP_TITLE = "AI Security Incident Triage System"
DATASET_REPO = "karlabouzeid/ai-security-incidents"
DATASET_CONFIG = "incidents"
DATASET_SPLIT = "train"

FINETUNED_P1_DIR = Path("models/pipeline1_finetuned")
FALLBACK_P1_MODEL = "typeform/distilbert-base-uncased-mnli"
HF_P1_MODEL_ID = "BudhraniM/ai-incident-direction-distilbert"
DEFAULT_P2_MODEL = "typeform/distilbert-base-uncased-mnli"
P1_COMPARISON_CSV = Path("results/pipeline1_model_comparison.csv")

DEFAULT_REVIEW_THRESHOLD = 0.40
P1_CANDIDATE_LABELS: List[str] = ["with-ai", "on-ai"]
P1_HYPOTHESIS_TEMPLATE = (
    "This AI security incident involves {} AI systems or capabilities."
)
P2_HYPOTHESIS_TEMPLATE = (
    "The primary operational response domain for this security incident is {}."
)

RESPONSE_DOMAINS: Dict[str, str] = {
    "Fraud, Deepfake & Scam Mitigation": (
        "financial fraud, deepfake impersonation, romance or investment scams,"
        " and social engineering abuse"
    ),
    "AI Model, Data & Prompt Security": (
        "compromising AI models or weights, poisoning or extracting"
        " training/inference data, and adversarial prompt or agent manipulation"
    ),
    "Access, Identity & Secret Hardening": (
        "stolen API keys or tokens, unauthorized account or vendor access, and"
        " credential or session compromise"
    ),
    "Governance, Legal & Incident Escalation": (
        "regulatory investigations, statutory breach reporting, law-enforcement"
        " coordination, and formal risk/compliance escalation"
    ),
}

RESPONSE_PLAYBOOK: Dict[str, Dict[str, str]] = {
    "Fraud, Deepfake & Scam Mitigation": {
        "lead_team": "Fraud & Trust / Safety",
        "action": (
            "Block synthetic or impersonation vectors, warn affected users,"
            " and share threat indicators across fraud and abuse controls."
        ),
    },
    "AI Model, Data & Prompt Security": {
        "lead_team": "AI Platform & Application Security",
        "action": (
            "Inspect affected model endpoints, prompts, and data pipelines,"
            " restrict risky access, and tighten input/output guardrails."
        ),
    },
    "Access, Identity & Secret Hardening": {
        "lead_team": "IAM & Cloud Security",
        "action": (
            "Rotate exposed API keys or tokens, revoke active sessions, and"
            " audit identity and third-party vendor access logs."
        ),
    },
    "Governance, Legal & Incident Escalation": {
        "lead_team": "Legal, Risk & Compliance",
        "action": (
            "Assess regulatory and statutory reporting obligations, coordinate"
            " external disclosures or law enforcement, and log formal risk"
            " escalation."
        ),
    },
}

FALLBACK_SAMPLES: List[Dict[str, str]] = [
    {
        "title": "Deepfake executive voice & video fraud attempt",
        "summary": (
            "Attackers used synthesized voice and video impersonation to request"
            " urgent wire approvals and bypass verification checks."
        ),
        "vector": "Deepfake impersonation / social engineering",
    },
    {
        "title": "Exposed AI agent API token in third-party integration",
        "summary": (
            "An integration token with elevated model and workspace permissions"
            " was leaked in a compromised vendor repository."
        ),
        "vector": "Credential & token exposure",
    },
    {
        "title": "Prompt injection leading to internal data exfiltration",
        "summary": (
            "Adversarial instructions hidden in external content caused an"
            " LLM-assisted tool to surface restricted internal context."
        ),
        "vector": "Prompt injection / data exposure",
    },
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def build_incident_text(title: str, summary: str, vector: str) -> str:
  """Combine non-empty incident fields consistently across training, eval, and app."""
  parts = [
      part.strip()
      for part in (title, summary, vector)
      if part and part.strip()
  ]
  return " | ".join(parts)


def get_device_index() -> int:
  """Return CUDA device 0 when available, else -1 for CPU."""
  return 0 if torch.cuda.is_available() else -1


@st.cache_resource(show_spinner="Loading Pipeline 1 model...")
def load_pipeline1() -> Tuple[Any, str, bool]:
  """Load fine-tuned Pipeline 1 model from Hugging Face Hub, local dir, or fallback."""
  device = get_device_index()

  try:
    clf = pipeline(
        task="text-classification",
        model=HF_P1_MODEL_ID,
        device=device,
    )
    return clf, HF_P1_MODEL_ID, True
  except Exception as exc:
    logging.warning(
        "Could not load Hugging Face model %s, checking local fallback: %s",
        HF_P1_MODEL_ID,
        exc,
    )

  resolved_dir = FINETUNED_P1_DIR.resolve()
  if resolved_dir.exists() and resolved_dir.is_dir():
    try:
      clf = pipeline(
          task="text-classification",
          model=str(resolved_dir),
          device=device,
      )
      return clf, "models/pipeline1_finetuned", True
    except Exception as exc:
      logging.warning(
          "Failed loading local fine-tuned P1 model (%s): %s",
          resolved_dir,
          exc,
      )

  clf = pipeline(
      task="zero-shot-classification",
      model=FALLBACK_P1_MODEL,
      device=device,
  )
  return clf, FALLBACK_P1_MODEL, False


@st.cache_resource(show_spinner="Loading Pipeline 2 zero-shot tagger...")
def load_pipeline2(model_id: str = DEFAULT_P2_MODEL) -> Any:
  """Load zero-shot classification pipeline for operational response tagging."""
  return pipeline(
      task="zero-shot-classification",
      model=model_id,
      device=get_device_index(),
  )


@st.cache_data(show_spinner="Loading sample incidents...")
def load_preset_incidents() -> List[Dict[str, str]]:
  """Load preset incidents from Hugging Face dataset with safe local fallback."""
  try:
    ds = load_dataset(DATASET_REPO, DATASET_CONFIG)[DATASET_SPLIT]
    presets: List[Dict[str, str]] = []
    for row in ds:
      if not isinstance(row, Mapping):
        continue
      title = str(row.get("title") or "").strip()
      summary = str(row.get("summary") or "").strip()
      vector = str(row.get("vector") or "").strip()
      if title or summary:
        presets.append({
            "title": title or "Untitled Incident",
            "summary": summary,
            "vector": vector,
        })
      if len(presets) >= 25:
        break
    if presets:
      return presets
  except Exception as exc:
    logging.info("Using fallback presets due to dataset load error: %s", exc)
  return FALLBACK_SAMPLES


def predict_pipeline1(
    clf: Any, is_finetuned: bool, text: str
) -> Dict[str, Any]:
  """Classify incident direction ('with-ai' vs. 'on-ai') with score details."""
  if is_finetuned:
    raw = clf(text, truncation=True, top_k=None)
    items = list(raw) if isinstance(raw, list) else []
    if items and isinstance(items[0], list):
      items = list(items[0])

    scores_map: Dict[str, float] = {}
    for entry in items:
      if isinstance(entry, Mapping) and "label" in entry and "score" in entry:
        scores_map[str(entry["label"])] = round(float(entry["score"]), 4)

    if not scores_map:
      raise RuntimeError("Fine-tuned Pipeline 1 returned empty scores.")

    best_label = max(scores_map, key=lambda k: scores_map[k])
    return {
        "direction": best_label,
        "confidence": scores_map[best_label],
        "scores": scores_map,
    }

  raw_zs = clf(
      text,
      candidate_labels=P1_CANDIDATE_LABELS,
      hypothesis_template=P1_HYPOTHESIS_TEMPLATE,
      truncation=True,
  )
  if not isinstance(raw_zs, Mapping):
    raise RuntimeError("Fallback zero-shot Pipeline 1 returned unexpected format.")
  labels = list(raw_zs.get("labels", []))
  scores = list(raw_zs.get("scores", []))
  scores_map = {
      str(lbl): round(float(scr), 4) for lbl, scr in zip(labels, scores)
  }
  best_label = str(labels[0]) if labels else "unknown"
  best_score = round(float(scores[0]), 4) if scores else 0.0
  return {
      "direction": best_label,
      "confidence": best_score,
      "scores": scores_map,
  }


def predict_pipeline2(
    clf: Any, text: str, review_threshold: float
) -> Dict[str, Any]:
  """Tag operational response domain, attach playbook, and apply review threshold."""
  desc_to_label: Dict[str, str] = {
      desc: label for label, desc in RESPONSE_DOMAINS.items()
  }
  candidate_descriptions = list(desc_to_label.keys())

  raw = clf(
      text,
      candidate_labels=candidate_descriptions,
      hypothesis_template=P2_HYPOTHESIS_TEMPLATE,
      truncation=True,
  )
  if not isinstance(raw, Mapping):
    raise RuntimeError("Pipeline 2 returned unexpected output format.")

  labels = list(raw.get("labels", []))
  scores = list(raw.get("scores", []))
  if not labels or not scores:
    raise RuntimeError("Pipeline 2 returned no candidate label scores.")

  top_scores_map: Dict[str, float] = {}
  for desc, scr in zip(labels, scores):
    canonical = desc_to_label.get(str(desc), str(desc))
    top_scores_map[canonical] = round(float(scr), 4)

  best_label = desc_to_label.get(str(labels[0]), str(labels[0]))
  best_score = round(float(scores[0]), 4)
  needs_review = best_score < review_threshold
  playbook = RESPONSE_PLAYBOOK.get(
      best_label,
      {
          "lead_team": "Security Operations & Risk",
          "action": (
              "Review manually and assign to the appropriate response owner."
          ),
      },
  )

  return {
      "domain": best_label,
      "confidence": best_score,
      "needs_manual_review": needs_review,
      "lead_team": playbook["lead_team"],
      "action": playbook["action"],
      "scores": top_scores_map,
  }


def render_benchmarks_tab() -> None:
  """Display saved Pipeline 1 benchmark metrics if available."""
  st.subheader("Pipeline 1 Model Benchmark Summary")
  st.caption(
      "Evaluated on the held-out test split of `karlabouzeid/ai-security-incidents`"
      " (`incidents` config, `direction` target)."
  )
  if P1_COMPARISON_CSV.exists():
    try:
      bench_df = pd.read_csv(P1_COMPARISON_CSV)
      st.dataframe(bench_df, use_container_width=True, hide_index=True)
    except Exception as exc:
      st.warning(f"Could not read {P1_COMPARISON_CSV}: {exc}")
  else:
    st.info(
        "Run `compare_p1.py` to generate `results/pipeline1_model_comparison.csv`"
        " and view full comparison metrics here."
    )


def main() -> None:
  st.set_page_config(
      page_title=APP_TITLE,
      page_icon="🛡️",
      layout="wide",
  )

  st.title(APP_TITLE)
  st.write(
      "Two-pipeline security incident triage for enterprise risk and SOC"
      " workflows: **Pipeline 1** classifies incident direction (`with-ai` vs."
      " `on-ai`), and **Pipeline 2** maps zero-shot operational response"
      " domains, playbooks, and human-review flags."
  )

  with st.sidebar:
    st.header("Triage Controls")
    org_name = st.text_input(
        "Organization Context",
        value="iHerb — Enterprise Security & Risk Team",
    )
    review_threshold = st.slider(
        "Pipeline 2 Manual Review Threshold",
        min_value=0.25,
        max_value=0.80,
        value=DEFAULT_REVIEW_THRESHOLD,
        step=0.05,
        help=(
            "Zero-shot NLI scores across 4 domains sit lower than fine-tuned"
            " binary scores; incidents below this threshold are flagged for"
            " analyst review."
        ),
    )

    st.divider()
    st.subheader("Preset Incident Selector")
    presets = load_preset_incidents()
    preset_titles = [
        f"{idx + 1}. {item['title'][:65]}" for idx, item in enumerate(presets)
    ]
    selected_idx = st.selectbox(
        "Load a sample incident",
        options=range(len(presets)),
        format_func=lambda i: preset_titles[i],
    )
    load_clicked = st.button("Apply Preset to Form", use_container_width=True)

  if "title_input" not in st.session_state or load_clicked:
    chosen = presets[selected_idx]
    st.session_state["title_input"] = chosen["title"]
    st.session_state["summary_input"] = chosen["summary"]
    st.session_state["vector_input"] = chosen["vector"]

  tab_triage, tab_benchmarks = st.tabs(["Incident Triage", "Model Benchmarks"])

  with tab_triage:
    col_input, col_output = st.columns([1.0, 1.25], gap="large")

    with col_input:
      st.subheader("Incident Details")
      title_val = st.text_input("Incident Title", key="title_input")
      summary_val = st.text_area(
          "Incident Summary",
          key="summary_input",
          height=140,
      )
      vector_val = st.text_input(
          "Attack / Threat Vector (Optional)",
          key="vector_input",
      )
      run_btn = st.button(
          "Run Two-Pipeline Triage",
          type="primary",
          use_container_width=True,
      )

    with col_output:
      st.subheader(f"Triage Assessment — {org_name}")
      combined_text = build_incident_text(title_val, summary_val, vector_val)

      if not combined_text:
        st.info(
            "Enter an incident title or summary (or apply a preset from the"
            " sidebar) and click **Run Two-Pipeline Triage**."
        )
      elif run_btn or "last_triage_result" in st.session_state:
        if run_btn:
          try:
            p1_clf, p1_name, p1_is_ft = load_pipeline1()
            p2_clf = load_pipeline2(DEFAULT_P2_MODEL)

            p1_res = predict_pipeline1(p1_clf, p1_is_ft, combined_text)
            p2_res = predict_pipeline2(p2_clf, combined_text, review_threshold)

            st.session_state["last_triage_result"] = {
                "p1_name": p1_name,
                "p2_name": DEFAULT_P2_MODEL,
                "p1": p1_res,
                "p2": p2_res,
                "threshold": review_threshold,
            }
          except Exception as exc:
            logging.error("Triage execution failed: %s", exc)
            st.error(f"Could not complete triage run: {exc}")
            return

        payload = st.session_state.get("last_triage_result")
        if payload:
          p1_res = payload["p1"]
          p2_res = payload["p2"]
          active_thresh = float(payload.get("threshold", review_threshold))
          p2_conf = float(p2_res["confidence"])
          needs_rev = bool(p2_res["needs_manual_review"])

          # Top row: concise metrics that never truncate
          top_c1, top_c2 = st.columns(2)
          top_c1.metric(
              label="Pipeline 1 Direction",
              value=str(p1_res["direction"]),
              delta=f"Confidence: {float(p1_res['confidence']):.4f}",
          )
          top_c2.metric(
              label=f"Analyst Review Gate (< {active_thresh:.2f})",
              value="Review Required" if needs_rev else "Auto-Routed",
              delta=f"P2 Confidence: {p2_conf:.4f}",
              delta_color="inverse" if needs_rev else "normal",
          )

          # Full-width card for Pipeline 2 Response Domain so long labels wrap cleanly
          badge_color = "#f59e0b" if needs_rev else "#22c55e"
          badge_text = (
              f"Below {active_thresh:.2f} — Manual Review Flagged"
              if needs_rev
              else f"At/Above {active_thresh:.2f} — Auto-Route Candidate"
          )
          st.markdown(
              f"""
              <div style="
                  background-color: #181c24;
                  border: 1px solid #2e3545;
                  border-left: 4px solid {badge_color};
                  border-radius: 8px;
                  padding: 12px 16px;
                  margin: 8px 0 12px 0;
              ">
                  <div style="font-size: 0.80rem; color: #9ca3af; margin-bottom: 4px;">
                      Pipeline 2 Response Domain (Zero-Shot NLI)
                  </div>
                  <div style="font-size: 1.20rem; font-weight: 700; color: #f9fafb; word-wrap: break-word;">
                      {p2_res['domain']}
                  </div>
                  <div style="font-size: 0.88rem; color: #d1d5db; margin-top: 6px;">
                      <strong>Confidence:</strong> {p2_conf:.4f}  | 
                      <span style="color: {badge_color};"><strong>{badge_text}</strong></span>
                  </div>
              </div>
              """,
              unsafe_allow_html=True,
          )

          st.caption(
              f"**Active Models** — Pipeline 1: `{payload['p1_name']}` | "
              f"Pipeline 2: `{payload.get('p2_name', DEFAULT_P2_MODEL)}`"
          )

          if needs_rev:
            st.warning(
                f"Flagged for **Manual Review** because Pipeline 2 zero-shot"
                f" confidence (`{p2_conf:.4f}`) is below `{active_thresh:.2f}`."
            )
          else:
            st.success(
                f"Confidence (`{p2_conf:.4f}`) meets or exceeds"
                f" `{active_thresh:.2f}`; suggested routing is ready for"
                " verification."
            )

          st.markdown("**Recommended Playbook**")
          st.write(f"- **Lead Function:** {p2_res['lead_team']}")
          st.write(f"- **Suggested Action:** {p2_res['action']}")

          with st.expander("Pipeline Score Breakdown"):
            st.write("**Pipeline 1 Class Scores:**", p1_res["scores"])
            st.write(
                "**Pipeline 2 Response Domain Scores:**",
                p2_res["scores"],
            )

  with tab_benchmarks:
    render_benchmarks_tab()


if __name__ == "__main__":
  main()
