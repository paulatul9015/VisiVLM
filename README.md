# Multi-Modal Vision-Language Architecture for Automated Industrial Defect Inspection

**Authors:** Atul Pal, Sparsh Mavi, and Tushar Malhotra (Guide)  
**Affiliation:** School of Computer Science & Engineering, Galgotias University, Greater Noida, Uttar Pradesh, India

An end-to-end, reproducible implementation of the five-stage **Detect-then-Explain** quality inspection architecture combining **Single-Stage YOLO Defect Detection**, **Geometric Descriptor & Rule Base `R` Fusion**, **Vision-Language Model (VLM) MES JSON Reasoning**, **Deterministic Severity Post-Check**, and **Paper Section 5 Quantitative Benchmarking (Tables 5.1–5.4)**.

## Five-Stage System Architecture (Paper Section 3)

```text
Input Image I + Product Category + Operator Query + Confidence Threshold T
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 1 · Image Acquisition & Preprocessing              │  core/detector.py
│    • Standardized framing & preprocessing timing (ms)    │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 2 · Single-Stage Visual Detector (YOLOv8)          │  core/detector.py
│    • Outputs D = {(b_i, c_i, s_i)} filtered by s_i >= T  │
│    • Algorithm Step 3 Early-Exit: If D is empty ->       │
│      return { severity: "none", action: "pass", 0ms VLM }│
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 3 · Geometric Descriptors & Rule Base R Fusion     │  core/fusion.py + configs/inspection_rules.yaml
│    • Relative area %, aspect ratio, 3x3 spatial position │
│    • Cropped ROI regions + full image context            │
│    • Matched SOP rules from Rule Base R (toggleable)     │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 4 · VLM Reasoning -> Strict 4-Field MES JSON       │  core/vlm_engine.py
│    • { description, severity, recommended_action,        │
│        rationale }                                       │
│    • severity ∈ {minor, major, critical}                 │
│    • recommended_action ∈ {pass, rework, reject, escalate}│
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│ Stage 5 · Deterministic Severity Post-Check              │  core/vlm_engine.py
│    • Enforces severity >= "critical" whenever any        │
│      detected class has `always_critical: true` in R     │
└──────────────────────────────────────────────────────────┘
```

## Paper Section 5 Evaluation Suite (`core/evaluator.py`)

Directly populates all four experimental tables from Section 5 of the paper:
- **Table 5.1 (Detection Performance):** `Detector only` vs. `Proposed pipeline` — Precision, Recall, F1, `mAP@0.5`, and COCO `mAP@0.5:0.95`.
- **Table 5.2 (Explanation Quality):** `Zero-shot VLM`, `Proposed, no rule base`, and `Proposed, full` — Correctness (1–5), Completeness (1–5), Usefulness (1–5), **Factual consistency (%)**, plus ROUGE-L, BLEU-4, and Semantic Similarity.
- **Table 5.3 (Severity & Action Agreement):** `Proposed, no rule base` vs. `Proposed, full` — Severity accuracy (%), **Cohen's κ**, and Action accuracy (%).
- **Table 5.4 (Inference Time):** Stage-wise latency (`Preprocessing`, `Detection`, `Fusion and retrieval`, `VLM generation`, `Total` in ms) and throughput (**FPS**).
- **Section 5.5 Ablation Controls:** Live confidence threshold `T` slider and `Use Rule Base R` toggle, plus one-click LaTeX export for Tables 5.1–5.4.

## Project Structure

```text
├── app/
│   ├── main.py                  # FastAPI routes (/inspect, /inspect/batch, /evaluate, /rules, /report/*)
│   ├── schemas.py               # Pydantic schemas including MesJsonSchema & geometric descriptors
│   └── services.py              # Five-stage pipeline orchestrator
├── core/
│   ├── detector.py              # YOLOv8 wrapper + geometric descriptors + threshold T filtering
│   ├── fusion.py                # Multimodal visual + Rule Base R + ablation toggle fusion engine
│   ├── vlm_engine.py            # Step 3 early-exit, strict 4-field MES JSON, Section 3.6 post-check
│   ├── evaluator.py             # Section 5.1–5.4 benchmark evaluator (mAP@0.5:0.95, κ, FPS, factual %)
│   └── report_generator.py      # CSV and formatted PDF inspection report generator
├── configs/
│   └── inspection_rules.yaml    # Rule Base R (NEU-DET metal surface, PCB IPC-A-610, VisA containers)
├── scripts/
│   ├── generate_sample_data.py  # Generates 10 synthetic industrial specimens + ground_truth.json
│   └── train_yolo.py            # Fine-tuning CLI for NEU-DET, VisA, MVTec AD, and synthetic datasets
├── ui/
│   └── dashboard.py             # 4-tab Streamlit interactive ML workstation
├── tests/
│   └── test_pipeline.py         # Unit tests covering early-exit, post-check, κ, and Section 5 tables
├── data/samples/                # Populated synthetic industrial specimens + YOLO labels
├── requirements.txt
└── .env.example
```

## Quickstart (Local Python Setup)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 1. Generate synthetic test set aligned with Section 3.5 severity/action vocabularies
python3 scripts/generate_sample_data.py

# 2. Verify all unit tests
python3 -m unittest discover -s tests -v

# 3. Launch FastAPI backend & Streamlit workstation
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
streamlit run ui/dashboard.py --server.port 8501
```

## Fine-Tuning YOLOv8 on Paper Datasets (Section 4.1)

```bash
# NEU-DET Steel Surface Defects (6 classes: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches)
python3 scripts/train_yolo.py --dataset neu-det --data-dir ./datasets/NEU-DET --epochs 80 --batch 16

# VisA Multi-Object Visual Anomaly Dataset
python3 scripts/train_yolo.py --dataset visa --data-dir ./datasets/VisA --epochs 100 --batch 16

# MVTec AD Converted Bounding-Box Dataset
python3 scripts/train_yolo.py --dataset mvtec --data-dir ./datasets/MVTec-AD --epochs 100 --batch 16
```
