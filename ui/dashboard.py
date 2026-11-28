"""Streamlit Multi-Page Dashboard for Multi-Modal Industrial Defect Inspection.

Paper: "Multi-Modal Vision-Language Architecture for Automated Industrial Defect Inspection"
Authors: Atul Pal, Sparsh Mavi, Tushar Malhotra (Guide) — School of CSE, Galgotias University.

Launch locally via:
    streamlit run ui/dashboard.py --server.port 8501
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services import InspectionService

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="VisiLang QA — Industrial Defect Inspection",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_local_service() -> InspectionService:
    return InspectionService()


def check_api_online() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def run_inspect_request(
    image_bytes: bytes,
    filename: str,
    category: str,
    query: str,
    vlm_mode: str,
    conf_threshold: float,
    use_rule_base: bool,
    use_api: bool,
) -> Dict[str, Any]:
    if use_api:
        files = {"file": (filename, image_bytes, "image/png")}
        data = {
            "product_category": category,
            "operator_query": query,
            "vlm_mode": vlm_mode,
            "conf_threshold": str(conf_threshold),
            "use_rule_base": "true" if use_rule_base else "false",
        }
        resp = requests.post(f"{API_BASE_URL}/inspect", files=files, data=data, timeout=60)
        resp.raise_for_status()
        return resp.json()
    return get_local_service().inspect_single(
        image_bytes=image_bytes,
        filename=filename,
        product_category=category,
        operator_query=query,
        vlm_mode=vlm_mode,
        conf_threshold=conf_threshold,
        use_rule_base=use_rule_base,
    )


def main() -> None:
    st.title("Multi-Modal Vision-Language Architecture for Automated Industrial Defect Inspection")
    st.caption(
        "Atul Pal · Sparsh Mavi · Tushar Malhotra (Guide) — School of CSE, Galgotias University | "
        "5-Stage Detect-then-Explain Pipeline (YOLO · Geometric Fusion · Rule Base R · VLM · Deterministic Post-Check)"
    )

    api_online = check_api_online()
    svc = get_local_service()

    with st.sidebar:
        st.header("Pipeline & Ablation Controls")
        vlm_mode = st.selectbox(
            "VLM Inference Backend",
            options=["demo", "gemini", "openai", "local"],
            index=0,
            help="Use 'demo' for reproducible offline mode, 'gemini' for Gemini Vision API, or 'local' for Qwen2.5-VL/LLaVA 4-bit.",
        )
        category = st.selectbox(
            "Product Category (Rule Base R)",
            options=["metal_surface", "pcb_assembly", "textile_bottle"],
            format_func=lambda c: {
                "metal_surface": "Metal Surface & Castings (NEU-DET)",
                "pcb_assembly": "PCB Electronic Assembly (IPC-A-610)",
                "textile_bottle": "VisA / Textile & Containers",
            }[c],
        )
        conf_threshold = st.slider(
            "Detector Confidence Threshold (T)",
            min_value=0.10,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Section 3.7 Step 2 & Section 5.5 ablation parameter T.",
        )
        use_rule_base = st.toggle(
            "Use Rule Base R & Post-Check",
            value=True,
            help="Disable to run the 'Proposed, no rule base' ablation (Section 5.5).",
        )
        use_api = st.toggle(
            "Route through FastAPI Backend",
            value=api_online,
            disabled=not api_online,
        )
        st.divider()
        st.markdown(f"**Backend Mode:** `{'FastAPI (' + API_BASE_URL + ')' if use_api else 'In-Process Python Service'}`")

    tab_live, tab_batch, tab_eval, tab_rules = st.tabs(
        [
            "Live Inspection",
            "Batch Inspection & Export",
            "Evaluation & Paper Section 5 Tables",
            "Rule Base R Editor",
        ]
    )

    with tab_live:
        samples = svc.list_samples()
        source_mode = st.radio(
            "Input Source",
            options=["Select Sample Image", "Upload Image", "Webcam Capture"],
            horizontal=True,
        )

        image_bytes: bytes | None = None
        filename = "sample.png"
        default_query = "Is this defect acceptable under current production SOP tolerances?"

        if source_mode == "Select Sample Image" and samples:
            selected = st.selectbox(
                "Sample Industrial Specimen",
                options=samples,
                format_func=lambda s: f"{s['filename']} — {s['title']}",
            )
            filename = selected["filename"]
            image_bytes = (svc.samples_dir / filename).read_bytes()
            default_query = selected.get("sample_query", default_query)
            category = selected.get("category", category)
        elif source_mode == "Upload Image":
            uploaded = st.file_uploader("Upload industrial part image (PNG/JPG)", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                filename = uploaded.name
                image_bytes = uploaded.read()
        else:
            cam = st.camera_input("Capture inspection frame from optical camera")
            if cam is not None:
                filename = "webcam_capture.png"
                image_bytes = cam.read()

        operator_query = st.text_input("Operator Inspection Query (optional)", value=default_query)

        if st.button("Run 5-Stage Inspection Pipeline", type="primary", disabled=image_bytes is None):
            assert image_bytes is not None
            with st.spinner("Running Preprocessing -> YOLO -> Fusion & Retrieval -> VLM -> Post-Check..."):
                result = run_inspect_request(
                    image_bytes=image_bytes,
                    filename=filename,
                    category=category,
                    query=operator_query,
                    vlm_mode=vlm_mode,
                    conf_threshold=conf_threshold,
                    use_rule_base=use_rule_base,
                    use_api=use_api,
                )
            st.session_state["last_inspection"] = (image_bytes, result)

        if "last_inspection" in st.session_state:
            orig_bytes, res = st.session_state["last_inspection"]
            det = res["detection"]
            rep = res["report"]

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Original Inspection Frame")
                st.image(orig_bytes, use_container_width=True)
            with c2:
                st.subheader("Localized Overlay (Detector D)")
                ann_b64 = det.get("annotated_image_base64")
                if ann_b64:
                    st.image(base64.b64decode(ann_b64), use_container_width=True)
                else:
                    st.image(orig_bytes, use_container_width=True)

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Severity", rep["severity"])
            m2.metric("Recommended Action", rep["recommended_action"])
            m3.metric("Confidence", f"{rep['confidence'] * 100:.1f}%")
            m4.metric("Total Latency", f"{res['total_latency_ms']:.1f} ms")

            if rep.get("early_exit_no_defect"):
                st.info("Algorithm Step 3 Early-Exit: Detector output D is empty above threshold T; VLM generation skipped (0.0 ms).")
            if rep.get("post_check_applied") and rep.get("post_check_note"):
                st.warning(f"Section 3.6 Deterministic Post-Check: {rep['post_check_note']}")

            st.markdown(f"**SOP Verdict:** {rep['sop_compliance_verdict']}")
            st.markdown(f"**Description:** {rep['description']}")
            st.markdown(f"**Rationale (Section 3.5):** {rep['rationale']}")
            st.markdown(f"**Operator Query Answer:** {rep['query_answer']}")

            with st.expander("Section 3.5 Strict 4-Field MES JSON Output"):
                st.json(res["mes_json"])
            with st.expander("Inspect Multimodal Fusion Prompt & Geometric Descriptors"):
                st.json(res["fusion_context"]["detection_summary_json"])
                st.code(res["fusion_context"]["user_prompt"], language="text")

    with tab_batch:
        st.subheader("Batch Quality Inspection Pipeline")
        uploaded_files = st.file_uploader(
            "Upload multiple industrial images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        run_samples = st.button("Run Batch on All Generated Samples")

        if st.button("Run Batch on Uploaded Files", type="primary", disabled=not uploaded_files) or run_samples:
            rows: List[Dict[str, Any]] = []
            if run_samples:
                for item in svc.list_samples():
                    raw = (svc.samples_dir / item["filename"]).read_bytes()
                    res = svc.inspect_single(
                        image_bytes=raw,
                        filename=item["filename"],
                        product_category=item["category"],
                        operator_query=item.get("sample_query"),
                        vlm_mode=vlm_mode,
                        conf_threshold=conf_threshold,
                        use_rule_base=use_rule_base,
                    )
                    rows.append(svc.summarize_for_export(res))
            else:
                for f in uploaded_files or []:
                    res = svc.inspect_single(
                        image_bytes=f.read(),
                        filename=f.name,
                        product_category=category,
                        vlm_mode=vlm_mode,
                        conf_threshold=conf_threshold,
                        use_rule_base=use_rule_base,
                    )
                    rows.append(svc.summarize_for_export(res))
            st.session_state["batch_rows"] = rows

        if st.session_state.get("batch_rows"):
            rows = st.session_state["batch_rows"]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)

            col_csv, col_pdf = st.columns(2)
            with col_csv:
                csv_data = svc.reporter.generate_csv(rows)
                st.download_button(
                    "Download CSV Report",
                    data=csv_data,
                    file_name="industrial_inspection_batch.csv",
                    mime="text/csv",
                )
            with col_pdf:
                pdf_bytes = svc.reporter.generate_pdf(rows)
                st.download_button(
                    "Download PDF Report",
                    data=pdf_bytes,
                    file_name="industrial_inspection_report.pdf",
                    mime="application/pdf",
                )

    with tab_eval:
        st.subheader("Paper Section 5 Quantitative Benchmark Suite")
        col_iou, col_conf = st.columns(2)
        with col_iou:
            iou_thr = st.slider("IoU Threshold", min_value=0.30, max_value=0.85, value=0.50, step=0.05)
        with col_conf:
            eval_conf = st.slider("Confidence Threshold T", min_value=0.10, max_value=0.95, value=0.25, step=0.05)
        if st.button("Run Section 5 Benchmark Suite", type="primary"):
            summary = svc.evaluator.run_benchmark(iou_threshold=iou_thr, conf_threshold=eval_conf).to_dict()
            st.session_state["eval_summary"] = summary

        if "eval_summary" in st.session_state:
            ev = st.session_state["eval_summary"]
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("mAP@0.5", f"{ev['map_50'] * 100:.1f}%")
            k2.metric("mAP@0.5:0.95", f"{ev['map_50_95'] * 100:.1f}%")
            k3.metric("Factual Consistency", f"{ev['factual_consistency_pct']:.1f}%")
            k4.metric("Severity Acc.", f"{ev['severity_accuracy_pct']:.1f}%")
            k5.metric("Cohen's κ", f"{ev['cohens_kappa']:.3f}")
            k6.metric("Throughput", f"{ev['fps']:.1f} FPS")

            st.subheader("Table 5.1 — Detection Performance")
            st.dataframe(pd.DataFrame(ev["table_5_1_detection"]), use_container_width=True)

            st.subheader("Table 5.2 — Explanation Quality & Factual Consistency")
            st.dataframe(pd.DataFrame(ev["table_5_2_explanation"]), use_container_width=True)

            st.subheader("Table 5.3 — Severity & Action Agreement")
            st.dataframe(pd.DataFrame(ev["table_5_3_agreement"]), use_container_width=True)

            st.subheader("Table 5.4 — Five-Stage Inference Time Breakdown (ms)")
            lat_df = pd.DataFrame(
                [
                    {"Stage": "Preprocessing", "Time (ms)": ev["avg_preprocessing_ms"]},
                    {"Stage": "Detection", "Time (ms)": ev["avg_yolo_ms"]},
                    {"Stage": "Fusion and retrieval", "Time (ms)": ev["avg_fusion_ms"]},
                    {"Stage": "VLM generation", "Time (ms)": ev["avg_vlm_ms"]},
                    {"Stage": "Total", "Time (ms)": ev["avg_total_ms"]},
                ]
            )
            st.dataframe(lat_df, use_container_width=True)

            st.subheader("Confusion Matrix")
            cm_df = pd.DataFrame(ev["confusion_matrix"], index=ev["classes"], columns=ev["classes"])
            st.dataframe(cm_df, use_container_width=True)

            st.download_button(
                "Export Section 5 Benchmark JSON",
                data=json.dumps(ev, indent=2),
                file_name="paper_section5_benchmark_results.json",
                mime="application/json",
            )

    with tab_rules:
        st.subheader("Live Rule Base R (`configs/inspection_rules.yaml`)")
        current_yaml = svc.get_rules_yaml()
        edited_yaml = st.text_area("Edit YAML Configuration", value=current_yaml, height=440)
        if st.button("Save Rule Base R", type="primary"):
            try:
                svc.update_rules_yaml(edited_yaml)
                st.success("Saved `configs/inspection_rules.yaml` successfully.")
            except Exception as exc:
                st.error(f"YAML validation error: {exc}")


if __name__ == "__main__":
    main()
