"""CSV and formatted PDF Inspection Report Generator (Paper Section 3.5 & 5.4).

Uses `fpdf2` when installed for rich styled PDF tables, and includes a pure-Python
PDF 1.4 fallback generator so PDF exports succeed even in zero-dependency environments.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any, Dict, List

try:
    from fpdf import FPDF  # type: ignore
except ImportError:  # pragma: no cover
    FPDF = None  # type: ignore


def _escape_pdf_text(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class ReportGenerator:
    """Exports batch or single inspection outputs into CSV and PDF reports."""

    CSV_HEADERS = [
        "filename",
        "product_category",
        "defect_count",
        "primary_defect",
        "total_area_percent",
        "severity",
        "recommended_action",
        "confidence",
        "preprocessing_ms",
        "yolo_ms",
        "fusion_ms",
        "vlm_ms",
        "total_ms",
        "post_check_applied",
        "sop_compliance_verdict",
        "description",
    ]

    def generate_csv(self, records: List[Dict[str, Any]]) -> str:
        """Serialize inspection result records to RFC-4180 CSV text."""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=self.CSV_HEADERS)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in self.CSV_HEADERS})
        return buf.getvalue()

    def generate_pdf(self, records: List[Dict[str, Any]], title: str = "Industrial Defect Inspection Report") -> bytes:
        """Render a formatted PDF quality assurance inspection report."""
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if FPDF is not None:
            return self._generate_fpdf(records, title, timestamp)
        return self._generate_minimal_pdf(records, title, timestamp)

    def _generate_fpdf(self, records: List[Dict[str, Any]], title: str, timestamp: str) -> bytes:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=14)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 10, title, ln=True)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(90, 100, 115)
        pdf.cell(0, 6, f"Generated: {timestamp} | Total Units Inspected: {len(records)}", ln=True)
        pdf.ln(4)

        pdf.set_text_color(15, 23, 42)
        for idx, rec in enumerate(records, start=1):
            pdf.set_font("Helvetica", "B", 10)
            post_chk = " [Post-Check]" if rec.get("post_check_applied") else ""
            pdf.cell(
                0,
                7,
                f"{idx}. {rec.get('filename', 'unknown')}  |  Severity: {rec.get('severity', 'none')}{post_chk}  |  Action: {rec.get('recommended_action', 'pass')}",
                ln=True,
            )
            pdf.set_font("Helvetica", "", 9)
            pdf.multi_cell(
                0,
                5,
                f"Category: {rec.get('product_category', '')} | Primary Defect: {rec.get('primary_defect', 'none')} | "
                f"Defects: {rec.get('defect_count', 0)} | Confidence: {rec.get('confidence', 0)} | "
                f"Latency: {rec.get('total_ms', 0)} ms (Pre: {rec.get('preprocessing_ms', 0)} / YOLO: {rec.get('yolo_ms', 0)} / Fus: {rec.get('fusion_ms', 0)} / VLM: {rec.get('vlm_ms', 0)})\n"
                f"Verdict: {rec.get('sop_compliance_verdict', '')}\n"
                f"Summary: {rec.get('description', '')}",
            )
            pdf.ln(2)

        return bytes(pdf.output(dest="S"))

    def _generate_minimal_pdf(self, records: List[Dict[str, Any]], title: str, timestamp: str) -> bytes:
        """Pure-Python minimal valid PDF 1.4 builder (no external packages required)."""
        lines: List[str] = [
            title,
            f"Generated: {timestamp} | Total Units Inspected: {len(records)}",
            "-" * 78,
        ]
        for idx, rec in enumerate(records[:22], start=1):
            lines.append(
                f"{idx}. {rec.get('filename', 'unit')} | Defect: {rec.get('primary_defect', 'none')} | "
                f"Severity: {rec.get('severity', 'none')} | Action: {rec.get('recommended_action', 'pass')}"
            )
            desc = str(rec.get("description", ""))[:92]
            lines.append(f"   {desc}")

        content_ops = ["BT", "/F1 10 Tf", "40 760 Td", "14 TL"]
        for line in lines:
            content_ops.append(f"({_escape_pdf_text(line)}) Tj T*")
        content_ops.append("ET")
        stream_data = "\n".join(content_ops).encode("latin-1", errors="replace")

        objects = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
            f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream\nendobj\n",
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        ]

        out = io.BytesIO()
        out.write(b"%PDF-1.4\n")
        offsets = [0]
        for obj in objects:
            offsets.append(out.tell())
            out.write(obj)
        xref_pos = out.tell()
        out.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.write(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.write(f"{off:010d} 00000 n \n".encode("ascii"))
        out.write(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        return out.getvalue()
