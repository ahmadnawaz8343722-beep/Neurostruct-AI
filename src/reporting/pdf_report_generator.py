"""
AI-Driven Engineering PDF Report Synthesizer (ReportLab).

Compiles:
- Executive Structural Health Summary & Compliance Badge
- CV/CNN Crack Segmentation Overlay & Grad-CAM Explainability Heatmap
- Quantitative Crack Metrology Table (mm-width, length, area, orientation)
- FFT Vibration Spectrum Plot & RUL / SHAP Prognostics Table
- Grounded ACI 224R-01 & ACI 562-19 Remediation Plan with Strict Citations
"""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
)


def _save_fft_plot(fft_payload: Dict[str, Any], out_path: Path) -> Path:
    freqs = fft_payload.get("frequencies_hz", [])
    mags = fft_payload.get("magnitudes", [])

    fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.plot(freqs, mags, color="#22d3ee", linewidth=1.8, label="Vertical Accel FFT")
    ax.fill_between(freqs, mags, color="#22d3ee", alpha=0.18)
    ax.set_title("Modal Vibration Frequency Spectrum (FFT)", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)", color="#94a3b8", fontsize=8)
    ax.set_ylabel("Magnitude (g)", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def generate_engineering_pdf(
    analysis_result: Dict[str, Any],
    output_dir: str | Path,
    structure_name: str = "Reinforced Concrete Bridge Pier #B-04",
) -> str:
    """Generate a multi-section publication-grade engineering PDF report."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_id = uuid.uuid4().hex[:8].upper()
    pdf_path = out_dir / f"NeuroStruct_Report_{report_id}.pdf"

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NS_Title",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "NS_Subtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "NS_H2",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#0e7490"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "NS_Body",
        parent=styles["Normal"],
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )

    metrology = analysis_result["cv_metrology"]
    overlays = analysis_result["overlays"]
    prog = analysis_result["ml_prognostics"]
    dl = analysis_result["dl_anomaly"]
    rag = analysis_result["aci_compliance"]
    fft_payload = analysis_result.get("fft_spectrum", {})

    elements = []
    elements.append(Paragraph("NEUROSTRUCT-AI: STRUCTURAL HEALTH & ACI COMPLIANCE REPORT", title_style))
    elements.append(
        Paragraph(
            f"Asset: <b>{structure_name}</b> &nbsp;|&nbsp; Report ID: <b>NS-{report_id}</b> &nbsp;|&nbsp; "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            subtitle_style,
        )
    )

    # 1. Executive Summary Banner Table
    status_color = colors.HexColor("#dc2626") if rag["exceeds_aci_limit"] else colors.HexColor("#059669")
    exec_data = [
        ["ACI Compliance Status", "Predicted RUL", "Severity Class", "Stiffness Loss"],
        [
            rag["compliance_status"],
            f"{prog['predicted_rul_days']:.1f} days",
            prog["severity_label"],
            f"{dl['estimated_stiffness_loss_pct']:.1f}%",
        ],
    ]
    exec_table = Table(exec_data, colWidths=[2.35 * inch, 1.45 * inch, 1.75 * inch, 1.35 * inch])
    exec_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f8fafc")),
            ("TEXTCOLOR", (0, 1), (0, 1), status_color),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#cbd5e1")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    elements.append(exec_table)
    elements.append(Spacer(1, 10))

    # 2. Visual CV/CNN Inspection & Grad-CAM
    elements.append(Paragraph("1. Computer Vision Crack Segmentation & Grad-CAM Explainability", h2_style))
    img_cells = []
    img_labels = []
    for label, key in [
        ("Original Concrete Surface", "original_path"),
        ("Attention U-Net Neon Mask", "segmentation_overlay_path"),
        ("Grad-CAM Saliency Map", "gradcam_overlay_path"),
    ]:
        p = Path(overlays[key])
        if p.exists():
            img_cells.append(RLImage(str(p), width=2.15 * inch, height=2.15 * inch))
            img_labels.append(label)
    if img_cells:
        img_tbl = Table([img_cells, img_labels], colWidths=[2.3 * inch] * len(img_cells))
        img_tbl.setStyle(
            TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTSIZE", (0, 1), (-1, 1), 8),
                ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#475569")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        elements.append(img_tbl)
    elements.append(Spacer(1, 8))

    # 3. Quantitative Crack Metrology Table
    elements.append(Paragraph("2. Optical Crack Metrology & Pinhole Calibration", h2_style))
    met_data = [
        ["Metric", "Measured Value", "ACI 224R-01 Limit", "Notes"],
        ["Max Crack Width", f"{metrology['max_crack_width_mm']:.3f} mm", f"{rag['aci_tolerable_limit_mm']:.2f} mm", rag["exposure_condition"]],
        ["Mean Crack Width", f"{metrology['mean_crack_width_mm']:.3f} mm", "—", "Skeleton EDT average"],
        ["Total Crack Length", f"{metrology['crack_length_mm']:.2f} mm", "—", f"Scale: {metrology['mm_per_pixel']} mm/px"],
        ["Crack Area / Density", f"{metrology['crack_area_mm2']:.2f} mm² ({metrology['crack_density']*100:.2f}%)", "—", metrology["dominant_orientation"]],
    ]
    met_tbl = Table(met_data, colWidths=[1.6 * inch, 1.55 * inch, 1.35 * inch, 2.4 * inch])
    met_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    elements.append(met_tbl)
    elements.append(Spacer(1, 8))

    # 4. Vibration FFT & ML/DL Prognostics
    elements.append(Paragraph("3. Vibration Modal Spectrum & Predictive Fatigue Prognostics", h2_style))
    if fft_payload.get("frequencies_hz"):
        fft_img_path = out_dir / f"fft_{report_id}.png"
        _save_fft_plot(fft_payload, fft_img_path)
        elements.append(RLImage(str(fft_img_path), width=6.6 * inch, height=2.3 * inch))
        elements.append(Spacer(1, 6))

    shap_drivers = prog.get("shap_top_drivers", [])
    if shap_drivers:
        shap_rows = [["Top SHAP RUL Driver", "Observed Feature Value", "RUL Impact (Days)"]]
        for d in shap_drivers[:4]:
            shap_rows.append([d["feature"], str(d.get("value", "—")), f"{d['impact_days']:+.1f}"])
        shap_tbl = Table(shap_rows, colWidths=[2.6 * inch, 2.1 * inch, 2.2 * inch])
        shap_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        elements.append(shap_tbl)

    # 5. Grounded ACI Remediation Plan
    elements.append(Paragraph("4. Neuro-Symbolic ACI Building-Code Remediation Plan", h2_style))
    for idx, rec in enumerate(rag["remediation_plan"], 1):
        elements.append(Paragraph(f"<b>{idx}.</b> {rec}", body_style))
        elements.append(Spacer(1, 4))

    elements.append(Spacer(1, 6))
    elements.append(
        Paragraph(
            f"<b>Grounded Citations:</b> {', '.join(dict.fromkeys(rag['citations']))}",
            body_style,
        )
    )

    doc.build(elements)
    return str(pdf_path)
