"""Build a concise PDF comparison of the completed fraud-model tests."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.shapes import Drawing, String
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[3]
TMP = ROOT / "output/tmp" / "pdfs"
OUT = ROOT / "output" / "pdf"
TMP.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

FONT = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")
if FONT.exists() and FONT_BOLD.exists():
    pdfmetrics.registerFont(TTFont("Arial", str(FONT)))
    pdfmetrics.registerFont(TTFont("Arial-Bold", str(FONT_BOLD)))
    BODY_FONT, BOLD_FONT = "Arial", "Arial-Bold"
else:
    BODY_FONT, BOLD_FONT = "Helvetica", "Helvetica-Bold"


def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


models = [
    ("Full baseline", read_json("output/legacy/baseline_models/xgboost_test_metrics.json"), "#0F4C81"),
    ("No-balance", read_json("output/legacy/no_balance_models/xgboost_no_balance_metrics.json"), "#8B5E3C"),
    ("Behavioral", read_json("output/legacy/behavioral_models/behavioral_metrics.json"), "#2E8B57"),
    ("Behavioral + graph", read_json("output/legacy/graph_baseline_models/graph_metrics.json"), "#7E57C2"),
]


def make_charts() -> tuple[Drawing, Drawing]:
    names = [m[0] for m in models]
    palette = [colors.HexColor(m[2]) for m in models]
    metrics = ["precision", "recall", "f1_score", "pr_auc_average_precision", "roc_auc"]
    labels = ["Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"]
    performance = Drawing(515, 220)
    performance.add(String(0, 203, "Test-set performance by model", fontName=BOLD_FONT, fontSize=12, fillColor=colors.HexColor("#102A43")))
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 35, 43, 450, 142
    chart.data = [[m[1][k] for k in metrics] for m in models]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = BODY_FONT
    chart.categoryAxis.labels.fontSize = 7.5
    chart.valueAxis.valueMin, chart.valueAxis.valueMax, chart.valueAxis.valueStep = 0, 1.0, 0.2
    chart.valueAxis.labels.fontName = BODY_FONT
    chart.valueAxis.labels.fontSize = 7
    chart.valueAxis.gridStrokeColor = colors.HexColor("#D9E2EC")
    chart.barSpacing, chart.groupSpacing = 2, 8
    for i, color in enumerate(palette):
        chart.bars[i].fillColor = color
        chart.bars[i].strokeColor = color
    performance.add(chart)

    errors = Drawing(515, 210)
    errors.add(String(0, 193, "Operational errors at frozen validation thresholds", fontName=BOLD_FONT, fontSize=12, fillColor=colors.HexColor("#102A43")))
    chart2 = VerticalBarChart()
    chart2.x, chart2.y, chart2.width, chart2.height = 35, 40, 450, 135
    chart2.data = [[m[1]["false_positives"] for m in models], [m[1]["false_negatives"] for m in models]]
    chart2.categoryAxis.categoryNames = names
    chart2.categoryAxis.labels.fontName = BODY_FONT
    chart2.categoryAxis.labels.fontSize = 7
    chart2.valueAxis.valueMin, chart2.valueAxis.valueMax, chart2.valueAxis.valueStep = 0, 1100, 200
    chart2.valueAxis.labels.fontName = BODY_FONT
    chart2.valueAxis.labels.fontSize = 7
    chart2.valueAxis.gridStrokeColor = colors.HexColor("#D9E2EC")
    chart2.bars[0].fillColor = colors.HexColor("#E76F51"); chart2.bars[0].strokeColor = colors.HexColor("#E76F51")
    chart2.bars[1].fillColor = colors.HexColor("#F4A261"); chart2.bars[1].strokeColor = colors.HexColor("#F4A261")
    errors.add(chart2)
    legend2 = Legend(); legend2.x, legend2.y = 130, 9; legend2.fontName = BODY_FONT; legend2.fontSize = 7.5
    legend2.colorNamePairs = [(colors.HexColor("#E76F51"), "False positives"), (colors.HexColor("#F4A261"), "False negatives")]
    legend2.columnMaximum = 2; legend2.dx = 10; legend2.dy = 8
    errors.add(legend2)
    return performance, errors


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D9E2EC"))
    canvas.line(doc.leftMargin, 1.25 * cm, A4[0] - doc.rightMargin, 1.25 * cm)
    canvas.setFont(BODY_FONT, 8)
    canvas.setFillColor(colors.HexColor("#52606D"))
    canvas.drawString(doc.leftMargin, 0.8 * cm, "Fraud detection test comparison")
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.8 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> Path:
    performance, errors = make_charts()
    output = OUT / "fraud_detection_test_comparison.pdf"
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, rightMargin=1.55 * cm, leftMargin=1.55 * cm,
        topMargin=1.35 * cm, bottomMargin=1.7 * cm,
    )
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("title", parent=base["Title"], fontName=BOLD_FONT, fontSize=22,
                                leading=26, textColor=colors.HexColor("#102A43"), spaceAfter=5),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontName=BODY_FONT, fontSize=10,
                                   leading=14, textColor=colors.HexColor("#52606D"), spaceAfter=14),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=BOLD_FONT, fontSize=13,
                             leading=17, textColor=colors.HexColor("#102A43"), spaceBefore=10, spaceAfter=7),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName=BODY_FONT, fontSize=9.4,
                               leading=13.5, textColor=colors.HexColor("#243B53"), alignment=TA_LEFT),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontName=BODY_FONT, fontSize=8,
                                leading=10.5, textColor=colors.HexColor("#52606D")),
        "callout": ParagraphStyle("callout", parent=base["BodyText"], fontName=BOLD_FONT, fontSize=10,
                                  leading=14, textColor=colors.HexColor("#102A43")),
    }
    story = []
    story.append(Paragraph("Dolandırıcılık tespit test karşılaştırması", styles["title"]))
    story.append(Paragraph(
        "Dört XGBoost tabanlı yaklaşımın ileri zamanlı test kümesindeki sonuç özeti. "
        "Eşikler yalnızca doğrulama kümesinde seçildi; test seti üzerinde yeniden optimize edilmedi.",
        styles["subtitle"],
    ))

    test = models[0][1]
    top_data = [
        ["Test kapsamı", "Dolandırıcılık", "Değerlendirme", "En iyi yaklaşım"],
        [f"{test['test_rows']:,} işlem\nAdım {test['test_first_step']}-{test['test_last_step']}",
         f"{test['test_fraud_rows']:,} vaka\n%{test['test_fraud_rows'] / test['test_rows'] * 100:.2f} oran",
         "Zamansal holdout\nSabit doğrulama eşiği",
         "Full baseline\nF1 %93.9"],
    ]
    top = Table(top_data, colWidths=[4.55 * cm] * 4, rowHeights=[0.75 * cm, 1.45 * cm])
    top.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF2F8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#102A43")),
        ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT), ("FONTNAME", (0, 1), (-1, -1), BODY_FONT),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5), ("FONTSIZE", (0, 1), (-1, -1), 9.2),
        ("LEADING", (0, 1), (-1, -1), 12), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D6E2")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
    ]))
    story += [top, Spacer(1, 0.35 * cm), Paragraph("Ana sonuç", styles["h2"])]
    callout = Table([[Paragraph(
        "Full baseline, %94.6 recall ile 1.252 dolandırıcılık vakasının 1.184'ünü yakaladı. "
        "Aynı zamanda %93.3 precision, %93.9 F1 ve %98.9 PR-AUC ile açık ara en dengeli sonuçları verdi.",
        styles["callout"]) ]], colWidths=[18.2 * cm])
    callout.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E8F1F8")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#0F4C81")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story += [callout, Spacer(1, 0.35 * cm)]

    rows = [["Model", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "FP", "FN"]]
    for name, data, _ in models:
        rows.append([name, fmt_pct(data["precision"]), fmt_pct(data["recall"]), fmt_pct(data["f1_score"]),
                     fmt_pct(data["pr_auc_average_precision"]), fmt_pct(data["roc_auc"]),
                     f"{data['false_positives']:,}", f"{data['false_negatives']:,}"])
    tbl = Table(rows, colWidths=[3.2 * cm, 1.8 * cm, 1.7 * cm, 1.55 * cm, 1.75 * cm, 1.8 * cm, 1.15 * cm, 1.15 * cm], repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#102A43")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT), ("FONTNAME", (0, 1), (-1, -1), BODY_FONT),
        ("FONTSIZE", (0, 0), (-1, -1), 8.1), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D9E2EC")),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [tbl, Spacer(1, 0.25 * cm), Paragraph("FP: yanlış alarm. FN: kaçırılan dolandırıcılık vakası.", styles["small"])]
    story.append(PageBreak())
    story.append(Paragraph("Metrik ve operasyonel etki", styles["h2"]))
    story.append(Paragraph("Dengesiz sınıflarda PR-AUC ve recall, doğruluk skorundan daha anlamlıdır. Test kümesindeki dolandırıcılık oranı yalnızca %1.40 olduğu için yüksek doğruluk tek başına yanıltıcı olabilir.", styles["body"]))
    story.append(Spacer(1, 0.22 * cm))
    story.append(performance)
    story.append(Spacer(1, 0.30 * cm))
    story.append(errors)
    story.append(PageBreak())

    story.append(Paragraph("Yorum ve öneri", styles["h2"]))
    findings = [
        ("1. Üretim adayı: Full baseline", "En yüksek F1 ve PR-AUC değerleriyle hem yanlış alarmı hem kaçırılan vakayı düşük tuttu. 85 yanlış alarma karşı yalnızca 68 vakayı kaçırdı."),
        ("2. Class weighting kritik", "No-balance modeli %97.8 precision üretti ancak recall %18.1'e düştü ve 1.025 dolandırıcılık vakasını kaçırdı. Bu yaklaşım kaçırmanın maliyetinin çok düşük olduğu istisnai senaryolar dışında uygun görünmüyor."),
        ("3. Graph özellikleri recall artışı sağladı", "Behavioral + graph, behavioral modele göre 51 daha fazla vakayı yakaladı ve F1'i 0.7 puan yükseltti. Karşılığında 103 ek yanlış alarm üretti; full baseline'ın gerisinde kaldı."),
        ("4. Sonraki doğrulama", "Full baseline için işlem türü, tutar bandı ve zaman adımına göre hata analizi yapın. Ardından operasyon kapasitesine göre precision-recall eğrisi üzerinde eşik senaryolarını karşılaştırın."),
    ]
    blocks = []
    for title, detail in findings:
        block = Table([[Paragraph(title, styles["callout"]), Paragraph(detail, styles["body"])]], colWidths=[5.3 * cm, 12.7 * cm])
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#EAF2F8")),
            ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#F7FAFC")),
            ("BOX", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D6E2")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        blocks += [KeepTogether([block, Spacer(1, 0.2 * cm)])]
    story += blocks
    story += [Spacer(1, 0.2 * cm), Paragraph("Kapsam notu", styles["h2"]),
              Paragraph("Bu rapor yalnızca depodaki kaydedilmiş test metriklerini karşılaştırır. Tüm modeller aynı 89.466 işlemlik ileri zamanlı test ayrımında ölçülmüştür; eşiklerin test setinde optimize edilmediği ilgili metrik dosyalarında belirtilmiştir.", styles["body"]),
              Spacer(1, 0.25 * cm), Paragraph("Kaynaklar: baseline_models/xgboost_test_metrics.json; no_balance_models/xgboost_no_balance_metrics.json; behavioral_models/behavioral_metrics.json; graph_baseline_models/graph_metrics.json; time_splits/split_summary.csv.", styles["small"])]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output


if __name__ == "__main__":
    print(build_pdf())
