from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor, black, grey
from datetime import datetime
import base64
import io
import os


def _wrap_text(text: str, max_chars: int = 95):
    """Découpe un texte en lignes (word-wrap) selon un nombre max de caractères."""
    words = text.split()
    lines = []
    current = ""

    for w in words:
        if len(current) + len(w) + 1 <= max_chars:
            current = (current + " " + w).strip()
        else:
            if current:
                lines.append(current)
            current = w

    if current:
        lines.append(current)

    return lines


def generate_medical_report(
    original_img_bytes: bytes,
    gradcam_base64: str,
    label: str,
    probability: float,
    model_name: str = "EfficientNetB0"
) -> str:
    """
    Génère un rapport PDF médical professionnel (DermAI)
    """

    os.makedirs("reports", exist_ok=True)
    filename = f"reports/rapport_dermai_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

    c = canvas.Canvas(filename, pagesize=A4)
    width, height = A4

    # Couleurs
    PRIMARY = HexColor("#0a6d6d")
    DARK = HexColor("#1f2933")
    LIGHT = HexColor("#6b7280")

    # ======================
    # HEADER
    # ======================
    c.setFillColor(PRIMARY)
    c.rect(0, height - 2.5 * cm, width, 2.5 * cm, stroke=0, fill=1)

    c.setFillColor("white")
    c.setFont("Helvetica-Bold", 18)
    c.drawString(2 * cm, height - 1.6 * cm, "DermAI")

    c.setFont("Helvetica", 11)
    c.drawRightString(
        width - 2 * cm,
        height - 1.6 * cm,
        "Rapport d’analyse dermatologique"
    )

    # ======================
    # INFOS GÉNÉRALES
    # ======================
    c.setFillColor(DARK)
    y = height - 3.5 * cm

    c.setFont("Helvetica", 11)
    c.drawString(2 * cm, y, f"Date : {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    y -= 0.7 * cm
    c.drawString(2 * cm, y, f"Système : {model_name}")
    y -= 0.7 * cm
    c.drawString(2 * cm, y, "Type d’analyse : Détection binaire (cancer / non cancer)")

    # Ligne séparatrice
    c.setStrokeColor(grey)
    c.line(2 * cm, y - 0.5 * cm, width - 2 * cm, y - 0.5 * cm)

    # ======================
    # RÉSULTAT CLINIQUE
    # ======================
    y -= 1.6 * cm
    c.setFont("Helvetica-Bold", 14)
    c.setFillColor(DARK)
    c.drawString(2 * cm, y, "Résultat de l’analyse")

    y -= 1 * cm
    c.setFont("Helvetica", 12)
    c.drawString(2 * cm, y, f"Diagnostic prédit : {label.upper()}")

    y -= 0.8 * cm
    c.drawString(2 * cm, y, f"Probabilité estimée de cancer : {probability * 100:.2f} %")

    # ======================
    # IMAGES
    # ======================
    y -= 1.4 * cm
    c.setFont("Helvetica-Bold", 13)
    c.drawString(2 * cm, y, "Visualisation")

    # Image originale
    original_img = ImageReader(io.BytesIO(original_img_bytes))
    c.setFont("Helvetica", 11)
    c.drawString(2 * cm, y - 0.8 * cm, "Image clinique originale")
    c.drawImage(
        original_img,
        2 * cm,
        y - 7.8 * cm,
        width=6.5 * cm,
        height=6.5 * cm,
        preserveAspectRatio=True,
        anchor="sw"
    )

    # Grad-CAM
    gradcam_data = gradcam_base64.split(",")[1]
    gradcam_bytes = base64.b64decode(gradcam_data)
    gradcam_img = ImageReader(io.BytesIO(gradcam_bytes))

    c.drawString(10.5 * cm, y - 0.8 * cm, "Carte d’attention (Grad-CAM)")
    c.drawImage(
        gradcam_img,
        10.5 * cm,
        y - 7.8 * cm,
        width=6.5 * cm,
        height=6.5 * cm,
        preserveAspectRatio=True,
        anchor="sw"
    )

    # ======================
    # INTERPRÉTATION (wrap auto)
    # ======================
    y = 6.5 * cm
    c.setFont("Helvetica-Bold", 13)
    c.setFillColor(DARK)
    c.drawString(2 * cm, y, "Interprétation")

    y -= 0.8 * cm
    c.setFont("Helvetica", 11)
    c.setFillColor(black)

    interpretation = (
        "La carte Grad-CAM met en évidence les régions de l’image ayant le plus influencé la "
        "prédiction du modèle. Une attention marquée sur une lésion peut indiquer une zone "
        "d’intérêt clinique, susceptible de nécessiter une évaluation médicale approfondie. "
        "Cette visualisation constitue une aide à l’interprétation et ne remplace pas l’avis "
        "d’un professionnel de santé."
    )

    text = c.beginText(2 * cm, y)
    text.setLeading(14)
    text.setFont("Helvetica", 11)

    for line in _wrap_text(interpretation, max_chars=95):
        text.textLine(line)

    c.drawText(text)

    # ======================
    # DISCLAIMER
    # ======================
    c.setStrokeColor(grey)
    c.line(2 * cm, 3.2 * cm, width - 2 * cm, 3.2 * cm)

    c.setFont("Helvetica-Oblique", 9)
    c.setFillColor(LIGHT)
    c.drawString(2 * cm, 2.4 * cm, "Ce rapport est généré par un système d’aide à la décision basé sur l’IA.")
    c.drawString(2 * cm, 1.9 * cm, "Il ne remplace en aucun cas le jugement clinique d’un professionnel de santé qualifié.")

    # ======================
    # FOOTER
    # ======================
    c.setFont("Helvetica", 9)
    c.setFillColor(grey)
    c.drawRightString(width - 2 * cm, 1.2 * cm, "DermAI — Système d’aide au diagnostic dermatologique")

    c.showPage()
    c.save()

    return filename
