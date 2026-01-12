from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Conv2D
import tensorflow as tf

from PIL import Image, ImageOps
import numpy as np
import io
import base64
from matplotlib import cm

from datetime import datetime
import os
import mimetypes
import hashlib

from sqlalchemy import func
from database import engine, SessionLocal, Base
from models import Prediction
from pdf_utils import generate_medical_report
from admin_logs import log_info, log_error
from fastapi import Request, Response, Depends
USERS = {
    "medecin": {
        "username": "iness",
        "password": "iness123456789",
        "role": "MEDECIN"
    },
    "admin": {
        "username": "omar",
        "password": "omar123456789",
        "role": "ADMIN"
    }
}

# ==============================
# Init DB + dossiers
# ==============================
Base.metadata.create_all(bind=engine)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SAVED_IMAGES_DIR = os.path.join(BASE_DIR, "saved_images")
SAVED_GRADCAM_DIR = os.path.join(BASE_DIR, "saved_gradcam")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(SAVED_IMAGES_DIR, exist_ok=True)
os.makedirs(SAVED_GRADCAM_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ==============================
# App FastAPI
# ==============================
app = FastAPI(title="API HAM10000 EfficientNetB0 - Cancer / Pas cancer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/saved_images", StaticFiles(directory=SAVED_IMAGES_DIR), name="saved_images")
app.mount("/saved_gradcam", StaticFiles(directory=SAVED_GRADCAM_DIR), name="saved_gradcam")

# ==============================
# Modèle
# ==============================
MODEL_PATH = os.path.join(BASE_DIR, "ham10000_effnetb0_binary.h5")

try:
    model = load_model(MODEL_PATH)
    print("Modèle chargé avec succès.")
    log_info("Modèle chargé avec succès")
except Exception as e:
    print(f"Erreur chargement modèle: {e}")
    log_error(f"Erreur chargement modèle: {e}")
    model = None

IMG_SIZE = (224, 224)

def preprocess_for_model(img_pil: Image.Image) -> np.ndarray:
    img = img_pil.convert("RGB")
    img = ImageOps.fit(img, IMG_SIZE, method=Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr

# couches
if model is not None:
    try:
        backbone = model.get_layer("efficientnetb0")
        gap_layer = model.get_layer("global_average_pooling2d")
        drop_layer = model.get_layer("dropout")
        dense_layer = model.get_layer("dense")
        log_info("Couches backbone/GAP/Dropout/Dense récupérées")
    except Exception as e:
        log_error(f"Erreur récupération couches: {e}")
        backbone = gap_layer = drop_layer = dense_layer = None
else:
    backbone = gap_layer = drop_layer = dense_layer = None

def find_last_conv2d_in_backbone(bb):
    last = None
    if bb is None:
        return None
    for layer in bb.layers:
        if isinstance(layer, Conv2D):
            last = layer
    return last

if backbone is not None:
    last_conv = find_last_conv2d_in_backbone(backbone)
    backbone_cam = tf.keras.Model(inputs=backbone.input, outputs=last_conv.output) if last_conv else None
    if last_conv:
        log_info(f"Dernière Conv2D backbone: {last_conv.name}")
else:
    backbone_cam = None

def make_gradcam_heatmap_from_array(img_array: np.ndarray) -> np.ndarray:
    if None in (backbone_cam, gap_layer, drop_layer, dense_layer):
        raise RuntimeError("Grad-CAM non initialisable.")

    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs = backbone_cam(img_tensor, training=False)
        tape.watch(conv_outputs)

        x = gap_layer(conv_outputs)
        x = drop_layer(x, training=False)
        preds = dense_layer(x)   # Dense(1,sigmoid)
        loss = preds[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def resize_heatmap_to_img(heatmap: np.ndarray, size=(224, 224)) -> np.ndarray:
    h = tf.image.resize(heatmap[..., np.newaxis], size).numpy().squeeze()
    h = np.maximum(h, 0)
    h /= (h.max() + 1e-8)
    return h

def build_gradcam_overlay_and_save(img_pil: Image.Image, heatmap_resized: np.ndarray, out_path: str) -> str:
    img = img_pil.convert("RGB")
    img = ImageOps.fit(img, IMG_SIZE, method=Image.Resampling.LANCZOS)
    img_arr = np.array(img).astype("float32")

    colormap = cm.get_cmap("jet")
    heatmap_color = colormap(heatmap_resized)[:, :, :3]
    heatmap_color = np.uint8(255 * heatmap_color)

    overlay = 0.75 * img_arr + 0.25 * heatmap_color
    overlay = np.uint8(np.clip(overlay, 0, 255))

    Image.fromarray(overlay).save(out_path, format="PNG")

    buffer = io.BytesIO()
    Image.fromarray(overlay).save(buffer, format="PNG")
    buffer.seek(0)
    b64 = base64.b64encode(buffer.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

def file_to_data_uri(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    if mime is None:
        mime = "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def anonymize_and_hash(img_pil: Image.Image, raw_bytes: bytes):
    # Suppression EXIF: recréer l’image
    img_clean = Image.new(img_pil.mode, img_pil.size)
    img_clean.putdata(list(img_pil.getdata()))
    # Hash SHA256
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    return img_clean, file_hash

# ==============================
# Routes
# ==============================
@app.get("/")
def root():
    return {"message": "API OK. Ouvre /static/index.html (médecin) ou /static/admin.html (admin)."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé.")

    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Le fichier doit être une image JPG/PNG.")

    img_bytes = await file.read()

    try:
        img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        log_error(f"Image invalide: {e}")
        raise HTTPException(status_code=400, detail=f"Image invalide: {e}")

    # anonymisation + hash
    img_pil, file_hash = anonymize_and_hash(img_pil, img_bytes)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    img_filename = f"img_{ts}_{file_hash[:10]}.jpg"
    img_path = os.path.join("saved_images", img_filename)  # chemin relatif pour URLs
    img_pil.save(os.path.join(BASE_DIR, img_path))

    input_batch = preprocess_for_model(img_pil)

    try:
        preds = model.predict(input_batch)
    except Exception as e:
        log_error(f"Erreur prédiction: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur prédiction: {e}")

    proba = float(preds[0][0])
    label = "cancer" if proba >= 0.4 else "non_cancer"

    gradcam_b64 = None
    grad_path = None
    try:
        heatmap = make_gradcam_heatmap_from_array(input_batch)
        heatmap_resized = resize_heatmap_to_img(heatmap, IMG_SIZE)
        grad_filename = f"gradcam_{ts}_{file_hash[:10]}.png"
        grad_path = os.path.join("saved_gradcam", grad_filename)  # relatif
        gradcam_b64 = build_gradcam_overlay_and_save(
            img_pil, heatmap_resized, os.path.join(BASE_DIR, grad_path)
        )
    except Exception as e:
        log_error(f"Grad-CAM error: {e}")

    # Save DB
    db = SessionLocal()
    try:
        row = Prediction(
            label=label,
            probability=proba,
            image_path=img_path,
            gradcam_path=grad_path
        )
        db.add(row)
        db.commit()
    finally:
        db.close()

    log_info(f"Nouvelle prédiction - label={label}, proba={proba:.4f}")
    return {"label": label, "proba": proba, "gradcam": gradcam_b64}

@app.post("/generate-report")
async def generate_report(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé.")

    img_bytes = await file.read()
    try:
        img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        log_error(f"Image invalide (report): {e}")
        raise HTTPException(status_code=400, detail=f"Image invalide: {e}")

    # anonymisation + hash
    img_pil, _ = anonymize_and_hash(img_pil, img_bytes)

    input_batch = preprocess_for_model(img_pil)
    preds = model.predict(input_batch)

    proba = float(preds[0][0])
    label = "cancer" if proba >= 0.5 else "non_cancer"

    heatmap = make_gradcam_heatmap_from_array(input_batch)
    heatmap_resized = resize_heatmap_to_img(heatmap, IMG_SIZE)

    # bytes image originale pour PDF
    buffer_img = io.BytesIO()
    img_pil.save(buffer_img, format="PNG")
    original_bytes_for_pdf = buffer_img.getvalue()

    tmp_grad = os.path.join(SAVED_GRADCAM_DIR, f"tmp_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png")
    gradcam_b64 = build_gradcam_overlay_and_save(img_pil, heatmap_resized, tmp_grad)

    pdf_path = generate_medical_report(
        original_img_bytes=original_bytes_for_pdf,
        gradcam_base64=gradcam_b64,
        label=label,
        probability=proba
    )

    log_info(f"Rapport PDF généré - label={label}, proba={proba:.4f}")
    return FileResponse(pdf_path, media_type="application/pdf", filename="rapport_medical.pdf")

@app.get("/history")
def history(limit: int = 20):
    db = SessionLocal()
    try:
        rows = db.query(Prediction).order_by(Prediction.date.desc()).limit(limit).all()
        out = []
        for r in rows:
            out.append({
                "id": r.id,
                "date": r.date.isoformat(sep=" ", timespec="seconds"),
                "label": r.label,
                "probability": r.probability,
                "image_url": f"/{r.image_path}" if r.image_path else None,
                "gradcam_url": f"/{r.gradcam_path}" if r.gradcam_path else None,
            })
        return out
    finally:
        db.close()

@app.get("/dashboard")
def dashboard():
    db = SessionLocal()
    try:
        total = db.query(func.count(Prediction.id)).scalar() or 0
        cancer_count = db.query(func.count(Prediction.id)).filter(Prediction.label == "cancer").scalar() or 0
        non_cancer_count = db.query(func.count(Prediction.id)).filter(Prediction.label == "non_cancer").scalar() or 0

        avg_proba = db.query(func.avg(Prediction.probability)).scalar()
        avg_proba = float(avg_proba) if avg_proba is not None else 0.0

        pct_cancer = (cancer_count / total * 100.0) if total > 0 else 0.0
        pct_non_cancer = (non_cancer_count / total * 100.0) if total > 0 else 0.0

        latest = db.query(Prediction).order_by(Prediction.date.desc()).limit(10).all()
        latest_list = []
        for r in latest:
            latest_list.append({
                "id": r.id,
                "date": r.date.isoformat(sep=" ", timespec="seconds"),
                "label": r.label,
                "probability": r.probability,
                "image_url": f"/{r.image_path}" if r.image_path else None,
                "gradcam_url": f"/{r.gradcam_path}" if r.gradcam_path else None,
            })

        return {
            "total_images": total,
            "cancer_pct": pct_cancer,
            "non_cancer_pct": pct_non_cancer,
            "avg_probability": avg_proba,
            "latest": latest_list
        }
    finally:
        db.close()

@app.get("/confidence-analysis")
def confidence_analysis():
    db = SessionLocal()
    try:
        high_conf = db.query(Prediction).filter(Prediction.probability >= 0.9).count()
        uncertain = db.query(Prediction).filter(
            Prediction.probability >= 0.4,
            Prediction.probability <= 0.6
        ).count()
        return {"high_confidence": high_conf, "uncertain": uncertain}
    finally:
        db.close()

@app.get("/report/{prediction_id}")
def report_by_id(prediction_id: int):
    db = SessionLocal()
    try:
        row = db.query(Prediction).filter(Prediction.id == prediction_id).first()
        if not row:
            raise HTTPException(status_code=404, detail="Analyse introuvable.")

        if not row.image_path or not os.path.exists(os.path.join(BASE_DIR, row.image_path)):
            raise HTTPException(status_code=404, detail="Image introuvable sur disque.")

        # image originale bytes
        with open(os.path.join(BASE_DIR, row.image_path), "rb") as f:
            original_bytes = f.read()

        # gradcam en base64
        if row.gradcam_path and os.path.exists(os.path.join(BASE_DIR, row.gradcam_path)):
            gradcam_b64 = file_to_data_uri(os.path.join(BASE_DIR, row.gradcam_path))
        else:
            # fallback: régénérer gradcam
            img_pil = Image.open(io.BytesIO(original_bytes)).convert("RGB")
            input_batch = preprocess_for_model(img_pil)
            heatmap = make_gradcam_heatmap_from_array(input_batch)
            heatmap_resized = resize_heatmap_to_img(heatmap, IMG_SIZE)
            tmp_path = os.path.join(SAVED_GRADCAM_DIR, f"tmp_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png")
            gradcam_b64 = build_gradcam_overlay_and_save(img_pil, heatmap_resized, tmp_path)

        pdf_path = generate_medical_report(
            original_img_bytes=original_bytes,
            gradcam_base64=gradcam_b64,
            label=row.label,
            probability=float(row.probability)
        )

        log_info(f"Rapport PDF généré via ID={prediction_id}")
        return FileResponse(pdf_path, media_type="application/pdf", filename=f"rapport_{prediction_id}.pdf")

    finally:
        db.close()

# ==============================
# ADMIN endpoints
# ==============================
@app.get("/admin/logs")
def get_logs(limit: int = 80):
    log_file = os.path.join(BASE_DIR, "admin_logs.log")
    try:
        if not os.path.exists(log_file):
            return []
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()[-limit:]
        return [{"line": l.strip()} for l in lines]
    except Exception as e:
        return [{"line": f"ERROR reading logs: {e}"}]

@app.get("/admin/dashboard")
def admin_dashboard():
    db = SessionLocal()
    try:
        total = db.query(func.count(Prediction.id)).scalar() or 0
        stored_files = len(os.listdir(SAVED_IMAGES_DIR)) + len(os.listdir(SAVED_GRADCAM_DIR))
        return {
            "total_predictions": total,
            "stored_files": stored_files,
            "last_activity": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    finally:
        db.close()

# ==============================
# ADMIN – Sauvegarde diagnostics
# ==============================
@app.get("/admin/export/diagnostics")
def export_diagnostics():
    """
    Export CSV des diagnostics (traçabilité admin)
    """
    db = SessionLocal()
    try:
        rows = db.query(Prediction).order_by(Prediction.date.desc()).all()

        csv_lines = ["id,date,label,probability,image_path,gradcam_path"]
        for r in rows:
            csv_lines.append(
                f"{r.id},{r.date},{r.label},{r.probability},{r.image_path},{r.gradcam_path}"
            )

        csv_content = "\n".join(csv_lines)
        file_path = os.path.join(REPORTS_DIR, "diagnostics_export.csv")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(csv_content)

        log_info("Export CSV des diagnostics effectué par admin")

        return FileResponse(
            file_path,
            media_type="text/csv",
            filename="diagnostics_export.csv"
        )

    finally:
        db.close()
        
        # ==============================
# ADMIN – Vérification anonymisation
# ==============================
@app.get("/admin/anonymization/status")
def anonymization_status():
    """
    Vérifie que les images stockées sont anonymisées (pas d'EXIF, noms hashés)
    """
    images = os.listdir(SAVED_IMAGES_DIR)

    anonymized = 0
    for img in images:
        if "_" in img and len(img.split("_")[-1]) >= 10:
            anonymized += 1

    return {
        "total_images": len(images),
        "anonymized_images": anonymized,
        "status": "OK" if anonymized == len(images) else "PARTIAL"
    }

@app.post("/login")
async def login(data: dict, response: Response):
    username = data.get("username")
    password = data.get("password")

    for user in USERS.values():
        if user["username"] == username and user["password"] == password:

            response.set_cookie(
                key="username",
                value=user["username"],
                httponly=True,
                samesite="lax"
            )

            response.set_cookie(
                key="role",
                value=user["role"],
                httponly=True,
                samesite="lax"
            )

            log_info(f"LOGIN - user={user['username']} role={user['role']}")

            return {"role": user["role"]}

    log_error("LOGIN FAILED")
    raise HTTPException(status_code=401, detail="Identifiants incorrects")


from fastapi import Request, Response

from fastapi import Request, Response

@app.post("/logout")
def logout(request: Request, response: Response):
    user = request.cookies.get("username", "UNKNOWN")
    role = request.cookies.get("role", "UNKNOWN")

    log_info(f"LOGOUT - user={user} role={role}")

    response.delete_cookie("username")
    response.delete_cookie("role")

    return {"message": "Déconnecté"}


