import os, re, base64, io, threading, time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_from_directory
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", BASE_DIR / "user_uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-this-secret")
database_url = os.environ.get("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'app.db').as_posix()}")
if database_url.startswith("postgres://"):
    database_url = database_url.replace("postgres://", "postgresql://", 1)
app.config["SQLALCHEMY_DATABASE_URI"] = database_url
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024

# Remote AI inference service (Kaggle + ngrok for the demo).
AI_API_URL = os.environ.get("AI_API_URL", "").strip()
AI_API_KEY = os.environ.get("AI_API_KEY", "").strip()

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to continue."

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    target_plate = db.Column(db.String(20), default="", nullable=False)
    monitoring = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

class VehicleEvent(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    registration_number = db.Column(db.String(32), default="", nullable=False)
    registration_normalized = db.Column(db.String(32), default="", nullable=False, index=True)
    event_time = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    camera_id = db.Column(db.String(120), default="Browser camera", nullable=False)
    status = db.Column(db.String(30), default="needs_review", nullable=False)
    target_match = db.Column(db.Boolean, default=False, nullable=False)
    vehicle_image = db.Column(db.String(500), default="", nullable=False)
    plate_image = db.Column(db.String(500), default="", nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

with app.app_context():
    db.create_all()

def normalize_plate(value):
    return re.sub(r"[^A-Z0-9]", "", (value or "").upper())

# Serialize frame processing within this Render process.
# AI inference itself runs on the separate Kaggle service.
_model_lock = threading.RLock()

def store_image(user_id, event_id, field, image):
    user_folder = UPLOAD_DIR / str(user_id)
    user_folder.mkdir(parents=True, exist_ok=True)
    filename = f"{event_id}_{field}.jpg"
    path = user_folder / filename
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return ""
    path.write_bytes(encoded.tobytes())
    return f"{user_id}/{filename}"

def run_frame_inference(frame, user):
    if not AI_API_URL or not AI_API_KEY:
        raise RuntimeError("AI_API_URL and AI_API_KEY must be configured in Render environment variables.")

    ok, encoded = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
    )
    if not ok:
        raise RuntimeError("Could not encode camera frame.")

    response = requests.post(
        AI_API_URL,
        files={"image": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
        headers={
            "X-AI-API-Key": AI_API_KEY,
            "ngrok-skip-browser-warning": "true",
        },
        timeout=90,
    )
    response.raise_for_status()

    try:
        ai_result = response.json()
    except ValueError as exc:
        raise RuntimeError("AI server returned an invalid response.") from exc

    if ai_result.get("status") != "success":
        raise RuntimeError(ai_result.get("error", "AI inference failed."))

    vehicle_count = int(ai_result.get("vehicle_count", 0))
    plate_count = int(ai_result.get("plate_count", 0))
    best_plate = ai_result.get("best_plate")

    if vehicle_count == 0:
        return {"detected": False, "message": "No vehicle detected in this frame."}

    if plate_count == 0:
        return {"detected": True, "plate_found": False,
                "message": "Vehicle detected; no plate found."}

    if not isinstance(best_plate, dict):
        return {"detected": True, "plate_found": True, "recognized": False,
                "message": "Plate detected but OCR could not confidently read it."}

    plate = normalize_plate(best_plate.get("cleaned_text", ""))
    if len(plate) < 6:
        return {"detected": True, "plate_found": True, "recognized": False,
                "message": "Plate detected but OCR could not confidently read it."}

    box = best_plate.get("box")
    if not isinstance(box, list) or len(box) != 4:
        return {"detected": True, "plate_found": True, "recognized": False,
                "message": "AI server returned invalid plate coordinates."}

    try:
        x1, y1, x2, y2 = [int(value) for value in box]
    except (TypeError, ValueError):
        return {"detected": True, "plate_found": True, "recognized": False,
                "message": "AI server returned invalid plate coordinates."}

    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return {"detected": True, "plate_found": True, "recognized": False,
                "message": "Plate crop was empty."}

    target = normalize_plate(user.target_plate)
    exact_match = bool(user.monitoring and target and plate == target)

    # Avoid saving the same plate repeatedly from consecutive frame uploads.
    recent = VehicleEvent.query.filter_by(
        user_id=user.id, registration_normalized=plate
    ).order_by(VehicleEvent.event_time.desc()).first()
    now = datetime.now(timezone.utc)
    if recent:
        recent_time = recent.event_time
        if recent_time.tzinfo is None:
            recent_time = recent_time.replace(tzinfo=timezone.utc)
        if (now - recent_time).total_seconds() < 12:
            return {"detected": True, "plate_found": True, "recognized": True,
                    "plate": plate, "target_match": exact_match, "saved": False,
                    "message": "Plate recognized; repeat event suppressed."}

    event = VehicleEvent(
        user_id=user.id,
        registration_number=plate,
        registration_normalized=plate,
        event_time=now,
        camera_id="User browser camera",
        status="recognized",
        target_match=exact_match,
    )
    db.session.add(event)
    db.session.flush()
    event.vehicle_image = store_image(user.id, event.id, "vehicle", frame)
    event.plate_image = store_image(user.id, event.id, "plate", crop)
    db.session.commit()

    return {"detected": True, "plate_found": True, "recognized": True,
            "plate": plate, "target_match": exact_match, "saved": True,
            "event_id": event.id, "message": f"Saved actual camera event: {plate}."}


@app.get("/")
def home():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not email or "@" not in email:
            flash("Enter a valid email address.", "error")
        elif len(password) < 10:
            flash("Password must contain at least 10 characters.", "error")
        elif User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "error")
        else:
            user = User(email=email, password_hash=generate_password_hash(password))
            db.session.add(user)
            db.session.commit()
            login_user(user)
            return redirect(url_for("dashboard"))
    return render_template("auth.html", mode="register")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            return redirect(url_for("dashboard"))
        flash("Email or password is incorrect.", "error")
    return render_template("auth.html", mode="login")

@app.post("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))

@app.get("/dashboard")
@login_required
def dashboard():
    query = normalize_plate(request.args.get("plate", ""))
    events_query = VehicleEvent.query.filter_by(user_id=current_user.id)
    if query:
        events_query = events_query.filter_by(registration_normalized=query)
    events = events_query.order_by(VehicleEvent.event_time.desc()).limit(100).all()
    total = VehicleEvent.query.filter_by(user_id=current_user.id).count()
    recognized = VehicleEvent.query.filter_by(user_id=current_user.id, status="recognized").count()
    return render_template("dashboard.html", events=events, target=current_user.target_plate,
                           monitoring=current_user.monitoring, total=total, recognized=recognized,
                           query=request.args.get("plate", ""))

@app.post("/api/target")
@login_required
def set_target():
    payload = request.get_json(silent=True) or {}
    raw = str(payload.get("plate", ""))
    normalized = normalize_plate(raw)
    if raw.strip() and not normalized:
        return jsonify(ok=False, error="Enter a valid registration number."), 400
    current_user.target_plate = normalized
    current_user.monitoring = bool(normalized)
    db.session.commit()
    return jsonify(ok=True, plate=normalized, monitoring=current_user.monitoring,
                   message=f"Monitoring exact plate {normalized}." if normalized else "Target monitoring stopped.")

@app.post("/api/process-frame")
@login_required
def process_frame():
    if not current_user.monitoring or not current_user.target_plate:
        return jsonify(ok=False, error="Set a target registration number before starting monitoring."), 400
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("frame", "")
    if not isinstance(data_url, str) or "," not in data_url:
        return jsonify(ok=False, error="Camera frame is missing."), 400
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
        if len(raw) > 2_000_000:
            return jsonify(ok=False, error="Frame is too large."), 413
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image")
        # Bound inference cost and storage.
        frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        with _model_lock:
            result = run_frame_inference(frame, current_user)
        return jsonify(ok=True, result=result)
    except Exception as exc:
        db.session.rollback()
        app.logger.exception("Frame processing failed")
        if isinstance(exc, requests.RequestException):
            detail = "Could not reach the AI server. Check that Kaggle and ngrok are running and AI_API_URL is current."
        else:
            detail = str(exc)[:240]
        return jsonify(ok=False, error=f"Frame processing failed: {detail}"), 500

@app.get("/event-image/<int:event_id>/<field>")
@login_required
def event_image(event_id, field):
    if field not in {"vehicle", "plate"}:
        return "Not found", 404
    event = VehicleEvent.query.filter_by(id=event_id, user_id=current_user.id).first_or_404()
    relative = event.vehicle_image if field == "vehicle" else event.plate_image
    if not relative:
        return "Not found", 404
    return send_from_directory(UPLOAD_DIR, relative, as_attachment=False)

@app.get("/health")
def health():
    return jsonify(status="ok")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
