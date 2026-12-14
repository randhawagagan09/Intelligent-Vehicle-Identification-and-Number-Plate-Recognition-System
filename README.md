# Intelligent Vehicle Identification and Number Plate Recognition System — Render multi-user starter

## What this version includes
- Email/password registration and login.
- Per-account target plate, monitoring flag, event history, and evidence access.
- Browser camera selection with `getUserMedia`; no DroidCam or Windows app required.
- Browser sends a reduced JPEG frame approximately every 2 seconds while monitoring.
- Server inference uses `models/yolo11n.pt`, `models/best.pt`, and EasyOCR.
- Exact normalized plate comparison. It removes punctuation/spaces and uppercases text, but does not convert `0` to `Q` or vice versa.
- Per-user event image folders and ownership checks on evidence routes.

## Important limitations before public use
1. This is a first deployable prototype, not a production security audit.
2. It runs CPU inference on Render. The browser submits about one frame every two seconds. Even with modest traffic, OCR and YOLO can be slow on a small CPU instance. Measure actual latency before inviting users.
3. `render.yaml` uses a paid Render web service, managed PostgreSQL, and a persistent disk. Review current Render pricing before deploying.
4. Model files are included in `models/`. Keep the filenames exactly as shown.
5. This implementation stores evidence on the Render persistent disk. It is not object storage; disk capacity and backups must be monitored.
6. Configure a strong `SECRET_KEY` in Render. Never reuse the development fallback.
7. This prototype does not include email verification, password reset, rate limiting, admin moderation, or account deletion.
8. Use the camera only with permission and follow applicable privacy/data-retention requirements.

## Local test
Python 3.11 is recommended for the deployment environment.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

## Render
- Push this folder to a private GitHub repository.
- Create a Render Blueprint from `render.yaml`, or create equivalent Web Service + PostgreSQL + persistent disk resources.
- Ensure `SECRET_KEY`, `DATABASE_URL`, and `UPLOAD_DIR` are set.
- Browser camera access requires HTTPS; use the Render HTTPS URL.
- The first request to `/api/process-frame` loads both YOLO models and EasyOCR, so the first inference can take longer.

## Folder layout
- `app.py` — authentication, per-user data, frame processing API.
- `templates/` — login/register and dashboard.
- `static/style.css` — dashboard styling adapted from the supplied project.
- `models/` — supplied YOLO weights.
