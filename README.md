# Smart_Scan

Smart Scan – Face Recognition Attendance System. Automated attendance management using facial recognition (OpenCV LBPH) with browser-based camera capture and blink-based liveness detection.

## Project Structure

- `app.py` — **SmartScan v2.1 (Cloud-Ready)** Flask app with browser webcam capture (`getUserMedia`), admin/student roles, approval workflow, blink-based liveness verification, manual attendance entry, attendance records & pagination, Chart.js analytics, low-attendance report, direct Excel download, dark/light theme, and optional scheduled daily email summaries.
- `new/app.py` — Legacy **v1 desktop prototype** (`cv2.imshow`).
- `requirements.txt` — Production Python dependencies (`opencv-contrib-python-headless`, `gunicorn`, etc.).
- `Procfile` — Process definition for Railway / Heroku / Render.
- `render.yaml` — Ready-to-use Render Blueprint (includes persistent disk configuration).
- `.env.example` — Environment variable reference.

> **Privacy note:** Face images (`dataset/`), trained models (`trainer.yml`), SQLite databases (`*.db`), `attendance.csv`, exports, logs, and `.env` are excluded via `.gitignore`.

## Deploy to the Cloud

### Option A: Render
1. Push this repository to GitHub (already connected at `https://github.com/vai18bhav/Smart_Scan`).
2. In Render, click **New → Blueprint** and select this repo — Render reads [render.yaml](render.yaml).
3. Fill in the prompted environment variables (especially **`ADMIN_PASSWORD`**; email variables are optional).
4. Deploy. Render runs `gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT app:app` and checks `/healthz`.

> **Important:** Render's persistent disk (for `attendance.db`, `dataset/`, and `trainer.yml`) requires the **Starter** plan. On a free tier without a disk, uploaded face data and the SQLite database reset on every restart/redeploy.

### Option B: Railway / Linux VPS
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT app:app`
- **Volume:** Mount a persistent volume (e.g., `/var/data`) and set `DATA_DIR=/var/data`.
- **Required env vars:** `SECRET_KEY`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `COOKIE_SECURE=true`.
- Keep `--workers 1` so `APScheduler` does not run duplicate daily jobs and live scanner state stays in one process.

### Browser Camera & HTTPS
- Browsers require **HTTPS** (or `http://localhost` / `http://127.0.0.1`) for `getUserMedia` webcam access. Render and Railway provide HTTPS automatically.
- For Gmail SMTP notifications, use a Google **App Password** (not your account password).

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env to set SECRET_KEY and ADMIN_PASSWORD (and DATA_DIR=new to reuse existing local data)
python app.py
```

Open `http://127.0.0.1:5000`.
- First run seeds the admin account using `ADMIN_USERNAME` (default `admin`) and `ADMIN_PASSWORD` (default `admin123` only in local dev if unset — always set a strong password in production).
- Legacy SHA-256 password hashes from earlier local databases are automatically upgraded to salted Werkzeug hashes on login.
