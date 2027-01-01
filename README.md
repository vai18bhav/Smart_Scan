# Smart_Scan

Smart Scan – Face Recognition Attendance System (Installable Mobile PWA). Automated attendance management using facial recognition (OpenCV LBPH) with browser-based camera capture and blink-based liveness detection.

**Live App:** https://vai18bhav.pythonanywhere.com/

## Install as a Mobile App (Android & iPhone)

SmartScan is a **Progressive Web App (PWA)** with full mobile support, app icons, standalone fullscreen mode, and front/rear camera switching:

- **Android (Chrome):** Open https://vai18bhav.pythonanywhere.com/ → tap **Install SmartScan App** (or Chrome menu `⋮` → **Install app** / **Add to Home screen**).
- **iPhone / iPad (Safari):** Open https://vai18bhav.pythonanywhere.com/ → tap **Share** → **Add to Home Screen** → **Add**.
- **Optional Android APK:** Since `manifest.webmanifest`, PNG icons, and `sw.js` are included, you can package the live URL into an installable `.apk` / TWA anytime at https://www.pwabuilder.com/.

## Project Structure

- `app.py` — **SmartScan v2.1 (Cloud & Mobile PWA)** Flask app with browser webcam capture (`getUserMedia`, front/rear camera switch), admin/student roles, approval workflow, blink-based liveness verification, manual attendance entry, attendance records & pagination, Chart.js analytics, low-attendance report, direct Excel download, dark/light theme, PWA install support, and optional scheduled daily email summaries.
- `static/manifest.webmanifest`, `static/sw.js`, `static/icons/` — PWA manifest, service worker (caches static assets only, never API/auth pages), and app icons.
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

### Option C: PythonAnywhere (Free Beginner Tier)
1. Open a **Bash console** on PythonAnywhere and clone the repo:
   ```bash
   git clone https://github.com/vai18bhav/Smart_Scan.git
   ```
2. Free accounts have a **512 MB disk quota**, so clear caches and install without pip caching:
   ```bash
   rm -rf ~/.cache/* /tmp/*
   pip install --user --no-cache-dir Flask Flask-Mail APScheduler opencv-contrib-python-headless numpy openpyxl python-dotenv
   du -hs ~
   ```
   *(Do not replace `opencv-contrib-python-headless` with `opencv-python-headless` — `cv2.face.LBPHFaceRecognizer_create()` requires `contrib`.)*
3. In the **Web** tab, create a **Manual configuration** web app (matching your Python version).
4. Edit the WSGI file to set env vars and import `app`:
   ```python
   import os, sys

   path = '/home/<YOUR_USERNAME>/Smart_Scan'
   if path not in sys.path:
       sys.path.insert(0, path)

   os.environ['SECRET_KEY'] = 'replace-with-a-long-random-secret'
   os.environ['ADMIN_USERNAME'] = 'admin'
   os.environ['ADMIN_PASSWORD'] = 'replace-with-a-strong-password'
   os.environ['COOKIE_SECURE'] = 'true'
   os.environ['ENABLE_SCHEDULER'] = 'false'
   os.environ['CV2_DISABLE_THREADS'] = 'true'

   from app import app as application
   ```
5. Click **Reload** and open `https://<YOUR_USERNAME>.pythonanywhere.com`. (Click the 3-month renewal button in the Web tab to keep the free site active.)

> **PythonAnywhere notes:** `app.py` automatically disables OpenCV internal threads, skips the background scheduler, and sends mail inline when `PYTHONANYWHERE_DOMAIN` is present. Free accounts block outbound Gmail SMTP, so leave `MAIL_*` unset on the free tier.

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
