import atexit
import base64
import glob
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from calendar import monthrange
from contextlib import contextmanager
from datetime import date, datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(BASE_DIR, ".env"))
except ImportError:
    pass

import cv2
import numpy as np

IS_PYTHONANYWHERE = bool(os.environ.get("PYTHONANYWHERE_DOMAIN"))
if IS_PYTHONANYWHERE or os.environ.get("CV2_DISABLE_THREADS", "false").lower() == "true":
    cv2.setNumThreads(0)

from apscheduler.schedulers.background import BackgroundScheduler
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template_string,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from flask_mail import Mail, Message
from markupsafe import escape
from werkzeug.security import check_password_hash, generate_password_hash

# ======================= PATHS & CONFIG =======================
DATA_DIR = os.path.abspath(os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data")))
DB_PATH = os.path.join(DATA_DIR, "attendance.db")
DATASET_DIR = os.path.join(DATA_DIR, "dataset")
EXPORTS_DIR = os.path.join(DATA_DIR, "exports")
MODEL_PATH = os.path.join(DATA_DIR, "trainer.yml")
FACE_SIZE = (200, 200)
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "55"))
PER_PAGE = 20

app = Flask(__name__)

_env_secret = os.environ.get("SECRET_KEY")
if _env_secret:
    app.secret_key = _env_secret
else:
    app.secret_key = secrets.token_hex(32)
    print(
        "[WARNING] SECRET_KEY is not set. Using a temporary random key; "
        "set SECRET_KEY in your environment for persistent sessions."
    )

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("COOKIE_SECURE", "false").lower() == "true"

# ======================= MAIL CONFIG =======================
app.config["MAIL_SERVER"] = os.environ.get("MAIL_SERVER", "smtp.gmail.com")
app.config["MAIL_PORT"] = int(os.environ.get("MAIL_PORT", "587"))
app.config["MAIL_USE_TLS"] = os.environ.get("MAIL_USE_TLS", "true").lower() == "true"
app.config["MAIL_USERNAME"] = os.environ.get("MAIL_USERNAME", "")
app.config["MAIL_PASSWORD"] = os.environ.get("MAIL_PASSWORD", "")
app.config["MAIL_DEFAULT_SENDER"] = os.environ.get("MAIL_DEFAULT_SENDER") or os.environ.get(
    "MAIL_USERNAME", "noreply@smartscan.app"
)
mail = Mail(app)


# ======================= HELPERS =======================
def h(value):
    """HTML-escape any value interpolated into template strings."""
    return str(escape("" if value is None else value))


def j(value):
    """Safely serialize Python data for inline <script> JSON usage."""
    return json.dumps(value).replace("</", "<\\/")


def get_csrf_token():
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def csrf_input():
    return f'<input type="hidden" name="csrf_token" value="{h(get_csrf_token())}">'


def is_legacy_sha256(stored_hash):
    return (
        isinstance(stored_hash, str)
        and len(stored_hash) == 64
        and all(ch in "0123456789abcdefABCDEF" for ch in stored_hash)
    )


def verify_password(stored_hash, plain_password):
    """Verify Werkzeug hashes and transparently accept legacy SHA-256 hashes."""
    if not stored_hash or plain_password is None:
        return False, False
    if is_legacy_sha256(stored_hash):
        candidate = hashlib.sha256(plain_password.encode("utf-8")).hexdigest()
        matched = hmac.compare_digest(candidate, stored_hash.lower())
        return matched, matched
    try:
        return check_password_hash(stored_hash, plain_password), False
    except ValueError:
        return False, False


def safe_filename_part(text):
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip()).strip("_")
    return cleaned or "student"


def attendance_filter_sql(alias=""):
    prefix = f"{alias}." if alias else ""
    return f"({prefix}student_id = ? OR ({prefix}student_id IS NULL AND {prefix}student_name = ?))"


def send_mail_async(msg):
    """Send email in a background thread (or inline where threads are disabled)."""

    def _worker():
        try:
            with app.app_context():
                mail.send(msg)
        except Exception as exc:
            print(f"[Mail Error] {exc}")

    if IS_PYTHONANYWHERE:
        _worker()
    else:
        threading.Thread(target=_worker, daemon=True).start()


def decode_data_url_image(data_url):
    if not isinstance(data_url, str) or not data_url:
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    if len(data_url) > 2_000_000:
        return None
    try:
        raw = base64.b64decode(data_url, validate=False)
    except Exception:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return None
    height, width = frame.shape[:2]
    if width > 800:
        scale = 800.0 / width
        frame = cv2.resize(frame, (800, int(height * scale)))
    return frame


@app.context_processor
def inject_helpers():
    return {"csrf_token": get_csrf_token}


@app.before_request
def enforce_csrf():
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        expected = session.get("csrf_token")
        provided = (
            request.form.get("csrf_token")
            or request.headers.get("X-CSRF-Token")
            or ""
        )
        if not expected or not provided or not hmac.compare_digest(expected, provided):
            if request.path.startswith("/api/") or request.is_json:
                return jsonify({"ok": False, "error": "Invalid or missing CSRF token."}), 400
            return "Invalid or missing CSRF token. Please go back, refresh, and try again.", 400


@app.after_request
def set_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
    return response


# ======================= DATABASE =======================
@contextmanager
def db_conn():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    for directory in (DATA_DIR, DATASET_DIR, EXPORTS_DIR):
        os.makedirs(directory, exist_ok=True)
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE,
                password TEXT,
                full_name TEXT,
                email TEXT DEFAULT '',
                role TEXT DEFAULT 'student',
                status TEXT DEFAULT 'Pending',
                department TEXT DEFAULT '',
                year TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT,
                student_id INTEGER,
                date TEXT,
                time TEXT,
                entry_type TEXT DEFAULT 'auto',
                notes TEXT DEFAULT '',
                marked_by TEXT DEFAULT 'system',
                FOREIGN KEY(student_id) REFERENCES users(id)
            )"""
        )
        for col, default in (("email", "''"), ("department", "''"), ("year", "''"), ("phone", "''")):
            try:
                c.execute(f"ALTER TABLE users ADD COLUMN {col} TEXT DEFAULT {default}")
            except sqlite3.OperationalError:
                pass
        for col, default in (("entry_type", "'auto'"), ("notes", "''"), ("marked_by", "'system'")):
            try:
                c.execute(f"ALTER TABLE attendance ADD COLUMN {col} TEXT DEFAULT {default}")
            except sqlite3.OperationalError:
                pass

        # Backfill missing student_id values on legacy rows where full_name matches uniquely
        c.execute(
            """UPDATE attendance
               SET student_id = (
                   SELECT u.id FROM users u
                   WHERE LOWER(TRIM(u.full_name)) = LOWER(TRIM(attendance.student_name))
                   LIMIT 1
               )
               WHERE student_id IS NULL"""
        )

        admin_username = os.environ.get("ADMIN_USERNAME", "admin").strip() or "admin"
        existing_admin = c.execute(
            "SELECT id FROM users WHERE username = ? OR role = 'admin' LIMIT 1",
            (admin_username,),
        ).fetchone()
        if not existing_admin:
            admin_password = os.environ.get("ADMIN_PASSWORD")
            if not admin_password:
                admin_password = "admin123"
                print(
                    "[WARNING] ADMIN_PASSWORD is not set. Seeded default admin account "
                    f"'{admin_username}' with a temporary local password; set ADMIN_PASSWORD "
                    "and change it immediately before deploying publicly."
                )
            c.execute(
                """INSERT INTO users (username, password, full_name, role, status)
                   VALUES (?, ?, ?, 'admin', 'Approved')""",
                (admin_username, generate_password_hash(admin_password), "System Administrator"),
            )
        conn.commit()


init_db()

# ======================= FACE RECOGNITION =======================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()

model_lock = threading.RLock()
tracker_lock = threading.Lock()
model_loaded = False
attendance_events = {}
blink_tracker = {}


def load_model():
    global model_loaded
    with model_lock:
        if os.path.exists(MODEL_PATH):
            try:
                recognizer.read(MODEL_PATH)
                model_loaded = True
                return True
            except Exception as exc:
                print(f"[Model Load Error] {exc}")
                model_loaded = False
                return False
        model_loaded = False
        return False


def train_model():
    global model_loaded
    if not os.path.exists(DATASET_DIR):
        return False
    faces, ids = [], []
    for fname in os.listdir(DATASET_DIR):
        if not fname.lower().endswith(".jpg"):
            continue
        img_path = os.path.join(DATASET_DIR, fname)
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            match = re.search(r"_id(\d+)_", fname)
            if match:
                uid = int(match.group(1))
            else:
                parts = fname.split(".")
                if len(parts) < 3:
                    continue
                uid = int(parts[1])
            resized = cv2.resize(img, FACE_SIZE)
            faces.append(resized)
            ids.append(uid)
        except Exception:
            continue

    with model_lock:
        if faces:
            recognizer.train(faces, np.array(ids))
            recognizer.save(MODEL_PATH)
            model_loaded = True
            return True
        if os.path.exists(MODEL_PATH):
            try:
                os.remove(MODEL_PATH)
            except OSError:
                pass
        model_loaded = False
        return False


def _cleanup_trackers():
    now_ts = time.time()
    stale_blinks = [k for k, v in blink_tracker.items() if now_ts - v.get("updated", 0) > 300]
    for k in stale_blinks:
        blink_tracker.pop(k, None)
    stale_events = [k for k, v in attendance_events.items() if now_ts - v.get("ts", 0) > 300]
    for k in stale_events:
        attendance_events.pop(k, None)


load_model()


# ======================= EMAIL =======================
def mail_configured():
    return bool(app.config["MAIL_USERNAME"] and app.config["MAIL_PASSWORD"])


def send_approval_email(to_email, full_name, username):
    if not to_email or not mail_configured():
        return
    first = h((full_name or "Student").split()[0])
    msg = Message(subject="SmartScan - Account Approved", recipients=[to_email])
    msg.html = f"""<div style="font-family:Inter,Arial,sans-serif;max-width:560px;margin:auto;background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,.08)">
      <div style="background:linear-gradient(135deg,#6366f1,#a855f7);padding:40px 32px;text-align:center">
        <h1 style="color:#fff;margin:0;font-size:24px;font-weight:700">SmartScan</h1>
        <p style="color:rgba(255,255,255,.8);margin:6px 0 0;font-size:13px">Pote Patil College, Amravati</p>
      </div>
      <div style="padding:36px 32px">
        <h2 style="color:#0f172a;font-size:20px;margin:0 0 8px">Hello, {first}!</h2>
        <p style="color:#475569;font-size:14px;line-height:1.7">Your account has been <strong style="color:#22c55e">approved</strong>! Login with username: <code style="background:#e0e7ff;color:#4338ca;padding:2px 8px;border-radius:4px">{h(username)}</code></p>
        <p style="color:#94a3b8;font-size:12px;text-align:center;margin-top:20px">If you did not register, ignore this email.</p>
      </div>
    </div>"""
    send_mail_async(msg)


def send_attendance_email(to_email, full_name, att_date, att_time, entry_type="auto"):
    if not to_email or not mail_configured():
        return
    first = h((full_name or "Student").split()[0])
    entry_label = "Manual Entry" if entry_type == "manual" else "Face Recognition (Auto)"
    msg = Message(subject="SmartScan - Attendance Marked", recipients=[to_email])
    msg.html = f"""
    <div style="font-family:Inter,Arial,sans-serif;max-width:560px;margin:auto;background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,.08)">
      <div style="background:linear-gradient(135deg,#22c55e,#16a34a);padding:40px 32px;text-align:center">
        <h1 style="color:#fff;margin:0;font-size:24px;font-weight:700">SmartScan</h1>
        <p style="color:rgba(255,255,255,.8);margin:6px 0 0;font-size:13px">Pote Patil College, Amravati</p>
      </div>
      <div style="padding:36px 32px">
        <h2 style="color:#0f172a;font-size:20px;margin:0 0 8px">Hello, {first}!</h2>
        <p style="color:#475569;font-size:14px;line-height:1.7">Your attendance has been successfully recorded.</p>
        <div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:12px;padding:20px;margin:20px 0">
          <table style="width:100%;font-size:13.5px;color:#0f172a">
            <tr><td style="padding:7px 0;color:#64748b;font-weight:600">Name</td><td style="padding:7px 0;font-weight:700">{h(full_name)}</td></tr>
            <tr><td style="padding:7px 0;color:#64748b;font-weight:600">Date</td><td style="padding:7px 0;font-weight:700">{h(att_date)}</td></tr>
            <tr><td style="padding:7px 0;color:#64748b;font-weight:600">Time</td><td style="padding:7px 0;font-weight:700">{h(att_time)}</td></tr>
            <tr><td style="padding:7px 0;color:#64748b;font-weight:600">Method</td><td style="padding:7px 0;font-weight:700">{h(entry_label)}</td></tr>
          </table>
        </div>
        <div style="background:#fef9c3;border:1px solid #fde68a;border-radius:10px;padding:12px 16px;font-size:12.5px;color:#a16207;">
          <strong>Not you?</strong> Please contact the administrator immediately.
        </div>
        <p style="color:#94a3b8;font-size:12px;text-align:center;margin-top:20px">Automated message from SmartScan - Pote Patil College</p>
      </div>
    </div>"""
    send_mail_async(msg)


def send_daily_summary():
    if not mail_configured():
        print("[Daily Summary] Skipped because MAIL_USERNAME/MAIL_PASSWORD are not configured.")
        return
    today_dt = date.today()
    today_str = today_dt.strftime("%Y-%m-%d")
    today_label = today_dt.strftime("%d %B %Y")
    month_str = today_dt.strftime("%Y-%m")
    total_working = today_dt.day

    with db_conn() as db:
        students = db.execute(
            """SELECT id, full_name, email, department, year
               FROM users WHERE role='student' AND status='Approved'"""
        ).fetchall()
        for student in students:
            if not student["email"]:
                continue
            att = db.execute(
                f"SELECT time, entry_type FROM attendance WHERE {attendance_filter_sql()} AND date=? LIMIT 1",
                (student["id"], student["full_name"], today_str),
            ).fetchone()
            is_present = att is not None
            month_present = db.execute(
                f"""SELECT COUNT(DISTINCT date) FROM attendance
                    WHERE {attendance_filter_sql()} AND strftime('%Y-%m', date)=?""",
                (student["id"], student["full_name"], month_str),
            ).fetchone()[0]
            month_absent = max(0, total_working - month_present)
            pct = round(month_present / total_working * 100) if total_working else 0
            status_color = "#22c55e" if is_present else "#ef4444"
            status_label = "Present" if is_present else "Absent"
            status_bg = "#f0fdf4" if is_present else "#fef2f2"
            status_border = "#bbf7d0" if is_present else "#fca5a5"
            pct_color = "#22c55e" if pct >= 75 else "#ef4444"
            first = h((student["full_name"] or "Student").split()[0])
            warn_html = ""
            if pct < 75:
                warn_html = """<div style="background:#fef9c3;border:1px solid #fde68a;border-radius:10px;padding:12px 16px;margin-top:16px;font-size:13px;color:#a16207;">
                  <strong>Low Attendance Alert!</strong><br>Your attendance is below 75%. Please attend classes regularly.</div>"""
            entry_html = ""
            if is_present and att["time"]:
                method = "Manual Entry" if att["entry_type"] == "manual" else "Face Recognition"
                entry_html = f"""
                <tr><td style="padding:7px 0;color:#64748b;font-weight:600">Time</td><td style="padding:7px 0;font-weight:700">{h(att['time'])}</td></tr>
                <tr><td style="padding:7px 0;color:#64748b;font-weight:600">Method</td><td style="padding:7px 0;font-weight:700">{h(method)}</td></tr>"""
            msg = Message(subject=f"SmartScan Daily Summary - {today_label}", recipients=[student["email"]])
            msg.html = f"""
            <div style="font-family:Inter,Arial,sans-serif;max-width:580px;margin:auto;background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,.08)">
              <div style="background:linear-gradient(135deg,#6366f1,#a855f7);padding:36px 32px;text-align:center">
                <h1 style="color:#fff;margin:0;font-size:24px;font-weight:800">SmartScan</h1>
                <p style="color:rgba(255,255,255,.75);margin:5px 0 0;font-size:13px">Pote Patil College, Amravati</p>
                <div style="background:rgba(255,255,255,.15);border-radius:20px;display:inline-block;padding:5px 18px;margin-top:12px;font-size:13px;color:#fff;font-weight:600">Daily Summary - {h(today_label)}</div>
              </div>
              <div style="padding:32px">
                <p style="color:#475569;font-size:14px;margin:0 0 20px">Hello, <strong style="color:#0f172a">{first}</strong>. Here is your attendance summary for today.</p>
                <div style="background:{status_bg};border:1px solid {status_border};border-radius:12px;padding:18px 20px;margin-bottom:20px">
                  <table style="width:100%;font-size:13.5px;color:#0f172a">
                    <tr><td style="padding:7px 0;color:#64748b;font-weight:600">Status</td><td style="padding:7px 0;font-weight:800;color:{status_color}">{status_label}</td></tr>
                    <tr><td style="padding:7px 0;color:#64748b;font-weight:600">Date</td><td style="padding:7px 0;font-weight:700">{h(today_label)}</td></tr>
                    {entry_html}
                  </table>
                </div>
                <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:18px 20px;margin-bottom:20px">
                  <div style="font-size:12px;font-weight:700;color:#64748b;text-transform:uppercase;margin-bottom:14px">{h(today_dt.strftime('%B %Y'))} Summary</div>
                  <p style="margin:0 0 8px;font-size:13.5px">Present: <strong style="color:#15803d">{month_present}</strong> &nbsp;|&nbsp; Absent: <strong style="color:#dc2626">{month_absent}</strong> &nbsp;|&nbsp; Rate: <strong style="color:{pct_color}">{pct}%</strong></p>
                  <div style="background:#e2e8f0;border-radius:99px;height:10px;overflow:hidden"><div style="width:{pct}%;height:100%;background:{pct_color};border-radius:99px;"></div></div>
                  {warn_html}
                </div>
                <p style="color:#94a3b8;font-size:12px;text-align:center;margin-top:20px">Automated daily summary from SmartScan.</p>
              </div>
            </div>"""
            send_mail_async(msg)
    print(f"[Daily Summary] Queued for {today_label}")


# ======================= BASE TEMPLATE =======================
BASE = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<meta name="csrf-token" content="{{ csrf_token() }}">
<meta name="theme-color" content="#6366f1">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="SmartScan">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" type="image/png" sizes="192x192" href="/static/icons/icon-192.png">
<link rel="apple-touch-icon" sizes="180x180" href="/static/icons/apple-touch-icon.png">
<title>{{ title }} — SmartScan</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
<link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root {
  --sidebar-bg:#0f172a; --sidebar-w:265px; --accent:#6366f1; --accent-light:#818cf8;
  --success:#22c55e; --warning:#f59e0b; --danger:#ef4444; --card-radius:16px;
  --bg:#f1f5f9; --card-bg:#ffffff; --text-primary:#0f172a; --text-secondary:#475569;
  --text-muted:#94a3b8; --border-color:#e2e8f0; --table-hover:#f8fafc;
  --input-bg:#ffffff; --topbar-bg:#ffffff; --th-bg:#f8fafc; --code-bg:#f1f5f9;
}
[data-theme="dark"] {
  --bg:#0b1120; --card-bg:#1e293b; --text-primary:#e2e8f0; --text-secondary:#94a3b8;
  --text-muted:#64748b; --border-color:#334155; --table-hover:#263347;
  --input-bg:#1e293b; --topbar-bg:#1a2438; --th-bg:#263347; --code-bg:#0f172a;
  --sidebar-bg:#070e1a;
}
*{font-family:'Inter',sans-serif;}
html,body{background:var(--bg);margin:0;color:var(--text-primary);overflow-x:clip;-webkit-tap-highlight-color:transparent;}
button,a,.btn,.nav-link{touch-action:manipulation;}
.sidebar{background:var(--sidebar-bg);width:var(--sidebar-w);height:100vh;height:100dvh;position:fixed;top:0;left:0;display:flex;flex-direction:column;z-index:1050;box-shadow:4px 0 24px rgba(0,0,0,.3);transition:transform .3s ease;overscroll-behavior:contain;}
.sidebar.collapsed{transform:translateX(calc(-1 * var(--sidebar-w)));}
.sidebar-brand{padding:26px 22px 18px;border-bottom:1px solid rgba(255,255,255,.07);flex-shrink:0;}
.sidebar-brand .logo{display:flex;align-items:center;gap:12px;color:#fff;text-decoration:none;}
.sidebar-brand .logo .icon-wrap{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,var(--accent),#a855f7);display:flex;align-items:center;justify-content:center;font-size:19px;color:#fff;flex-shrink:0;box-shadow:0 4px 12px rgba(99,102,241,.4);}
.sidebar-brand .logo span{font-size:17px;font-weight:800;letter-spacing:-.3px;}
.sidebar-brand .logo small{display:block;font-size:9.5px;color:#64748b;font-weight:400;}
.sidebar-close-btn{display:none;margin-left:auto;background:rgba(255,255,255,.08);border:none;color:#cbd5e1;width:34px;height:34px;border-radius:9px;align-items:center;justify-content:center;font-size:16px;flex-shrink:0;cursor:pointer;}
.sidebar-nav{padding:14px 10px;flex:1;min-height:0;overflow-y:auto;-webkit-overflow-scrolling:touch;overscroll-behavior:contain;}
.nav-section-label{font-size:9.5px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:1.2px;padding:14px 12px 5px;}
.nav-link{display:flex;align-items:center;gap:10px;color:#94a3b8;padding:10px 13px;border-radius:10px;margin-bottom:2px;font-size:13px;font-weight:500;text-decoration:none;transition:all .18s;background:none;border:none;width:100%;text-align:left;cursor:pointer;}
.nav-link i{font-size:15px;width:17px;text-align:center;flex-shrink:0;}
.nav-link:hover{background:rgba(255,255,255,.06);color:#e2e8f0;}
.nav-link.active{background:linear-gradient(135deg,rgba(99,102,241,.3),rgba(168,85,247,.2));color:var(--accent-light);border:1px solid rgba(99,102,241,.3);box-shadow:0 2px 8px rgba(99,102,241,.2);}
.nav-link.green-link{color:#4ade80!important;}
.nav-link.green-link:hover{background:rgba(34,197,94,.1);}
.nav-badge{margin-left:auto;background:var(--warning);color:#fff;font-size:10px;border-radius:99px;padding:2px 7px;font-weight:700;}
.sidebar-user{padding:12px 16px;border-top:1px solid rgba(255,255,255,.07);display:flex;align-items:center;gap:10px;flex-shrink:0;}
.user-avatar{width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,var(--accent),#a855f7);display:flex;align-items:center;justify-content:center;font-size:13px;color:#fff;font-weight:700;flex-shrink:0;}
.user-info{flex:1;overflow:hidden;}
.user-info .name{font-size:12px;font-weight:600;color:#e2e8f0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.user-info .role-lbl{font-size:10px;color:#64748b;}
.sidebar-action-btn{color:#64748b;font-size:15px;text-decoration:none;padding:6px 8px;border-radius:8px;background:none;border:none;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;}
.sidebar-action-btn:hover{color:#ef4444;background:rgba(239,68,68,.12);}
.sidebar-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:1040;backdrop-filter:blur(2px);-webkit-backdrop-filter:blur(2px);}
.sidebar-overlay.show{display:block;}
.main{margin-left:var(--sidebar-w);min-height:100vh;min-height:100dvh;transition:margin-left .3s ease;display:flex;flex-direction:column;overflow-x:clip;}
.main.expanded{margin-left:0;}
.topbar{background:var(--topbar-bg);padding:13px 26px;border-bottom:1px solid var(--border-color);display:flex;align-items:center;justify-content:space-between;gap:10px;position:sticky;top:0;z-index:100;box-shadow:0 1px 4px rgba(0,0,0,.06);}
.topbar-left{display:flex;align-items:center;gap:12px;min-width:0;flex:1;}
.hamburger-btn{background:none;border:none;cursor:pointer;color:var(--text-secondary);font-size:21px;width:40px;height:40px;border-radius:10px;display:flex;align-items:center;justify-content:center;flex-shrink:0;}
.hamburger-btn:hover{background:var(--border-color);color:var(--text-primary);}
.topbar-title{font-size:16px;font-weight:700;color:var(--text-primary);min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.topbar-title small{display:block;font-size:10.5px;font-weight:400;color:var(--text-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.topbar-right{display:flex;align-items:center;gap:8px;flex-shrink:0;}
.badge-role{background:linear-gradient(135deg,var(--accent),#a855f7);color:#fff;padding:5px 11px;border-radius:20px;font-size:10.5px;font-weight:600;}
.live-dot{width:7px;height:7px;border-radius:50%;background:var(--success);animation:pulse 1.5s infinite;display:inline-block;margin-right:3px;}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.8)}}
.topbar-clock{font-size:12px;font-weight:600;color:var(--text-muted);font-variant-numeric:tabular-nums;min-width:72px;}
.notif-btn{position:relative;background:none;border:none;cursor:pointer;color:var(--text-secondary);font-size:17px;padding:6px 8px;border-radius:8px;}
.notif-btn:hover{background:var(--border-color);color:var(--text-primary);}
.notif-badge{position:absolute;top:3px;right:3px;width:8px;height:8px;background:#ef4444;border-radius:50%;border:2px solid var(--topbar-bg);display:none;}
.notif-dropdown{position:absolute;right:0;top:calc(100% + 10px);width:330px;background:var(--card-bg);border:1px solid var(--border-color);border-radius:16px;box-shadow:0 20px 40px rgba(0,0,0,.18);z-index:9999;overflow:hidden;display:none;}
.notif-dropdown.show{display:block;}
.notif-header{padding:14px 16px;border-bottom:1px solid var(--border-color);display:flex;justify-content:space-between;align-items:center;}
.notif-header h6{margin:0;font-size:12.5px;font-weight:700;color:var(--text-primary);}
.notif-item{padding:11px 16px;display:flex;align-items:center;gap:11px;border-bottom:1px solid var(--border-color);}
.notif-item:last-child{border-bottom:none;}
.notif-icon{width:32px;height:32px;border-radius:9px;background:#dcfce7;display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0;}
.notif-text strong{font-size:12px;color:var(--text-primary);font-weight:600;display:block;}
.notif-text span{font-size:10.5px;color:var(--text-muted);}
.notif-empty{padding:28px;text-align:center;color:var(--text-muted);font-size:12.5px;}
.theme-toggle{background:var(--border-color);border:none;border-radius:99px;padding:5px 11px;cursor:pointer;display:flex;align-items:center;gap:5px;font-size:12px;font-weight:600;color:var(--text-secondary);}
.page-body{padding:24px 28px;flex:1;}
.card{border:1px solid var(--border-color);border-radius:var(--card-radius);box-shadow:0 1px 3px rgba(0,0,0,.06);background:var(--card-bg);}
.stat-card{border-radius:var(--card-radius);padding:22px;position:relative;overflow:hidden;transition:transform .2s,box-shadow .2s;border:none;}
.stat-card:hover{transform:translateY(-4px);box-shadow:0 14px 35px rgba(0,0,0,.18);}
.stat-card .bg-icon{position:absolute;right:-8px;bottom:-8px;font-size:76px;opacity:.08;color:#fff;line-height:1;}
.stat-card .icon{width:44px;height:44px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:19px;margin-bottom:14px;background:rgba(255,255,255,.2);}
.stat-card .value{font-size:2.3rem;font-weight:800;line-height:1;color:#fff;}
.stat-card .label{font-size:12px;font-weight:500;margin-top:5px;color:rgba(255,255,255,.78);}
.stat-card.purple{background:linear-gradient(135deg,#6366f1,#8b5cf6);}
.stat-card.blue{background:linear-gradient(135deg,#3b82f6,#06b6d4);}
.stat-card.green{background:linear-gradient(135deg,#22c55e,#16a34a);}
.stat-card.orange{background:linear-gradient(135deg,#f59e0b,#ef4444);}
.stat-card.teal{background:linear-gradient(135deg,#14b8a6,#0891b2);}
.stat-card.rose{background:linear-gradient(135deg,#f43f5e,#e11d48);}
.table-card{border-radius:var(--card-radius);overflow:hidden;}
.table{--bs-table-bg:transparent;--bs-table-color:var(--text-primary);}
.table thead th{background:var(--th-bg);font-size:10.5px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:var(--text-muted);border:none;padding:12px 15px;}
.table td{padding:11px 15px;font-size:13px;border-color:var(--border-color);vertical-align:middle;color:var(--text-primary);}
.table tbody tr:hover{background:var(--table-hover);}
.status-badge{padding:3px 10px;border-radius:20px;font-size:10.5px;font-weight:600;display:inline-flex;align-items:center;gap:4px;}
.status-approved{background:#dcfce7;color:#15803d;}
.status-pending{background:#fef9c3;color:#a16207;}
.status-rejected{background:#fee2e2;color:#dc2626;}
.status-manual{background:#dbeafe;color:#1d4ed8;}
[data-theme="dark"] .status-approved{background:rgba(34,197,94,.15);color:#4ade80;}
[data-theme="dark"] .status-pending{background:rgba(245,158,11,.15);color:#fbbf24;}
[data-theme="dark"] .status-rejected{background:rgba(239,68,68,.15);color:#f87171;}
[data-theme="dark"] .status-manual{background:rgba(59,130,246,.15);color:#60a5fa;}
.toast-container{position:fixed;top:18px;right:18px;z-index:9999;}
.toast-custom{min-width:295px;border-radius:14px;padding:13px 15px;box-shadow:0 10px 30px rgba(0,0,0,.15);display:flex;align-items:center;gap:11px;}
.toast-success{background:#dcfce7;border-left:4px solid #22c55e;}
.toast-danger{background:#fee2e2;border-left:4px solid #ef4444;}
.toast-warning{background:#fef9c3;border-left:4px solid #f59e0b;}
.toast-info{background:#dbeafe;border-left:4px solid #3b82f6;}
.toast-text{flex:1;font-size:12.5px;font-weight:500;color:#1e293b;}
.toast-close{background:none;border:none;font-size:15px;color:#94a3b8;cursor:pointer;padding:0;line-height:1;}
.search-wrap{position:relative;}
.search-wrap .si{position:absolute;left:11px;top:50%;transform:translateY(-50%);color:var(--text-muted);font-size:13px;z-index:1;}
.search-wrap input{padding-left:34px;}
.form-control,.form-select{border-radius:10px;border:1.5px solid var(--border-color);font-size:13px;padding:10px 13px;background:var(--input-bg);color:var(--text-primary);}
.form-control:focus,.form-select:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(99,102,241,.12);background:var(--input-bg);color:var(--text-primary);}
.form-label{font-size:12px;font-weight:600;color:var(--text-secondary);margin-bottom:5px;}
.btn{border-radius:10px;font-weight:600;font-size:13px;}
.btn-primary{background:var(--accent);border-color:var(--accent);}
.btn-primary:hover{background:#4f46e5;border-color:#4f46e5;}
.btn-sm{font-size:11.5px;padding:5px 11px;}
.input-group-text{background:var(--th-bg);border:1.5px solid var(--border-color);color:var(--text-muted);}
.pw-wrap{position:relative;}
.pw-toggle{position:absolute;right:6px;top:50%;transform:translateY(-50%);background:none;border:none;color:var(--text-muted);cursor:pointer;font-size:15px;z-index:5;width:36px;height:36px;display:flex;align-items:center;justify-content:center;border-radius:8px;padding:0;}
.login-page{min-height:100vh;min-height:100dvh;background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 45%,#0f1b4c 70%,#0f172a 100%);display:flex;flex-direction:column;align-items:center;justify-content:flex-start;padding:24px;position:relative;overflow-x:clip;overflow-y:auto;}
.login-card{background:rgba(255,255,255,.97);border-radius:24px;padding:40px;width:100%;max-width:440px;box-shadow:0 30px 60px rgba(0,0,0,.4);position:relative;z-index:1;color:#0f172a;margin:auto 0;}
.login-card .form-control,.login-card .form-select{background:#ffffff;color:#0f172a;border-color:#e2e8f0;}
.login-card .form-label{color:#475569;}
.login-logo{width:58px;height:58px;border-radius:18px;background:linear-gradient(135deg,var(--accent),#a855f7);display:flex;align-items:center;justify-content:center;font-size:28px;color:#fff;margin:0 auto 20px;box-shadow:0 8px 20px rgba(99,102,241,.4);}
.camera-frame{border-radius:14px;overflow:hidden;box-shadow:0 8px 30px rgba(0,0,0,.2);position:relative;background:#0f172a;width:100%;}
.camera-frame video{display:block;width:100%;height:auto;max-height:480px;object-fit:contain;background:#0f172a;}
.camera-frame img.cam-preview{display:none;width:100%;height:auto;max-height:260px;object-fit:contain;background:#0f172a;}
.camera-frame canvas.overlay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:4;}
.camera-overlay{position:absolute;top:10px;left:10px;background:rgba(0,0,0,.65);color:#fff;padding:4px 10px;border-radius:99px;font-size:10.5px;font-weight:600;display:flex;align-items:center;gap:5px;z-index:6;backdrop-filter:blur(4px);-webkit-backdrop-filter:blur(4px);}
.camera-face-guide{position:absolute;inset:0;display:none;align-items:center;justify-content:center;pointer-events:none;z-index:3;}
.camera-face-guide .oval{width:52%;max-width:210px;aspect-ratio:3/4;border:2.5px dashed rgba(255,255,255,.7);border-radius:50%;box-shadow:0 0 0 9999px rgba(15,23,42,.22);}
.cam-status-pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:99px;font-size:11px;font-weight:600;background:var(--th-bg);color:var(--text-secondary);border:1px solid var(--border-color);}
.scan-controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;}
.cam-status-pill.ok{background:#dcfce7;color:#15803d;border-color:#bbf7d0;}
.cam-status-pill.err{background:#fee2e2;color:#dc2626;border-color:#fca5a5;}
.cam-status-pill.warn{background:#fef9c3;color:#a16207;border-color:#fde68a;}
[data-theme="dark"] .cam-status-pill.ok{background:rgba(34,197,94,.16);color:#4ade80;border-color:rgba(34,197,94,.3);}
[data-theme="dark"] .cam-status-pill.err{background:rgba(239,68,68,.16);color:#f87171;border-color:rgba(239,68,68,.3);}
[data-theme="dark"] .cam-status-pill.warn{background:rgba(245,158,11,.16);color:#fbbf24;border-color:rgba(245,158,11,.3);}
.table-responsive{-webkit-overflow-scrolling:touch;}
.cal-table{table-layout:fixed;width:100%;}
.att-day{width:100%;max-width:36px;aspect-ratio:1;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:600;margin:0 auto;}
.att-present{background:#dcfce7;color:#15803d;}
.att-absent{background:#fee2e2;color:#dc2626;}
.att-future{background:var(--th-bg);color:var(--text-muted);}
[data-theme="dark"] .att-present{background:rgba(34,197,94,.2);color:#4ade80;}
[data-theme="dark"] .att-absent{background:rgba(239,68,68,.18);color:#f87171;}
.chart-wrap{position:relative;width:100%;height:240px;}
.chart-wrap-tall{position:relative;width:100%;height:260px;}
.progress{border-radius:99px;height:8px;background:var(--border-color);}
.progress-bar{border-radius:99px;}
.footer{padding:16px 28px;border-top:1px solid var(--border-color);display:flex;align-items:center;justify-content:space-between;background:var(--card-bg);flex-wrap:wrap;gap:8px;}
.footer span{font-size:11px;color:var(--text-muted);}
code{background:var(--code-bg);color:var(--accent);padding:2px 7px;border-radius:5px;font-size:12px;}
.install-app-btn{display:none;}
.mobile-bottom-nav{display:none;}
@media print{.sidebar,.topbar,.mobile-bottom-nav,.no-print{display:none!important;}.main{margin-left:0!important;}.page-body{padding:0!important;}.card{box-shadow:none!important;}}
@media(max-width:768px){
  .sidebar{transform:translateX(calc(-1 * var(--sidebar-w)));width:min(82vw,290px);padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom);}
  .sidebar.mobile-open{transform:translateX(0);}
  .sidebar-brand{padding:18px 18px 14px;}
  .sidebar-brand .logo{gap:10px;}
  .sidebar-close-btn{display:inline-flex;}
  .main{margin-left:0!important;}
  .page-body{padding:12px 12px 18px;}
  .page-body .row.g-4{--bs-gutter-x:0.75rem;--bs-gutter-y:0.75rem;}
  .card.p-4,.card .p-4{padding:15px!important;}
  .card .p-4.pb-0{padding:15px 15px 0!important;}
  .topbar{padding:8px 12px;padding-top:calc(8px + env(safe-area-inset-top));}
  .topbar-title{font-size:15px;}
  .topbar-title small{font-size:10px;}
  .notif-btn,.theme-toggle{min-width:38px;min-height:38px;display:inline-flex;align-items:center;justify-content:center;padding:6px 10px;}
  .stat-card{padding:15px;border-radius:14px;}
  .stat-card:hover{transform:none;}
  .stat-card .icon{width:36px;height:36px;font-size:16px;margin-bottom:10px;border-radius:10px;}
  .stat-card .bg-icon{font-size:56px;right:-6px;bottom:-6px;}
  .stat-card .value{font-size:1.55rem;}
  .stat-card .label{font-size:11px;line-height:1.25;}
  .table thead th{padding:9px 10px;font-size:9.5px;white-space:nowrap;}
  .table td{padding:9px 10px;font-size:12.5px;white-space:nowrap;}
  .table td .d-flex{white-space:normal;}
  .form-control,.form-select{font-size:16px;min-height:44px;padding:10px 12px;}
  .btn-mobile-lg{min-height:44px;display:inline-flex;align-items:center;justify-content:center;}
  .scan-controls{width:100%;}
  .scan-controls .btn{flex:1 1 auto;}
  .camera-frame video{max-height:60dvh;}
  .chart-wrap{height:210px;}
  .chart-wrap-tall{height:250px;}
  .login-page{padding:14px;padding-top:calc(14px + env(safe-area-inset-top));padding-bottom:calc(20px + env(safe-area-inset-bottom));}
  .login-card{padding:24px 18px;border-radius:20px;}
  .login-logo{width:50px;height:50px;font-size:24px;margin-bottom:14px;}
  .toast-container{top:calc(12px + env(safe-area-inset-top));left:12px;right:12px;}
  .toast-custom{min-width:0;width:100%;}
  .notif-dropdown{position:fixed;right:12px;left:12px;top:calc(58px + env(safe-area-inset-top));width:auto;max-height:70dvh;overflow-y:auto;}
  .footer{padding:14px 14px calc(78px + env(safe-area-inset-bottom));font-size:10.5px;flex-direction:column;text-align:center;}
  #attPopupContainer{left:12px!important;right:12px!important;bottom:calc(74px + env(safe-area-inset-bottom))!important;}
  .mobile-bottom-nav{
    display:flex;position:fixed;left:0;right:0;bottom:0;z-index:1020;
    background:var(--topbar-bg);border-top:1px solid var(--border-color);
    padding:6px 4px calc(6px + env(safe-area-inset-bottom));
    box-shadow:0 -4px 20px rgba(0,0,0,.08);
    justify-content:space-around;align-items:stretch;
  }
  .mobile-bottom-nav a,.mobile-bottom-nav button{
    flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;
    background:none;border:none;color:var(--text-muted);text-decoration:none;
    font-size:10px;font-weight:600;padding:4px 2px;border-radius:10px;position:relative;min-height:48px;
  }
  .mobile-bottom-nav a i,.mobile-bottom-nav button i{font-size:19px;line-height:1;}
  .mobile-bottom-nav a.active{color:var(--accent);}
  .mobile-bottom-nav a.scan-fab{color:#fff;}
  .mobile-bottom-nav a.scan-fab .fab-ring{
    width:44px;height:44px;border-radius:14px;
    background:linear-gradient(135deg,var(--accent),#a855f7);
    display:flex;align-items:center;justify-content:center;
    box-shadow:0 6px 16px rgba(99,102,241,.4);margin-top:-18px;border:3px solid var(--topbar-bg);
  }
  .mobile-bottom-nav a.scan-fab span{color:var(--accent);font-weight:700;margin-top:2px;}
  .mobile-bottom-nav .mbn-badge{
    position:absolute;top:2px;right:calc(50% - 18px);
    background:var(--warning);color:#fff;font-size:9px;font-weight:700;
    min-width:16px;height:16px;padding:0 4px;border-radius:99px;
    display:flex;align-items:center;justify-content:center;border:1.5px solid var(--topbar-bg);
  }
}
@media(max-width:576px){
  .topbar-clock{display:none;}
  .btn-mobile-full{width:100%!important;}
}
@media(max-width:360px){
  .stat-card .value{font-size:1.35rem;}
  .att-day{font-size:10px;border-radius:6px;}
  .mobile-bottom-nav a,.mobile-bottom-nav button{font-size:9.5px;}
}
</style>
</head>
<body>

{% with messages = get_flashed_messages(with_categories=true) %}
{% if messages %}
<div class="toast-container" id="toastBox">
{% for cat, m in messages %}
{% set icon = '✅' if cat=='success' else ('❌' if cat=='danger' else ('⚠️' if cat=='warning' else 'ℹ️')) %}
<div class="toast-custom toast-{{cat}} mb-2">
  <span>{{icon}}</span>
  <span class="toast-text">{{m}}</span>
  <button class="toast-close" onclick="this.parentElement.remove()">×</button>
</div>
{% endfor %}
</div>
<script>setTimeout(()=>{const b=document.getElementById('toastBox');if(b){b.style.transition='opacity .4s';b.style.opacity='0';setTimeout(()=>b.remove(),400);}},4500);</script>
{% endif %}
{% endwith %}

{% if session.user_id %}
<div class="sidebar-overlay" id="sidebarOverlay" onclick="closeSidebar()"></div>

<div class="sidebar" id="sidebar">
  <div class="sidebar-brand">
    <div class="d-flex align-items-center gap-2">
      <a href="/dashboard" class="logo flex-fill" style="min-width:0">
        <div class="icon-wrap"><i class="bi bi-qr-code-scan"></i></div>
        <div style="min-width:0"><span>SmartScan</span><small>Pote Patil College • Amravati</small></div>
      </a>
      <button type="button" class="sidebar-close-btn" onclick="closeSidebar()" aria-label="Close Menu"><i class="bi bi-x-lg"></i></button>
    </div>
  </div>
  <div class="sidebar-nav">
    <div class="nav-section-label">Navigation</div>
    <a href="/dashboard" class="nav-link {{'active' if title=='Dashboard'}}"><i class="bi bi-grid-1x2-fill"></i> Dashboard</a>
    {% if session.role == 'admin' %}
    <a href="/live_scanner" class="nav-link {{'active' if title=='Scanner'}}"><i class="bi bi-camera-video-fill"></i> Live Scanner</a>
    {% endif %}
    {% if session.role == 'student' %}
    <div class="nav-section-label">My Account</div>
    <a href="/my_attendance" class="nav-link {{'active' if title=='My Attendance'}}"><i class="bi bi-calendar2-check-fill"></i> My Attendance</a>
    <a href="/profile" class="nav-link {{'active' if title=='Profile'}}"><i class="bi bi-person-circle"></i> My Profile</a>
    {% endif %}
    {% if session.role == 'admin' %}
    <div class="nav-section-label">Management</div>
    <a href="/manage_approvals" class="nav-link {{'active' if title=='Approvals'}}">
      <i class="bi bi-shield-check-fill"></i> Approvals
      {% if pending_count and pending_count > 0 %}<span class="nav-badge">{{pending_count}}</span>{% endif %}
    </a>
    <a href="/students" class="nav-link {{'active' if title=='Students'}}"><i class="bi bi-people-fill"></i> All Students</a>
    <a href="/records" class="nav-link {{'active' if title=='Records'}}"><i class="bi bi-journal-richtext"></i> Records</a>
    <a href="/manual_attendance" class="nav-link {{'active' if title=='Manual Entry'}}"><i class="bi bi-pencil-square"></i> Manual Entry</a>
    <div class="nav-section-label">Analytics</div>
    <a href="/analytics" class="nav-link {{'active' if title=='Analytics'}}"><i class="bi bi-bar-chart-line-fill"></i> Analytics</a>
    <a href="/low_attendance" class="nav-link {{'active' if title=='Low Attendance'}}"><i class="bi bi-exclamation-triangle-fill"></i> Low Attendance</a>
    <div class="nav-section-label">Utilities</div>
    <a href="/export_excel" class="nav-link green-link"><i class="bi bi-file-earmark-excel-fill"></i> Export Excel</a>
    <form method="POST" action="/retrain" class="m-0">
      <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
      <button type="submit" class="nav-link"><i class="bi bi-cpu-fill"></i> Retrain Model</button>
    </form>
    <form method="POST" action="/send_daily_summary_now" class="m-0" onsubmit="return confirm('Send daily summary email to ALL students now?')">
      <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
      <button type="submit" class="nav-link"><i class="bi bi-envelope-paper-fill"></i> Send Daily Summary</button>
    </form>
    {% endif %}
    <button type="button" class="nav-link install-app-btn" data-install-app><i class="bi bi-phone-fill"></i> Install Mobile App</button>
  </div>
  <div class="sidebar-user">
    <div class="user-avatar">{{ (session.username or 'U')[0].upper() }}</div>
    <div class="user-info">
      <div class="name">{{ session.full_name or session.username }}</div>
      <div class="role-lbl">{{ session.role | capitalize }}</div>
    </div>
    <a href="/profile" class="sidebar-action-btn me-1" title="Profile"><i class="bi bi-person"></i></a>
    <form method="POST" action="/logout" class="m-0">
      <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
      <button type="submit" class="sidebar-action-btn" title="Logout"><i class="bi bi-box-arrow-right"></i></button>
    </form>
  </div>
</div>

<div class="main" id="mainContent">
  <div class="topbar no-print">
    <div class="topbar-left">
      <button class="hamburger-btn" onclick="toggleSidebar()" title="Toggle Sidebar"><i class="bi bi-list"></i></button>
      <div class="topbar-title">{{ title }}<small>{{ now.strftime('%A, %d %B %Y') }}</small></div>
    </div>
    <div class="topbar-right">
      <span class="topbar-clock" id="liveClock"></span>
      <span class="d-none d-md-flex align-items-center"><span class="live-dot"></span><small style="font-size:11px;color:var(--text-muted)">Online</small></span>
      <div class="position-relative">
        <button class="notif-btn" onclick="toggleNotif()" title="Recent Activity">
          <i class="bi bi-bell-fill"></i>
          <span class="notif-badge" id="notifBadge"></span>
        </button>
        <div class="notif-dropdown" id="notifDropdown">
          <div class="notif-header">
            <h6><i class="bi bi-activity me-1"></i>Recent Activity</h6>
            <small style="font-size:10.5px;color:var(--text-muted)" id="notifTime">Loading...</small>
          </div>
          <div id="notifList"><div class="notif-empty">Loading...</div></div>
        </div>
      </div>
      <button class="theme-toggle" onclick="toggleTheme()" id="themeBtn"><i class="bi bi-moon-fill"></i></button>
      <span class="badge-role d-none d-md-inline"><i class="bi bi-person-fill me-1"></i>{{ session.role | capitalize }}</span>
    </div>
  </div>
  <div class="page-body">{{ content | safe }}</div>
  <div class="footer no-print">
    <span><i class="bi bi-buildings me-1"></i>Pote Patil College of Engineering, Amravati</span>
    <span>SmartScan v2.1 &nbsp;|&nbsp; Cloud-Ready Face Recognition Attendance</span>
  </div>
</div>

<nav class="mobile-bottom-nav no-print" aria-label="Mobile Navigation">
  <a href="/dashboard" class="{{'active' if title=='Dashboard'}}"><i class="bi bi-grid-1x2-fill"></i><span>Home</span></a>
  {% if session.role == 'admin' %}
  <a href="/manage_approvals" class="{{'active' if title=='Approvals'}}">
    <i class="bi bi-shield-check-fill"></i><span>Approvals</span>
    {% if pending_count and pending_count > 0 %}<span class="mbn-badge">{{pending_count}}</span>{% endif %}
  </a>
  <a href="/live_scanner" class="scan-fab {{'active' if title=='Scanner'}}">
    <div class="fab-ring"><i class="bi bi-camera-video-fill"></i></div><span>Scan</span>
  </a>
  <a href="/records" class="{{'active' if title=='Records'}}"><i class="bi bi-journal-richtext"></i><span>Records</span></a>
  {% else %}
  <a href="/my_attendance" class="{{'active' if title=='My Attendance'}}"><i class="bi bi-calendar2-check-fill"></i><span>Attendance</span></a>
  <a href="/profile" class="{{'active' if title=='Profile'}}"><i class="bi bi-person-circle"></i><span>Profile</span></a>
  {% endif %}
  <button type="button" onclick="toggleSidebar()" aria-label="More Menu"><i class="bi bi-list"></i><span>Menu</span></button>
</nav>
{% else %}
{{ content | safe }}
{% endif %}

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.2/dist/chart.umd.min.js"></script>
<script>
function getCsrfToken(){
  const m=document.querySelector('meta[name="csrf-token"]');
  return m ? m.content : '';
}
function escapeHtml(s){
  const div=document.createElement('div');
  div.textContent = s == null ? '' : String(s);
  return div.innerHTML;
}
function updateClock(){
  const n=new Date();
  const el=document.getElementById('liveClock');
  if(el) el.textContent=n.toLocaleTimeString('en-IN',{hour:'2-digit',minute:'2-digit',second:'2-digit'});
}
setInterval(updateClock,1000); updateClock();
(function(){
  const t=localStorage.getItem('smartscan-theme')||'light';
  document.documentElement.setAttribute('data-theme',t);
})();
function updateThemeBtn(){
  const btn=document.getElementById('themeBtn');
  const dark=document.documentElement.getAttribute('data-theme')==='dark';
  const meta=document.querySelector('meta[name="theme-color"]');
  if(meta) meta.setAttribute('content', dark ? '#0f172a' : '#6366f1');
  if(!btn) return;
  btn.innerHTML=dark?'<i class="bi bi-sun-fill"></i>':'<i class="bi bi-moon-fill"></i>';
}
updateThemeBtn();
function toggleTheme(){
  const curr=document.documentElement.getAttribute('data-theme');
  const next=curr==='dark'?'light':'dark';
  document.documentElement.setAttribute('data-theme',next);
  localStorage.setItem('smartscan-theme',next);
  updateThemeBtn();
}
let sidebarCollapsed=false;
function toggleSidebar(){
  const s=document.getElementById('sidebar');
  const m=document.getElementById('mainContent');
  const o=document.getElementById('sidebarOverlay');
  if(!s) return;
  if(window.innerWidth<=768){
    const open = s.classList.toggle('mobile-open');
    o.classList.toggle('show', open);
    document.body.style.overflow = open ? 'hidden' : '';
  } else {
    sidebarCollapsed=!sidebarCollapsed;
    s.classList.toggle('collapsed',sidebarCollapsed);
    m.classList.toggle('expanded',sidebarCollapsed);
  }
}
function closeSidebar(){
  const s=document.getElementById('sidebar');
  const o=document.getElementById('sidebarOverlay');
  if(s) s.classList.remove('mobile-open');
  if(o) o.classList.remove('show');
  document.body.style.overflow = '';
}
document.addEventListener('keydown',(e)=>{
  if(e.key==='Escape') closeSidebar();
});
window.addEventListener('resize',()=>{
  if(window.innerWidth>768){
    const o=document.getElementById('sidebarOverlay');
    const s=document.getElementById('sidebar');
    if(s) s.classList.remove('mobile-open');
    if(o) o.classList.remove('show');
    document.body.style.overflow = '';
  }
});
const SmartCam = {
  isInAppBrowser(){
    return /FBAN|FBAV|Instagram|WhatsApp|Line\\/|MicroMessenger|wv\\)/i.test(navigator.userAgent || '');
  },
  isSupported(){
    return !!(navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === 'function');
  },
  async queryPermission(){
    try {
      if(navigator.permissions && typeof navigator.permissions.query === 'function'){
        const res = await navigator.permissions.query({ name: 'camera' });
        return res.state || 'unknown';
      }
    } catch(_){}
    return 'unknown';
  },
  describeError(err){
    const name = (err && err.name) || '';
    const isIos = /iphone|ipad|ipod/i.test(navigator.userAgent || '');
    const isAndroid = /android/i.test(navigator.userAgent || '');
    if(!window.isSecureContext){
      return {
        title: 'HTTPS Required for Mobile Camera',
        detail: 'Mobile browsers block live camera on plain HTTP (except localhost). Open SmartScan over HTTPS (for example https://vai18bhav.pythonanywhere.com/) to enable camera access.',
        canRetry: false,
        kind: 'warning'
      };
    }
    if(SmartCam.isInAppBrowser()){
      return {
        title: 'Open in ' + (isIos ? 'Safari' : 'Chrome'),
        detail: 'In-app browsers (WhatsApp, Instagram, etc.) often block camera access. Open this link in ' + (isIos ? 'Safari' : 'Chrome') + ' and allow Camera permission.',
        canRetry: true,
        kind: 'warning'
      };
    }
    if(name === 'NotSupportedError'){
      return {
        title: 'Camera Not Supported',
        detail: 'This browser does not support live camera access. Please update or open SmartScan in Chrome (Android) or Safari (iPhone/iPad).',
        canRetry: false,
        kind: 'warning'
      };
    }
    if(name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError'){
      let guide = 'Allow Camera permission in your browser site settings, then tap Retry.';
      if(isIos){
        guide = 'On iPhone/iPad: tap the AA / Page Settings icon in Safari’s address bar → Website Settings → Camera → Allow (or iOS Settings → Safari → Camera → Allow). Then tap Retry.';
      } else if(isAndroid){
        guide = 'On Android: tap the lock / tune icon next to the URL → Permissions → Camera → Allow. If installed as an app, open Phone Settings → Apps → SmartScan/Chrome → Permissions → Camera → Allow. Then tap Retry.';
      }
      return { title: 'Camera Permission Blocked', detail: guide, canRetry: true, kind: 'danger' };
    }
    if(name === 'NotFoundError' || name === 'DevicesNotFoundError'){
      return { title: 'No Camera Found', detail: 'No usable camera was detected. Try switching Front/Rear camera or check device permissions.', canRetry: true, kind: 'warning' };
    }
    if(name === 'NotReadableError' || name === 'TrackStartError'){
      return { title: 'Camera Currently Busy', detail: 'Another app or tab is using the camera. Close other camera apps and tap Retry.', canRetry: true, kind: 'warning' };
    }
    if(name === 'AbortError'){
      return { title: 'Camera Interrupted', detail: 'The camera could not finish starting. Tap Retry to open it again.', canRetry: true, kind: 'warning' };
    }
    return { title: 'Unable to Open Camera', detail: (err && err.message) ? err.message : 'Unexpected camera error. Tap Retry.', canRetry: true, kind: 'danger' };
  },
  wait(ms){ return new Promise(r => setTimeout(r, ms)); },
  stopStream(stream, videoEl){
    if(stream){
      stream.getTracks().forEach(t => { try { t.stop(); } catch(_){} });
    }
    if(videoEl){
      try { videoEl.pause(); } catch(_){}
      videoEl.srcObject = null;
    }
  },
  async openStream(facingMode, idealW, idealH){
    if(!window.isSecureContext){
      const e = new Error('Camera requires HTTPS or localhost.');
      e.name = 'SecurityError';
      throw e;
    }
    if(!SmartCam.isSupported()){
      const e = new Error('Live camera API unavailable in this browser.');
      e.name = 'NotSupportedError';
      throw e;
    }
    const attempts = [
      { video: { facingMode: { ideal: facingMode }, width: { ideal: idealW }, height: { ideal: idealH } }, audio: false },
      { video: { facingMode: { ideal: facingMode } }, audio: false },
      { video: true, audio: false }
    ];
    let lastErr = null;
    for(const constraints of attempts){
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch(err){
        lastErr = err;
        const n = (err && err.name) || '';
        if(n === 'NotAllowedError' || n === 'PermissionDeniedError' || n === 'SecurityError'){
          throw err;
        }
      }
    }
    throw lastErr || new Error('Unable to access camera.');
  },
  getActualFacing(stream, fallback){
    try {
      const track = stream && stream.getVideoTracks && stream.getVideoTracks()[0];
      const settings = track && track.getSettings ? track.getSettings() : null;
      if(settings && (settings.facingMode === 'user' || settings.facingMode === 'environment')){
        return settings.facingMode;
      }
    } catch(_){}
    return fallback;
  },
  async attachVideo(videoEl, stream, actualFacing){
    videoEl.setAttribute('playsinline', '');
    videoEl.setAttribute('webkit-playsinline', '');
    videoEl.setAttribute('autoplay', '');
    videoEl.setAttribute('muted', '');
    videoEl.muted = true;
    videoEl.playsInline = true;
    videoEl.srcObject = stream;
    videoEl.style.transform = actualFacing === 'user' ? 'scaleX(-1)' : 'none';
    await new Promise((resolve) => {
      let done = false;
      const finish = () => { if(!done){ done = true; resolve(); } };
      if(videoEl.readyState >= 1) return finish();
      videoEl.addEventListener('loadedmetadata', finish, { once: true });
      setTimeout(finish, 1500);
    });
    await videoEl.play();
  }
};
let notifOpen=false;
function toggleNotif(){
  const dd=document.getElementById('notifDropdown');
  if(!dd) return;
  notifOpen=!notifOpen;
  dd.classList.toggle('show',notifOpen);
  if(notifOpen) loadNotifications();
}
document.addEventListener('click',(e)=>{
  if(!e.target.closest('.notif-btn')&&!e.target.closest('.notif-dropdown')){
    const dd=document.getElementById('notifDropdown');
    if(dd){dd.classList.remove('show');notifOpen=false;}
  }
});
function loadNotifications(){
  const ts=document.getElementById('notifTime');
  if(ts) ts.textContent='Updated just now';
  fetch('/api/notifications').then(r=>r.json()).then(data=>{
    const list=document.getElementById('notifList');
    const badge=document.getElementById('notifBadge');
    if(!list) return;
    if(!data.length){
      list.innerHTML='<div class="notif-empty">No recent activity</div>';
      if(badge) badge.style.display='none';
      return;
    }
    if(badge) badge.style.display='block';
    list.innerHTML=data.map(n=>`
      <div class="notif-item">
        <div class="notif-icon">${n.entry_type==='manual'?'✏️':'📸'}</div>
        <div class="notif-text">
          <strong>${escapeHtml(n.student_name)}</strong>
          <span>${escapeHtml(n.time)} &bull; ${escapeHtml(n.date)} &bull; ${n.entry_type==='manual'?'Manual':'Auto-scan'}</span>
        </div>
      </div>`).join('');
  }).catch(()=>{
    const list=document.getElementById('notifList');
    if(list) list.innerHTML='<div class="notif-empty">Unable to load</div>';
  });
}
if(document.getElementById('notifBadge')){
  fetch('/api/notifications').then(r=>r.json()).then(data=>{
    if(data.length){const b=document.getElementById('notifBadge');if(b)b.style.display='block';}
  }).catch(()=>{});
  setInterval(()=>{if(notifOpen)loadNotifications();},20000);
}
function togglePw(id){
  const inp=document.getElementById(id);
  const btn=document.querySelector(`[data-toggle-pw="${id}"]`);
  if(!inp) return;
  if(inp.type==='password'){inp.type='text';if(btn)btn.innerHTML='<i class="bi bi-eye-slash"></i>';}
  else{inp.type='password';if(btn)btn.innerHTML='<i class="bi bi-eye"></i>';}
}
document.querySelectorAll('.sidebar-nav a.nav-link').forEach(link=>{
  link.addEventListener('click',()=>{ if(window.innerWidth<=768) closeSidebar(); });
});
if('serviceWorker' in navigator){
  window.addEventListener('load',()=>{
    navigator.serviceWorker.register('/sw.js',{scope:'/'}).catch(()=>{});
  });
}
let deferredInstallPrompt=null;
const isStandalone=window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone===true;
const isIos=/iphone|ipad|ipod/i.test(navigator.userAgent);
function showInstallButtons(){
  if(isStandalone) return;
  document.querySelectorAll('[data-install-app]').forEach(btn=>{ btn.style.display='flex'; });
}
window.addEventListener('beforeinstallprompt',(e)=>{
  e.preventDefault();
  deferredInstallPrompt=e;
  showInstallButtons();
});
window.addEventListener('appinstalled',()=>{
  deferredInstallPrompt=null;
  document.querySelectorAll('[data-install-app]').forEach(btn=>{ btn.style.display='none'; });
});
if(isIos && !isStandalone){ showInstallButtons(); }
document.addEventListener('click',async(e)=>{
  const btn=e.target.closest('[data-install-app]');
  if(!btn) return;
  if(deferredInstallPrompt){
    if(window.innerWidth<=768) closeSidebar();
    deferredInstallPrompt.prompt();
    await deferredInstallPrompt.userChoice;
    deferredInstallPrompt=null;
    btn.style.display='none';
  } else if(isIos){
    alert('To install SmartScan on iPhone/iPad:\\n1. Tap the Share button in Safari.\\n2. Tap "Add to Home Screen".\\n3. Tap "Add".');
  } else {
    alert('To install SmartScan:\\nOpen your browser menu and tap "Install app" or "Add to Home screen".');
  }
});
</script>
{{ scripts | safe }}
</body>
</html>"""


def render(title, content, scripts=""):
    with db_conn() as db:
        pending_count = db.execute(
            "SELECT COUNT(*) FROM users WHERE status='Pending' AND role='student'"
        ).fetchone()[0]
    return render_template_string(
        BASE, title=title, content=content, scripts=scripts, pending_count=pending_count, now=datetime.now()
    )


# ======================= PWA, HEALTH & API =======================
@app.route("/manifest.webmanifest")
def web_manifest():
    return send_from_directory(
        os.path.join(BASE_DIR, "static"),
        "manifest.webmanifest",
        mimetype="application/manifest+json",
    )


@app.route("/sw.js")
def service_worker():
    response = send_from_directory(
        os.path.join(BASE_DIR, "static"),
        "sw.js",
        mimetype="application/javascript",
    )
    response.headers["Service-Worker-Allowed"] = "/"
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok", "model_loaded": model_loaded}), 200


@app.route("/api/notifications")
def api_notifications():
    if "user_id" not in session:
        return jsonify([]), 401
    with db_conn() as db:
        if session.get("role") == "admin":
            logs = db.execute(
                "SELECT student_name, date, time, entry_type FROM attendance ORDER BY id DESC LIMIT 8"
            ).fetchall()
        else:
            logs = db.execute(
                f"""SELECT student_name, date, time, entry_type FROM attendance
                    WHERE {attendance_filter_sql()} ORDER BY id DESC LIMIT 8""",
                (session["user_id"], session.get("full_name", "")),
            ).fetchall()
    return jsonify([dict(l) for l in logs])


@app.route("/api/attendance_event")
def api_attendance_event():
    if "user_id" not in session:
        return jsonify({"error": "Authentication required."}), 401
    if session.get("role") != "admin":
        return jsonify({"error": "Admin access required."}), 403
    new_events = []
    with tracker_lock:
        _cleanup_trackers()
        for uid, ev in list(attendance_events.items()):
            if ev.get("new"):
                new_events.append(
                    {"name": ev["name"], "date": ev["date"], "time": ev["time"]}
                )
                attendance_events[uid]["new"] = False
    return jsonify(new_events)


# ======================= AUTH =======================
@app.route("/")
@app.route("/login")
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    content = f"""
    <div class="login-page">
      <div class="login-card">
        <div class="login-logo"><i class="bi bi-qr-code-scan"></i></div>
        <h4 class="text-center mb-1" style="font-weight:800;color:#0f172a">Welcome Back</h4>
        <p class="text-center mb-4" style="font-size:13px;color:#64748b">Sign in to SmartScan Attendance</p>
        <form action="/do_login" method="POST">
          {csrf_input()}
          <div class="mb-3">
            <label class="form-label">Username / Roll No</label>
            <div class="input-group">
              <span class="input-group-text" style="border-radius:10px 0 0 10px;border-right:0"><i class="bi bi-person"></i></span>
              <input type="text" name="un" class="form-control" placeholder="Enter username" style="border-left:0;border-radius:0 10px 10px 0" required autofocus>
            </div>
          </div>
          <div class="mb-4">
            <label class="form-label">Password</label>
            <div class="input-group pw-wrap">
              <span class="input-group-text" style="border-radius:10px 0 0 10px;border-right:0"><i class="bi bi-lock"></i></span>
              <input type="password" name="pw" id="loginPw" class="form-control" placeholder="Enter password" style="border-left:0;border-radius:0 10px 10px 0;padding-right:40px" required>
              <button type="button" class="pw-toggle" data-toggle-pw="loginPw" style="right:6px" onclick="togglePw('loginPw')"><i class="bi bi-eye"></i></button>
            </div>
          </div>
          <button class="btn btn-primary w-100 py-2 btn-mobile-lg" style="font-size:14px;font-weight:700">Sign In &nbsp;<i class="bi bi-arrow-right"></i></button>
        </form>
        <div class="mt-4 text-center" style="font-size:12.5px;color:#64748b">
          New student? <a href="/student_register" style="color:#6366f1;font-weight:600">Register here →</a>
        </div>
        <button type="button" class="btn btn-outline-primary w-100 mt-3 install-app-btn align-items-center justify-content-center gap-2" data-install-app>
          <i class="bi bi-phone-fill"></i>Install SmartScan App
        </button>
      </div>
    </div>"""
    return render_template_string(
        BASE, title="Login", content=content, scripts="", pending_count=0, now=datetime.now()
    )


@app.route("/do_login", methods=["POST"])
def do_login():
    un = (request.form.get("un") or "").strip()
    pw = request.form.get("pw") or ""
    with db_conn() as db:
        user = db.execute("SELECT * FROM users WHERE username=?", (un,)).fetchone()
        if user:
            ok, needs_upgrade = verify_password(user["password"], pw)
            if ok:
                if needs_upgrade:
                    db.execute(
                        "UPDATE users SET password=? WHERE id=?",
                        (generate_password_hash(pw), user["id"]),
                    )
                    db.commit()
                if user["status"] == "Pending":
                    flash("Your account is awaiting admin approval.", "warning")
                    return redirect(url_for("login"))
                if user["status"] == "Rejected":
                    flash("Your registration was rejected. Contact the administrator.", "danger")
                    return redirect(url_for("login"))
                session.clear()
                session.update(
                    {
                        "user_id": user["id"],
                        "username": user["username"],
                        "role": user["role"],
                        "full_name": user["full_name"],
                        "csrf_token": secrets.token_urlsafe(32),
                    }
                )
                first_name = (user["full_name"] or user["username"]).split()[0]
                flash(f"Welcome back, {first_name}!", "success")
                return redirect(url_for("dashboard"))
    flash("Invalid username or password.", "danger")
    return redirect(url_for("login"))


@app.route("/student_register")
def student_register():
    content = """
    <div class="login-page">
      <div class="login-card" style="max-width:560px">
        <div class="login-logo" style="background:linear-gradient(135deg,#22c55e,#16a34a)"><i class="bi bi-person-plus-fill"></i></div>
        <h4 class="text-center mb-1" style="font-weight:800;color:#0f172a">Student Registration</h4>
        <p class="text-center mb-4" style="font-size:12.5px;color:#64748b">Capture 30 face samples using your browser camera</p>
        <form id="registerForm">
          <div class="row g-3">
            <div class="col-12">
              <label class="form-label">Full Name</label>
              <input type="text" id="fname" class="form-control" placeholder="e.g. Rahul Sharma" required>
            </div>
            <div class="col-md-6">
              <label class="form-label">Roll No / Username</label>
              <input type="text" id="un" class="form-control" placeholder="e.g. CS2024001" required>
            </div>
            <div class="col-md-6">
              <label class="form-label">Department</label>
              <select id="dept" class="form-select">
                <option value="">Select Dept</option>
                <option>Computer Science</option>
                <option>Information Technology</option>
                <option>Electronics</option>
                <option>Mechanical</option>
                <option>Civil</option>
              </select>
            </div>
            <div class="col-md-6">
              <label class="form-label">Year</label>
              <select id="year" class="form-select">
                <option value="">Select Year</option>
                <option>1st Year</option>
                <option>2nd Year</option>
                <option>3rd Year</option>
                <option>4th Year</option>
              </select>
            </div>
            <div class="col-md-6">
              <label class="form-label">Phone <span style="color:#94a3b8;font-weight:400">(optional)</span></label>
              <input type="tel" id="phone" class="form-control" placeholder="9XXXXXXXXX">
            </div>
            <div class="col-12">
              <label class="form-label">Email <span style="color:#94a3b8;font-weight:400">(optional)</span></label>
              <input type="email" id="email" class="form-control" placeholder="student@example.com">
            </div>
            <div class="col-12">
              <label class="form-label">Password</label>
              <div class="pw-wrap">
                <input type="password" id="regPw" class="form-control" placeholder="Min 6 characters" minlength="6" style="padding-right:40px" required>
                <button type="button" class="pw-toggle" data-toggle-pw="regPw" onclick="togglePw('regPw')"><i class="bi bi-eye"></i></button>
              </div>
            </div>
          </div>

          <div class="mt-3 p-3 rounded-3" style="background:#f8fafc;border:1px solid #e2e8f0">
            <div class="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-2">
              <span style="font-size:12px;font-weight:700;color:#334155"><i class="bi bi-camera-fill me-1"></i>Face Capture</span>
              <div class="d-flex align-items-center gap-2">
                <span id="regCamStatus" class="cam-status-pill">Ready</span>
                <span id="captureCount" style="font-size:11.5px;font-weight:700;color:#6366f1">0 / 30</span>
              </div>
            </div>
            <div id="regCamError" class="alert py-2 px-3 mb-2" style="display:none;font-size:12px">
              <strong id="regCamErrorTitle" class="d-block mb-1"></strong>
              <span id="regCamErrorDetail"></span>
              <div class="mt-2 d-flex gap-2 flex-wrap">
                <button type="button" id="retryRegCamBtn" class="btn btn-sm btn-outline-danger"><i class="bi bi-arrow-clockwise me-1"></i>Retry Camera</button>
              </div>
            </div>
            <div class="camera-frame mb-2" style="min-height:200px;display:flex;align-items:center;justify-content:center">
              <div class="camera-face-guide" id="regFaceGuide"><div class="oval"></div></div>
              <video id="regVideo" autoplay playsinline webkit-playsinline muted style="display:none;max-height:300px"></video>
              <img id="regPreview" class="cam-preview" alt="Captured preview">
              <div id="regCamHint" style="color:#94a3b8;font-size:12px;padding:28px 18px;text-align:center">
                <i class="bi bi-camera-video fs-2 d-block mb-2"></i>
                Tap <strong>Start Camera &amp; Capture</strong> below.<br>Allow camera access when prompted and look straight ahead.
              </div>
            </div>
            <div class="progress mb-2" style="height:8px;background:#e2e8f0">
              <div id="captureBar" class="progress-bar bg-success" style="width:0%"></div>
            </div>
            <div class="d-flex gap-2 flex-wrap">
              <button type="button" id="startCaptureBtn" class="btn btn-primary btn-sm flex-fill btn-mobile-lg">
                <i class="bi bi-camera-fill me-1"></i>Start Camera &amp; Capture
              </button>
              <button type="button" id="switchRegCamBtn" class="btn btn-outline-secondary btn-sm btn-mobile-lg" title="Switch Front / Rear Camera">
                <i class="bi bi-arrow-repeat me-1"></i><span id="regCamLabel">Front</span>
              </button>
              <button type="button" id="retakeBtn" class="btn btn-outline-secondary btn-sm btn-mobile-lg" style="display:none">
                <i class="bi bi-arrow-counterclockwise me-1"></i>Retake
              </button>
            </div>
            <div class="mt-2 pt-2 border-top d-flex align-items-center justify-content-between flex-wrap gap-2" style="border-color:#e2e8f0!important">
              <small style="font-size:11px;color:#64748b">Or use phone camera / gallery (min 5 photos):</small>
              <div class="d-flex gap-2">
                <input type="file" id="nativeCamInput" accept="image/*" capture="user" class="d-none">
                <input type="file" id="galleryInput" accept="image/*" multiple class="d-none">
                <button type="button" id="nativeCamBtn" class="btn btn-outline-primary btn-sm"><i class="bi bi-camera me-1"></i>Take Photo</button>
                <button type="button" id="galleryBtn" class="btn btn-outline-secondary btn-sm"><i class="bi bi-images me-1"></i>Photos</button>
              </div>
            </div>
          </div>

          <div id="regAlert" class="alert mt-3 mb-0" style="display:none;font-size:12.5px"></div>

          <button type="submit" id="submitRegBtn" class="btn btn-success w-100 py-2 mt-3 btn-mobile-lg" style="font-size:14px;font-weight:700" disabled>
            <i class="bi bi-person-check me-2"></i>Complete Registration
          </button>
        </form>
        <div class="mt-3 text-center" style="font-size:12.5px;color:#64748b">
          Already registered? <a href="/login" style="color:#6366f1;font-weight:600">Sign in</a>
        </div>
      </div>
    </div>"""
    scripts = """<script>
    let regStream = null;
    let regFacingMode = 'user';
    let regActualFacing = 'user';
    let capturedFrames = [];
    let captureTimer = null;
    let startDelayTimer = null;
    let regBusy = false;
    const TARGET_FRAMES = 30;
    const MIN_FRAMES = 5;

    const video = document.getElementById('regVideo');
    const previewImg = document.getElementById('regPreview');
    const hint = document.getElementById('regCamHint');
    const faceGuide = document.getElementById('regFaceGuide');
    const statusPill = document.getElementById('regCamStatus');
    const countEl = document.getElementById('captureCount');
    const barEl = document.getElementById('captureBar');
    const startBtn = document.getElementById('startCaptureBtn');
    const switchCamBtn = document.getElementById('switchRegCamBtn');
    const regCamLabel = document.getElementById('regCamLabel');
    const retakeBtn = document.getElementById('retakeBtn');
    const submitBtn = document.getElementById('submitRegBtn');
    const alertBox = document.getElementById('regAlert');
    const camErrorBox = document.getElementById('regCamError');
    const camErrorTitle = document.getElementById('regCamErrorTitle');
    const camErrorDetail = document.getElementById('regCamErrorDetail');
    const retryRegCamBtn = document.getElementById('retryRegCamBtn');
    const nativeCamInput = document.getElementById('nativeCamInput');
    const galleryInput = document.getElementById('galleryInput');
    const nativeCamBtn = document.getElementById('nativeCamBtn');
    const galleryBtn = document.getElementById('galleryBtn');

    function setRegStatus(text, cls){
      statusPill.textContent = text;
      statusPill.className = 'cam-status-pill' + (cls ? ' ' + cls : '');
    }
    function showRegAlert(msg, kind){
      alertBox.className = 'alert mt-3 mb-0 alert-' + kind;
      alertBox.textContent = msg;
      alertBox.style.display = 'block';
    }
    function showRegCamError(info){
      camErrorBox.className = 'alert py-2 px-3 mb-2 alert-' + (info.kind || 'danger');
      camErrorTitle.textContent = info.title;
      camErrorDetail.textContent = info.detail;
      retryRegCamBtn.style.display = info.canRetry === false ? 'none' : 'inline-flex';
      camErrorBox.style.display = 'block';
    }
    function hideRegCamError(){
      camErrorBox.style.display = 'none';
    }
    function updateProgress(){
      const n = capturedFrames.length;
      countEl.textContent = `${n} / ${TARGET_FRAMES}`;
      barEl.style.width = `${Math.min(100, Math.round((n / TARGET_FRAMES) * 100))}%`;
      submitBtn.disabled = n < MIN_FRAMES;
      retakeBtn.style.display = n > 0 ? 'inline-flex' : 'none';
    }
    function stopRegCamera(keepPreview){
      if(startDelayTimer){ clearTimeout(startDelayTimer); startDelayTimer = null; }
      if(captureTimer){ clearInterval(captureTimer); captureTimer = null; }
      faceGuide.style.display = 'none';
      const s = regStream;
      regStream = null;
      SmartCam.stopStream(s, video);
      if(!keepPreview){
        video.style.display = 'none';
      }
    }
    window.addEventListener('beforeunload', () => stopRegCamera(false));
    document.addEventListener('visibilitychange', () => {
      if(document.hidden && regStream){
        stopRegCamera(false);
        previewImg.style.display = capturedFrames.length ? 'block' : 'none';
        hint.style.display = capturedFrames.length ? 'none' : 'block';
        startBtn.disabled = false;
        startBtn.innerHTML = '<i class="bi bi-camera-fill me-1"></i>Start Camera &amp; Capture';
        setRegStatus('Paused', 'warn');
        updateProgress();
      }
    });

    (async () => {
      if(!window.isSecureContext){
        setRegStatus('HTTPS needed', 'warn');
        showRegCamError(SmartCam.describeError({ name: 'SecurityError' }));
      } else if(SmartCam.isInAppBrowser()){
        setRegStatus('In-app browser', 'warn');
        showRegCamError(SmartCam.describeError({ name: 'Unknown' }));
      } else {
        const perm = await SmartCam.queryPermission();
        if(perm === 'denied'){
          setRegStatus('Blocked', 'err');
          showRegCamError(SmartCam.describeError({ name: 'NotAllowedError' }));
        } else if(perm === 'granted'){
          setRegStatus('Allowed', 'ok');
        }
      }
    })();

    async function startCapture(){
      if(regBusy) return;
      regBusy = true;
      alertBox.style.display = 'none';
      hideRegCamError();
      stopRegCamera(false);
      await SmartCam.wait(120);

      capturedFrames = [];
      updateProgress();
      previewImg.style.display = 'none';
      startBtn.disabled = true;
      startBtn.innerHTML = '<i class="bi bi-camera-fill me-1"></i>Starting...';
      switchCamBtn.disabled = true;
      setRegStatus('Requesting...', 'warn');

      try {
        regStream = await SmartCam.openStream(regFacingMode, 640, 480);
        regActualFacing = SmartCam.getActualFacing(regStream, regFacingMode);
        const track = regStream.getVideoTracks()[0];
        if(track){
          track.addEventListener('ended', () => {
            if(regStream){
              stopRegCamera(false);
              if(capturedFrames.length < MIN_FRAMES){
                hint.style.display = 'block';
                setRegStatus('Interrupted', 'warn');
                showRegAlert('Camera stopped unexpectedly. Tap Start Camera & Capture to resume.', 'warning');
              }
              startBtn.disabled = false;
              switchCamBtn.disabled = false;
            }
          });
        }
        await SmartCam.attachVideo(video, regStream, regActualFacing);
        hint.style.display = 'none';
        video.style.display = 'block';
        faceGuide.style.display = 'flex';
        setRegStatus('Active (' + (regActualFacing === 'user' ? 'Front' : 'Rear') + ')', 'ok');
      } catch(err){
        stopRegCamera(false);
        video.style.display = 'none';
        hint.style.display = 'block';
        startBtn.disabled = false;
        startBtn.innerHTML = '<i class="bi bi-camera-fill me-1"></i>Start Camera &amp; Capture';
        switchCamBtn.disabled = false;
        regBusy = false;
        setRegStatus('Blocked', 'err');
        showRegCamError(SmartCam.describeError(err));
        return;
      }

      switchCamBtn.disabled = false;
      startBtn.innerHTML = '<i class="bi bi-record-circle me-1"></i>Capturing...';
      regBusy = false;

      const canvas = document.createElement('canvas');
      startDelayTimer = setTimeout(() => {
        if(!regStream) return;
        captureTimer = setInterval(() => {
          if(!regStream || !video.videoWidth || !video.videoHeight) return;
          const w = 320;
          const h = Math.round(video.videoHeight * (w / video.videoWidth));
          canvas.width = w;
          canvas.height = h;
          canvas.getContext('2d').drawImage(video, 0, 0, w, h);
          const dataUrl = canvas.toDataURL('image/jpeg', 0.72);
          capturedFrames.push(dataUrl);
          updateProgress();
          if(capturedFrames.length >= TARGET_FRAMES){
            previewImg.src = dataUrl;
            previewImg.style.transform = regActualFacing === 'user' ? 'scaleX(-1)' : 'none';
            stopRegCamera(false);
            video.style.display = 'none';
            previewImg.style.display = 'block';
            hint.style.display = 'none';
            startBtn.disabled = false;
            startBtn.innerHTML = '<i class="bi bi-check-circle me-1"></i>Captured!';
            setRegStatus('Done', 'ok');
            showRegAlert('30 snapshots captured! Review your details and tap Complete Registration.', 'info');
          }
        }, 120);
      }, 650);
    }

    function fileToResizedDataUrl(file){
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error('Could not read photo.'));
        reader.onload = () => {
          const img = new Image();
          img.onerror = () => reject(new Error('Invalid image file.'));
          img.onload = () => {
            const maxDim = 480;
            let w = img.naturalWidth || img.width;
            let h = img.naturalHeight || img.height;
            if(!w || !h) return reject(new Error('Invalid image size.'));
            if(w > h && w > maxDim){ h = Math.round(h * (maxDim / w)); w = maxDim; }
            else if(h >= w && h > maxDim){ w = Math.round(w * (maxDim / h)); h = maxDim; }
            const canvas = document.createElement('canvas');
            canvas.width = w;
            canvas.height = h;
            canvas.getContext('2d').drawImage(img, 0, 0, w, h);
            resolve(canvas.toDataURL('image/jpeg', 0.78));
          };
          img.src = reader.result;
        };
        reader.readAsDataURL(file);
      });
    }

    async function handlePhotoFiles(fileList){
      if(!fileList || !fileList.length) return;
      stopRegCamera(false);
      let added = 0;
      for(const file of Array.from(fileList)){
        if(capturedFrames.length >= TARGET_FRAMES) break;
        try {
          const url = await fileToResizedDataUrl(file);
          capturedFrames.push(url);
          previewImg.src = url;
          previewImg.style.transform = 'none';
          added++;
        } catch(_){}
      }
      if(added > 0){
        hint.style.display = 'none';
        video.style.display = 'none';
        previewImg.style.display = 'block';
        updateProgress();
        setRegStatus(capturedFrames.length >= MIN_FRAMES ? 'Photos ready' : 'Add more', capturedFrames.length >= MIN_FRAMES ? 'ok' : 'warn');
        if(capturedFrames.length < MIN_FRAMES){
          showRegAlert(`Added ${added} photo(s). Take or select at least ${MIN_FRAMES - capturedFrames.length} more clear face photo(s).`, 'warning');
        } else {
          showRegAlert(`${capturedFrames.length} photo(s) ready! You can tap Complete Registration or add more photos for higher accuracy.`, 'info');
        }
      }
      nativeCamInput.value = '';
      galleryInput.value = '';
    }

    startBtn.addEventListener('click', startCapture);
    retryRegCamBtn.addEventListener('click', startCapture);
    nativeCamBtn.addEventListener('click', () => nativeCamInput.click());
    galleryBtn.addEventListener('click', () => galleryInput.click());
    nativeCamInput.addEventListener('change', (e) => handlePhotoFiles(e.target.files));
    galleryInput.addEventListener('change', (e) => handlePhotoFiles(e.target.files));

    switchCamBtn.addEventListener('click', async () => {
      regFacingMode = regFacingMode === 'user' ? 'environment' : 'user';
      regCamLabel.textContent = regFacingMode === 'user' ? 'Front' : 'Rear';
      nativeCamInput.setAttribute('capture', regFacingMode);
      if(regStream){
        stopRegCamera(false);
        await SmartCam.wait(220);
        await startCapture();
      } else {
        showRegAlert('Next capture will use the ' + (regFacingMode === 'user' ? 'front' : 'rear') + ' camera.', 'info');
      }
    });
    retakeBtn.addEventListener('click', () => {
      capturedFrames = [];
      updateProgress();
      previewImg.style.display = 'none';
      hint.style.display = 'block';
      startBtn.innerHTML = '<i class="bi bi-camera-fill me-1"></i>Start Camera &amp; Capture';
      startCapture();
    });

    document.getElementById('registerForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      if(capturedFrames.length < 5){
        showRegAlert('Please capture face samples first.', 'warning');
        return;
      }
      submitBtn.disabled = true;
      submitBtn.textContent = 'Detecting faces & registering...';
      alertBox.style.display = 'none';
      const payload = {
        fname: document.getElementById('fname').value.trim(),
        un: document.getElementById('un').value.trim(),
        dept: document.getElementById('dept').value,
        year: document.getElementById('year').value,
        phone: document.getElementById('phone').value.trim(),
        email: document.getElementById('email').value.trim(),
        pw: document.getElementById('regPw').value,
        frames: capturedFrames
      };
      try {
        const res = await fetch('/do_register', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': getCsrfToken() },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if(res.ok && data.ok){
          window.location.href = data.redirect || '/login';
        } else {
          showRegAlert(data.error || 'Registration failed.', 'danger');
          submitBtn.disabled = false;
          submitBtn.innerHTML = '<i class="bi bi-person-check me-2"></i>Complete Registration';
        }
      } catch(err){
        showRegAlert('Network error during registration. Please try again.', 'danger');
        submitBtn.disabled = false;
        submitBtn.innerHTML = '<i class="bi bi-person-check me-2"></i>Complete Registration';
      }
    });
    </script>"""
    return render_template_string(
        BASE, title="Register", content=content, scripts=scripts, pending_count=0, now=datetime.now()
    )


@app.route("/do_register", methods=["POST"])
def do_register():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid request payload."}), 400

    fn = (payload.get("fname") or "").strip()
    un = (payload.get("un") or "").strip()
    pw = payload.get("pw") or ""
    email = (payload.get("email") or "").strip()
    dept = (payload.get("dept") or "").strip()
    year = (payload.get("year") or "").strip()
    phone = (payload.get("phone") or "").strip()
    frames = payload.get("frames") or []

    if not fn or not un:
        return jsonify({"ok": False, "error": "Full name and username are required."}), 400
    if len(pw) < 6:
        return jsonify({"ok": False, "error": "Password must be at least 6 characters."}), 400
    if not isinstance(frames, list) or len(frames) < 5:
        return jsonify({"ok": False, "error": "Please capture face samples before submitting."}), 400

    with db_conn() as db:
        exists = db.execute("SELECT id FROM users WHERE username=?", (un,)).fetchone()
        if exists:
            return jsonify({"ok": False, "error": "That roll number / username is already registered."}), 409

    # Detect face crops before inserting user so failed captures never leave orphan rows
    crops = []
    for raw_frame in frames[:40]:
        frame = decode_data_url_image(raw_frame)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            continue
        x, y, w, h_box = max(faces, key=lambda rect: rect[2] * rect[3])
        crop = cv2.resize(gray[y : y + h_box, x : x + w], FACE_SIZE)
        crops.append(crop)
        if len(crops) >= 30:
            break

    if len(crops) < 5:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": f"Only {len(crops)} clear face sample(s) were detected (minimum 5 needed). Move closer with better lighting and click Retake.",
                }
            ),
            400,
        )

    hpw = generate_password_hash(pw)
    saved_paths = []
    try:
        with db_conn() as db:
            cur = db.cursor()
            cur.execute(
                """INSERT INTO users (username, password, full_name, email, department, year, phone)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (un, hpw, fn, email, dept, year, phone),
            )
            new_id = cur.lastrowid
            db.commit()

        os.makedirs(DATASET_DIR, exist_ok=True)
        safe_name = safe_filename_part(fn)
        for idx, crop in enumerate(crops, 1):
            path = os.path.join(DATASET_DIR, f"{safe_name}_id{new_id}_{idx}.jpg")
            cv2.imwrite(path, crop)
            saved_paths.append(path)

        train_model()
        flash(
            f"Registration successful! {len(crops)} face samples captured. Await admin approval.",
            "success",
        )
        return jsonify({"ok": True, "redirect": url_for("login"), "samples": len(crops)}), 200
    except sqlite3.IntegrityError:
        for path in saved_paths:
            try:
                os.remove(path)
            except OSError:
                pass
        return jsonify({"ok": False, "error": "That roll number / username is already registered."}), 409
    except Exception as exc:
        print(f"[Register Error] {exc}")
        return jsonify({"ok": False, "error": "Registration failed due to a server error."}), 500


@app.route("/logout", methods=["POST"])
def logout():
    name = (session.get("full_name") or "User").split()[0]
    session.clear()
    flash(f"Goodbye, {name}! You've been signed out safely.", "info")
    return redirect(url_for("login"))


# ======================= PROFILE =======================
@app.route("/profile", methods=["GET", "POST"])
def profile():
    if "user_id" not in session:
        return redirect(url_for("login"))
    with db_conn() as db:
        user = db.execute("SELECT * FROM users WHERE id=?", (session["user_id"],)).fetchone()
        if not user:
            session.clear()
            return redirect(url_for("login"))
        if request.method == "POST":
            if request.form.get("action") == "change_password":
                cur_pw = request.form.get("cur_pw", "")
                new_pw = request.form.get("new_pw", "")
                conf_pw = request.form.get("conf_pw", "")
                matched, _ = verify_password(user["password"], cur_pw)
                if not matched:
                    flash("Current password is incorrect.", "danger")
                elif len(new_pw) < 6:
                    flash("New password must be at least 6 characters.", "warning")
                elif new_pw != conf_pw:
                    flash("Passwords do not match.", "danger")
                else:
                    db.execute(
                        "UPDATE users SET password=? WHERE id=?",
                        (generate_password_hash(new_pw), session["user_id"]),
                    )
                    db.commit()
                    flash("Password changed successfully!", "success")
            return redirect(url_for("profile"))

        total_att = db.execute(
            f"SELECT COUNT(*) FROM attendance WHERE {attendance_filter_sql()}",
            (user["id"], user["full_name"]),
        ).fetchone()[0]

    dept = h(user["department"] or "—")
    yr = h(user["year"] or "—")
    ph = h(user["phone"] or "—")
    em = h(user["email"] or "—")
    full_name = h(user["full_name"])
    avatar = h((user["full_name"] or "U")[0].upper())
    status_cls = "approved" if user["status"] == "Approved" else "pending"
    content = f"""
    <div class="row g-4">
      <div class="col-md-4">
        <div class="card p-4 text-center">
          <div style="width:80px;height:80px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:32px;color:#fff;font-weight:800;margin:0 auto 16px">{avatar}</div>
          <h5 style="font-weight:800;color:var(--text-primary);margin-bottom:4px">{full_name}</h5>
          <p style="font-size:12.5px;color:var(--text-muted);margin-bottom:16px">{dept} &bull; {yr}</p>
          <span class="status-badge status-{status_cls} mx-auto">{h(user['status'])}</span>
          <hr style="border-color:var(--border-color);margin:20px 0">
          <div class="row g-3 text-start">
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Roll No</span><div style="font-size:13.5px;font-weight:600;margin-top:2px"><code>{h(user['username'])}</code></div></div>
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Email</span><div style="font-size:13px;color:var(--text-secondary);margin-top:2px">{em}</div></div>
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Phone</span><div style="font-size:13px;color:var(--text-secondary);margin-top:2px">{ph}</div></div>
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Member Since</span><div style="font-size:13px;color:var(--text-secondary);margin-top:2px">{h((user['created_at'] or '')[:10])}</div></div>
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Total Attendance Logs</span><div style="font-size:22px;font-weight:800;color:var(--accent);margin-top:2px">{total_att}</div></div>
          </div>
        </div>
      </div>
      <div class="col-md-8">
        <div class="card p-4">
          <h6 style="font-weight:700;color:var(--text-primary);margin-bottom:20px"><i class="bi bi-lock-fill me-2 text-primary"></i>Change Password</h6>
          <form action="/profile" method="POST">
            {csrf_input()}
            <input type="hidden" name="action" value="change_password">
            <div class="mb-3"><label class="form-label">Current Password</label><div class="pw-wrap"><input type="password" name="cur_pw" id="curPw" class="form-control" placeholder="Enter current password" style="padding-right:40px" required><button type="button" class="pw-toggle" data-toggle-pw="curPw" onclick="togglePw('curPw')"><i class="bi bi-eye"></i></button></div></div>
            <div class="mb-3"><label class="form-label">New Password</label><div class="pw-wrap"><input type="password" name="new_pw" id="newPw" class="form-control" placeholder="Min 6 characters" minlength="6" style="padding-right:40px" required><button type="button" class="pw-toggle" data-toggle-pw="newPw" onclick="togglePw('newPw')"><i class="bi bi-eye"></i></button></div></div>
            <div class="mb-4"><label class="form-label">Confirm New Password</label><div class="pw-wrap"><input type="password" name="conf_pw" id="confPw" class="form-control" placeholder="Repeat new password" minlength="6" style="padding-right:40px" required><button type="button" class="pw-toggle" data-toggle-pw="confPw" onclick="togglePw('confPw')"><i class="bi bi-eye"></i></button></div></div>
            <button class="btn btn-primary px-4 btn-mobile-full btn-mobile-lg"><i class="bi bi-shield-lock me-2"></i>Update Password</button>
          </form>
        </div>
      </div>
    </div>"""
    return render("Profile", content)


# ======================= DASHBOARD =======================
@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))
    today_dt = date.today()
    today_str = today_dt.strftime("%Y-%m-%d")
    month_str = today_dt.strftime("%Y-%m")

    with db_conn() as db:
        if session.get("role") == "student":
            uid = session["user_id"]
            full_name = session.get("full_name", "")
            filt = attendance_filter_sql()
            total_att = db.execute(f"SELECT COUNT(*) FROM attendance WHERE {filt}", (uid, full_name)).fetchone()[0]
            today_att = db.execute(
                f"SELECT COUNT(*) FROM attendance WHERE {filt} AND date=?", (uid, full_name, today_str)
            ).fetchone()[0]
            total_working = today_dt.day
            month_present = db.execute(
                f"SELECT COUNT(DISTINCT date) FROM attendance WHERE {filt} AND strftime('%Y-%m', date)=?",
                (uid, full_name, month_str),
            ).fetchone()[0]
            month_absent = max(0, total_working - month_present)
            pct = round(month_present / total_working * 100) if total_working else 0
            recent_logs = db.execute(
                f"SELECT * FROM attendance WHERE {filt} ORDER BY id DESC LIMIT 8", (uid, full_name)
            ).fetchall()
            pct_color = "#22c55e" if pct >= 75 else "#ef4444"
            status_card = "green" if pct >= 75 else "orange"
            warn_html = (
                '<div class="alert alert-warning mt-3 mb-0 p-2" style="font-size:12px;border-radius:8px"><i class="bi bi-exclamation-triangle me-1"></i>Your attendance is below 75%! Please attend classes regularly.</div>'
                if pct < 75 and total_working > 0
                else ""
            )
            today_badge = (
                '<span class="status-badge status-approved">✓ Present Today</span>'
                if today_att
                else '<span class="status-badge status-rejected">✗ Absent Today</span>'
            )
            rows = "".join(
                [
                    f'<tr><td style="font-size:11.5px;color:var(--text-muted)">#A{l["id"]:04d}</td><td>{h(l["date"])}</td><td>{h(l["time"])}</td><td><span class="status-badge status-approved">✓ Present</span></td></tr>'
                    for l in recent_logs
                ]
            )
            content = f"""
            <div class="row g-4 mb-4">
              <div class="col-6 col-md-3"><div class="stat-card purple"><div class="bg-icon"><i class="bi bi-calendar-check"></i></div><div class="icon"><i class="bi bi-calendar2-check-fill" style="color:#fff"></i></div><div class="value">{month_present}</div><div class="label">Present This Month</div></div></div>
              <div class="col-6 col-md-3"><div class="stat-card rose"><div class="bg-icon"><i class="bi bi-calendar-x"></i></div><div class="icon"><i class="bi bi-calendar2-x-fill" style="color:#fff"></i></div><div class="value">{month_absent}</div><div class="label">Absent This Month</div></div></div>
              <div class="col-6 col-md-3"><div class="stat-card {status_card}"><div class="bg-icon"><i class="bi bi-percent"></i></div><div class="icon"><i class="bi bi-percent" style="color:#fff"></i></div><div class="value">{pct}%</div><div class="label">Attendance Rate</div></div></div>
              <div class="col-6 col-md-3"><div class="stat-card blue"><div class="bg-icon"><i class="bi bi-journal"></i></div><div class="icon"><i class="bi bi-journal-check" style="color:#fff"></i></div><div class="value">{total_att}</div><div class="label">Total Logs (All Time)</div></div></div>
            </div>
            <div class="row g-4">
              <div class="col-md-4">
                <div class="card p-4 h-100">
                  <h6 class="mb-3" style="font-weight:700;color:var(--text-primary)">My Status</h6>
                  <div class="text-center mb-3">
                    <div style="width:70px;height:70px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:28px;color:#fff;font-weight:800;margin:0 auto 10px">{h((full_name or 'S')[0].upper())}</div>
                    <div style="font-weight:700;font-size:15px;color:var(--text-primary)">{h(full_name)}</div>
                    <div style="font-size:12px;color:var(--text-muted);margin-top:4px">Today: {today_badge}</div>
                  </div>
                  <div class="mb-3">
                    <div class="d-flex justify-content-between mb-1"><span style="font-size:12px;color:var(--text-secondary)">This Month's Rate</span><span style="font-size:12px;font-weight:700;color:{pct_color}">{pct}%</span></div>
                    <div class="progress"><div class="progress-bar" style="width:{pct}%;background:{pct_color}"></div></div>
                  </div>
                  {warn_html}
                  <div class="d-grid gap-2 mt-3">
                    <a href="/my_attendance" class="btn btn-primary"><i class="bi bi-calendar2-check me-2"></i>View My Attendance</a>
                    <a href="/profile" class="btn btn-outline-secondary"><i class="bi bi-person-circle me-2"></i>My Profile</a>
                  </div>
                </div>
              </div>
              <div class="col-md-8">
                <div class="card p-4 mb-4">
                  <div class="d-flex align-items-center justify-content-center justify-content-sm-start gap-3 flex-wrap text-center text-sm-start">
                    <div style="position:relative;width:136px;height:136px;flex-shrink:0">
                      <canvas id="myDonut"></canvas>
                      <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;pointer-events:none">
                        <div style="font-size:20px;font-weight:800;color:var(--text-primary)">{pct}%</div>
                        <div style="font-size:10px;color:var(--text-muted)">Rate</div>
                      </div>
                    </div>
                    <div class="flex-fill" style="min-width:160px">
                      <h6 style="font-weight:700;color:var(--text-primary)">{h(today_dt.strftime('%B %Y'))} Summary</h6>
                      <p class="mb-1" style="font-size:13px;color:var(--text-secondary)">Present: <strong style="color:#15803d">{month_present}</strong> &nbsp;|&nbsp; Absent: <strong style="color:#dc2626">{month_absent}</strong> &nbsp;|&nbsp; Days so far: <strong>{total_working}</strong></p>
                    </div>
                  </div>
                </div>
                <div class="card table-card">
                  <div class="d-flex align-items-center justify-content-between flex-wrap gap-2 p-4 pb-0">
                    <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Recent Attendance</h6>
                    <a href="/my_attendance" class="btn btn-sm btn-outline-primary">View All</a>
                  </div>
                  <div class="p-4 table-responsive">
                    <table class="table mb-0">
                      <thead><tr><th>#</th><th>Date</th><th>Time</th><th>Status</th></tr></thead>
                      <tbody>{rows or '<tr><td colspan=4 class="text-center py-4" style="color:var(--text-muted)">No attendance records yet</td></tr>'}</tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>"""
            scripts = f"""<script>
            new Chart(document.getElementById('myDonut').getContext('2d'), {{
              type:'doughnut',
              data:{{labels:['Present','Absent'],datasets:[{{data:{j([month_present, month_absent])},backgroundColor:[{j(pct_color)},'rgba(239,68,68,.15)'],borderColor:[{j(pct_color)},'#ef4444'],borderWidth:2}}]}},
              options:{{responsive:true,maintainAspectRatio:false,cutout:'70%',plugins:{{legend:{{display:false}}}}}}
            }});
            </script>"""
            return render("Dashboard", content, scripts)

        total_students = db.execute("SELECT COUNT(*) FROM users WHERE role='student' AND status='Approved'").fetchone()[0]
        pending = db.execute("SELECT COUNT(*) FROM users WHERE status='Pending' AND role='student'").fetchone()[0]
        today_present = db.execute(
            "SELECT COUNT(DISTINCT COALESCE(CAST(student_id AS TEXT), student_name)) FROM attendance WHERE date=?",
            (today_str,),
        ).fetchone()[0]
        today_absent = max(0, total_students - today_present)
        total_logs = db.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
        recent = db.execute("SELECT * FROM attendance ORDER BY id DESC LIMIT 10").fetchall()
        bar_labels, bar_counts = [], []
        for i in range(6, -1, -1):
            d_obj = today_dt - timedelta(days=i)
            cnt = db.execute(
                "SELECT COUNT(DISTINCT COALESCE(CAST(student_id AS TEXT), student_name)) FROM attendance WHERE date=?",
                (d_obj.strftime("%Y-%m-%d"),),
            ).fetchone()[0]
            bar_labels.append(d_obj.strftime("%d %b"))
            bar_counts.append(cnt)

    att_pct = round(today_present / total_students * 100) if total_students else 0
    rows = "".join(
        [
            f"""<tr>
              <td><div class="d-flex align-items-center gap-2">
                <div style="width:30px;height:30px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:11px;color:#fff;font-weight:700">{h((l['student_name'] or '?')[0].upper())}</div>
                <span style="font-weight:500">{h(l['student_name'])}</span>
              </div></td>
              <td style="color:var(--text-secondary)">{h(l['date'])}</td>
              <td style="color:var(--text-secondary)">{h(l['time'])}</td>
              <td><span class="status-badge {'status-manual' if l['entry_type']=='manual' else 'status-approved'}">{'✏️ Manual' if l['entry_type']=='manual' else '✓ Auto'}</span></td>
            </tr>"""
            for l in recent
        ]
    )
    content = f"""
    <div class="row g-4 mb-4">
      <div class="col-6 col-md-3"><div class="stat-card purple"><div class="bg-icon"><i class="bi bi-people"></i></div><div class="icon"><i class="bi bi-people-fill" style="color:#fff"></i></div><div class="value">{total_students}</div><div class="label">Approved Students</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card blue"><div class="bg-icon"><i class="bi bi-person-check"></i></div><div class="icon"><i class="bi bi-person-check-fill" style="color:#fff"></i></div><div class="value">{today_present}</div><div class="label">Present Today</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card orange"><div class="bg-icon"><i class="bi bi-hourglass"></i></div><div class="icon"><i class="bi bi-hourglass-split" style="color:#fff"></i></div><div class="value">{pending}</div><div class="label">Pending Approvals</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card green"><div class="bg-icon"><i class="bi bi-journal"></i></div><div class="icon"><i class="bi bi-journal-check" style="color:#fff"></i></div><div class="value">{total_logs}</div><div class="label">Total Logs</div></div></div>
    </div>
    <div class="row g-4 mb-4">
      <div class="col-md-7">
        <div class="card p-4 h-100">
          <div class="d-flex align-items-center justify-content-between flex-wrap gap-2 mb-3">
            <div><h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">7-Day Attendance Trend</h6><small style="color:var(--text-muted)">Unique students present per day</small></div>
            <a href="/analytics" class="btn btn-sm btn-outline-primary no-print">View Analytics</a>
          </div>
          <div class="chart-wrap"><canvas id="barChart"></canvas></div>
        </div>
      </div>
      <div class="col-md-5">
        <div class="card p-4 h-100">
          <div class="mb-3"><h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Today's Presence Ratio</h6><small style="color:var(--text-muted)">{h(today_str)}</small></div>
          <div class="d-flex align-items-center justify-content-center" style="position:relative;height:170px">
            <canvas id="donutChart"></canvas>
            <div style="position:absolute;text-align:center;pointer-events:none">
              <div style="font-size:26px;font-weight:800;color:var(--text-primary)">{att_pct}%</div>
              <div style="font-size:10.5px;color:var(--text-muted);font-weight:500">Attendance</div>
            </div>
          </div>
          <div class="progress mt-3"><div class="progress-bar" style="width:{att_pct}%;background:linear-gradient(90deg,#6366f1,#22c55e)"></div></div>
          <div class="d-flex justify-content-between mt-2">
            <span style="font-size:11.5px;color:var(--text-muted)">Present: <strong style="color:#22c55e">{today_present}</strong></span>
            <span style="font-size:11.5px;color:var(--text-muted)">Absent: <strong style="color:#ef4444">{today_absent}</strong></span>
          </div>
        </div>
      </div>
    </div>
    <div class="row g-4">
      <div class="col-md-4">
        <div class="card p-4 h-100">
          <h6 class="mb-3" style="font-weight:700;color:var(--text-primary)">Quick Actions</h6>
          <div class="d-grid gap-2">
            <a href="/live_scanner" class="btn btn-primary"><i class="bi bi-camera-video-fill me-2"></i>Open Live Scanner</a>
            <a href="/manage_approvals" class="btn btn-warning text-white"><i class="bi bi-shield-check me-2"></i>Approvals ({pending})</a>
            <a href="/manual_attendance" class="btn btn-outline-primary"><i class="bi bi-pencil-square me-2"></i>Manual Entry</a>
            <a href="/analytics" class="btn btn-outline-secondary"><i class="bi bi-bar-chart me-2"></i>Analytics</a>
            <a href="/export_excel" class="btn btn-outline-success"><i class="bi bi-file-earmark-excel me-2"></i>Export Excel</a>
          </div>
        </div>
      </div>
      <div class="col-md-8">
        <div class="card table-card">
          <div class="d-flex align-items-center justify-content-between flex-wrap gap-2 p-4 pb-0">
            <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Recent Attendance Logs</h6>
            <div class="d-flex gap-2">
              <button onclick="window.print()" class="btn btn-sm btn-outline-secondary no-print"><i class="bi bi-printer me-1"></i>Print</button>
              <a href="/records" class="btn btn-sm btn-outline-primary">View All</a>
            </div>
          </div>
          <div class="p-4 table-responsive">
            <table class="table mb-0">
              <thead><tr><th>Student</th><th>Date</th><th>Time</th><th>Type</th></tr></thead>
              <tbody>{rows or '<tr><td colspan=4 class="text-center py-4" style="color:var(--text-muted)">No logs yet</td></tr>'}</tbody>
            </table>
          </div>
        </div>
      </div>
    </div>"""
    scripts = f"""<script>
    const barCtx = document.getElementById('barChart').getContext('2d');
    const grad = barCtx.createLinearGradient(0, 0, 0, 200);
    grad.addColorStop(0, 'rgba(99,102,241,.5)');
    grad.addColorStop(1, 'rgba(99,102,241,.02)');
    new Chart(barCtx, {{
      type:'bar',
      data:{{labels:{j(bar_labels)},datasets:[{{label:'Present',data:{j(bar_counts)},backgroundColor:grad,borderColor:'#6366f1',borderWidth:2,borderRadius:8,borderSkipped:false}}]}},
      options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{beginAtZero:true,ticks:{{stepSize:1,color:'#94a3b8'}}}},x:{{grid:{{display:false}},ticks:{{color:'#94a3b8'}}}}}}}}
    }});
    new Chart(document.getElementById('donutChart').getContext('2d'), {{
      type:'doughnut',
      data:{{labels:['Present','Absent'],datasets:[{{data:{j([today_present, today_absent])},backgroundColor:['#22c55e','rgba(239,68,68,.15)'],borderColor:['#16a34a','#ef4444'],borderWidth:2}}]}},
      options:{{responsive:true,maintainAspectRatio:false,cutout:'74%',plugins:{{legend:{{display:false}}}}}}
    }});
    </script>"""
    return render("Dashboard", content, scripts)


# ======================= MY ATTENDANCE =======================
@app.route("/my_attendance")
def my_attendance():
    if "user_id" not in session:
        return redirect(url_for("login"))
    if session.get("role") == "admin":
        return redirect(url_for("dashboard"))
    uid = session["user_id"]
    full_name = session.get("full_name", "")
    month_str = request.args.get("month", date.today().strftime("%Y-%m"))
    try:
        month_dt = datetime.strptime(month_str, "%Y-%m")
    except ValueError:
        month_dt = datetime.today().replace(day=1)
    month_start = month_dt.strftime("%Y-%m-01")
    _, num_days = monthrange(month_dt.year, month_dt.month)
    month_end = f"{month_dt.year}-{month_dt.month:02d}-{num_days:02d}"

    with db_conn() as db:
        logs = db.execute(
            f"""SELECT * FROM attendance
                WHERE {attendance_filter_sql()} AND date BETWEEN ? AND ?
                ORDER BY date DESC, time DESC""",
            (uid, full_name, month_start, month_end),
        ).fetchall()

    present_dates = {l["date"] for l in logs}
    first_weekday, num_days = monthrange(month_dt.year, month_dt.month)
    today_str = date.today().strftime("%Y-%m-%d")
    day_headers = "".join(
        [f'<th style="font-size:10.5px;color:var(--text-muted);font-weight:600;text-align:center;padding:5px">{d}</th>' for d in ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]]
    )
    cal_cells = "<td></td>" * first_weekday
    for d in range(1, num_days + 1):
        ds = f"{month_dt.year}-{month_dt.month:02d}-{d:02d}"
        if ds > today_str:
            cls, lbl = "att-future", str(d)
        elif ds in present_dates:
            cls, lbl = "att-present", "✓"
        else:
            cls, lbl = "att-absent", "✗"
        cal_cells += f'<td style="text-align:center;padding:2px"><div class="att-day {cls}" title="{ds}">{lbl}</div></td>'
        if (first_weekday + d) % 7 == 0 and d < num_days:
            cal_cells += "</tr><tr>"
    total_working = sum(1 for d in range(1, num_days + 1) if f"{month_dt.year}-{month_dt.month:02d}-{d:02d}" <= today_str)
    pct = round(len(present_dates) / total_working * 100) if total_working else 0
    absent_count = max(0, total_working - len(present_dates))
    prev_m = f"{month_dt.year-1}-12" if month_dt.month == 1 else f"{month_dt.year}-{(month_dt.month-1):02d}"
    next_m = f"{month_dt.year+1}-01" if month_dt.month == 12 else f"{month_dt.year}-{(month_dt.month+1):02d}"
    pct_color = "#22c55e" if pct >= 75 else "#ef4444"
    log_rows = "".join(
        [
            f'<tr><td style="font-size:11.5px;color:var(--text-muted)">#A{l["id"]:04d}</td><td>{h(l["date"])}</td><td>{h(l["time"])}</td><td><span class="status-badge status-approved">✓ Present</span></td></tr>'
            for l in logs
        ]
    )
    content = f"""
    <div class="row g-4 mb-4">
      <div class="col-6 col-md-4"><div class="stat-card purple"><div class="value">{len(present_dates)}</div><div class="label">Days Present this Month</div></div></div>
      <div class="col-6 col-md-4"><div class="stat-card rose"><div class="value">{absent_count}</div><div class="label">Days Absent this Month</div></div></div>
      <div class="col-12 col-md-4"><div class="stat-card {'green' if pct >= 75 else 'orange'}"><div class="value">{pct}%</div><div class="label">Attendance Rate</div></div></div>
    </div>
    <div class="row g-4">
      <div class="col-md-5">
        <div class="card p-4">
          <div class="d-flex align-items-center justify-content-between mb-3">
            <a href="/my_attendance?month={prev_m}" class="btn btn-sm btn-outline-secondary btn-mobile-lg" style="min-width:38px"><i class="bi bi-chevron-left"></i></a>
            <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">{h(month_dt.strftime('%B %Y'))}</h6>
            <a href="/my_attendance?month={next_m}" class="btn btn-sm btn-outline-secondary btn-mobile-lg" style="min-width:38px"><i class="bi bi-chevron-right"></i></a>
          </div>
          <table class="cal-table"><thead><tr>{day_headers}</tr></thead><tbody><tr>{cal_cells}</tr></tbody></table>
        </div>
      </div>
      <div class="col-md-7">
        <div class="card p-4 mb-4">
          <div class="row g-3 align-items-center">
            <div class="col-12 col-sm-5 d-flex justify-content-center">
              <div style="position:relative;width:140px;height:140px">
                <canvas id="myDonut"></canvas>
                <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;pointer-events:none">
                  <div style="font-size:20px;font-weight:800;color:var(--text-primary)">{pct}%</div>
                </div>
              </div>
            </div>
            <div class="col-12 col-sm-7 text-center text-sm-start">
              <h6 style="font-weight:700;color:var(--text-primary)">{h(month_dt.strftime('%B %Y'))} Summary</h6>
              <div class="progress mb-2"><div class="progress-bar" style="width:{pct}%;background:{pct_color}"></div></div>
              <small style="color:var(--text-secondary)">Present: <strong>{len(present_dates)}</strong> &bull; Absent: <strong>{absent_count}</strong></small>
            </div>
          </div>
        </div>
        <div class="card table-card">
          <div class="p-4 pb-0 d-flex justify-content-between align-items-center flex-wrap gap-2">
            <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Log — {h(month_dt.strftime('%B %Y'))}</h6>
            <button onclick="window.print()" class="btn btn-sm btn-outline-secondary no-print"><i class="bi bi-printer me-1"></i>Print</button>
          </div>
          <div class="p-4 table-responsive">
            <table class="table mb-0">
              <thead><tr><th>#</th><th>Date</th><th>Time</th><th>Status</th></tr></thead>
              <tbody>{log_rows or '<tr><td colspan=4 class="text-center py-4" style="color:var(--text-muted)">No records this month</td></tr>'}</tbody>
            </table>
          </div>
        </div>
      </div>
    </div>"""
    scripts = f"""<script>
    new Chart(document.getElementById('myDonut').getContext('2d'), {{
      type:'doughnut',
      data:{{labels:['Present','Absent'],datasets:[{{data:{j([len(present_dates), absent_count])},backgroundColor:[{j(pct_color)},'rgba(239,68,68,.15)'],borderColor:[{j(pct_color)},'#ef4444'],borderWidth:2}}]}},
      options:{{responsive:true,maintainAspectRatio:false,cutout:'70%',plugins:{{legend:{{display:false}}}}}}
    }});
    </script>"""
    return render("My Attendance", content, scripts)


# ======================= ADMIN: APPROVALS =======================
@app.route("/manage_approvals")
def manage_approvals():
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    with db_conn() as db:
        users = db.execute(
            "SELECT * FROM users WHERE status='Pending' AND role='student' ORDER BY created_at DESC"
        ).fetchall()
    rows = "".join(
        [
            f"""<tr>
              <td><div class="d-flex align-items-center gap-2">
                <div style="width:36px;height:36px;border-radius:50%;background:linear-gradient(135deg,#f59e0b,#ef4444);display:flex;align-items:center;justify-content:center;font-size:13px;color:#fff;font-weight:700;flex-shrink:0">{h((u['full_name'] or '?')[0].upper())}</div>
                <div><div style="font-weight:600;font-size:13px">{h(u['full_name'])}</div><div style="font-size:11px;color:var(--text-muted)">{h(u['department'] or 'No dept')} &bull; {h(u['year'] or 'No year')} &bull; {h((u['created_at'] or '')[:16])}</div></div>
              </div></td>
              <td><code>{h(u['username'])}</code></td>
              <td>{h(u['email']) or '<span style="color:var(--text-muted)">—</span>'}</td>
              <td><span class="status-badge status-pending">Pending</span></td>
              <td>
                <div class="d-flex gap-1 flex-nowrap">
                  <form method="POST" action="/approve/{u['id']}" class="d-inline">{csrf_input()}<button type="submit" class="btn btn-sm btn-success"><i class="bi bi-check-lg me-1"></i>Approve</button></form>
                  <form method="POST" action="/reject/{u['id']}" class="d-inline">{csrf_input()}<button type="submit" class="btn btn-sm btn-outline-danger"><i class="bi bi-x-lg"></i></button></form>
                </div>
              </td>
            </tr>"""
            for u in users
        ]
    )
    content = f"""
    <div class="card table-card">
      <div class="p-4 pb-0">
        <h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">Pending Approvals</h6>
        <small style="color:var(--text-muted)">{len(users)} student(s) awaiting approval</small>
      </div>
      <div class="p-4 table-responsive">
        <table class="table mb-0">
          <thead><tr><th>Student</th><th>Roll No</th><th>Email</th><th>Status</th><th>Action</th></tr></thead>
          <tbody>{rows or '<tr><td colspan=5 class="text-center py-5" style="color:var(--text-muted)">All caught up! No pending approvals.</td></tr>'}</tbody>
        </table>
      </div>
    </div>"""
    return render("Approvals", content)


@app.route("/approve/<int:uid>", methods=["POST"])
def approve(uid):
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    with db_conn() as db:
        user = db.execute("SELECT * FROM users WHERE id=? AND role='student'", (uid,)).fetchone()
        if user:
            db.execute("UPDATE users SET status='Approved' WHERE id=?", (uid,))
            db.commit()
            send_approval_email(user["email"], user["full_name"], user["username"])
            flash(f"Approved {user['full_name']}.", "success")
    return redirect(url_for("manage_approvals"))


@app.route("/reject/<int:uid>", methods=["POST"])
def reject(uid):
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    with db_conn() as db:
        user = db.execute("SELECT full_name FROM users WHERE id=? AND role='student'", (uid,)).fetchone()
        if user:
            db.execute("UPDATE users SET status='Rejected' WHERE id=?", (uid,))
            db.commit()
            flash(f"Rejected {user['full_name']}.", "warning")
    return redirect(url_for("manage_approvals"))


# ======================= ADMIN: STUDENTS =======================
@app.route("/students")
def students():
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    with db_conn() as db:
        studs = db.execute(
            """SELECT u.*,
               (SELECT COUNT(*) FROM attendance a
                WHERE a.student_id = u.id OR (a.student_id IS NULL AND a.student_name = u.full_name)) AS att_count
               FROM users u WHERE u.role='student' ORDER BY u.created_at DESC"""
        ).fetchall()
    rows = "".join(
        [
            f"""<tr>
              <td><div class="d-flex align-items-center gap-2">
                <div style="width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:12px;color:#fff;font-weight:700;flex-shrink:0">{h((s['full_name'] or '?')[0].upper())}</div>
                <div><div style="font-weight:600;font-size:13px">{h(s['full_name'])}</div><div style="font-size:10.5px;color:var(--text-muted)">ID #{s['id']} &bull; {h(s['department'] or '—')}</div></div>
              </div></td>
              <td><code>{h(s['username'])}</code></td>
              <td style="font-size:12.5px;color:var(--text-secondary)">{h(s['year'] or '—')}</td>
              <td style="font-size:12.5px;color:var(--text-secondary)">{h(s['email']) or '<span style="color:var(--text-muted)">—</span>'}</td>
              <td><span class="status-badge {'status-approved' if s['status']=='Approved' else 'status-pending' if s['status']=='Pending' else 'status-rejected'}">{h(s['status'])}</span></td>
              <td><span class="badge bg-light text-dark" style="font-size:11.5px">{s['att_count']} logs</span></td>
              <td>
                <form method="POST" action="/delete_student/{s['id']}" data-confirm="{h('Delete ' + (s['full_name'] or '') + ' and all their data?')}" onsubmit="return confirm(this.dataset.confirm)" class="d-inline">
                  {csrf_input()}
                  <button type="submit" class="btn btn-sm btn-outline-danger"><i class="bi bi-trash"></i></button>
                </form>
              </td>
            </tr>"""
            for s in studs
        ]
    )
    content = f"""
    <div class="card table-card">
      <div class="d-flex align-items-center justify-content-between flex-wrap gap-2 p-4 pb-0">
        <div><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">All Students</h6><small style="color:var(--text-muted)">{len(studs)} registered</small></div>
        <a href="/export_excel" class="btn btn-sm btn-outline-success"><i class="bi bi-file-earmark-excel me-1"></i>Export</a>
      </div>
      <div class="p-4 table-responsive">
        <table class="table mb-0">
          <thead><tr><th>Student</th><th>Roll No</th><th>Year</th><th>Email</th><th>Status</th><th>Attendance</th><th>Action</th></tr></thead>
          <tbody>{rows or '<tr><td colspan=7 class="text-center py-4" style="color:var(--text-muted)">No students yet</td></tr>'}</tbody>
        </table>
      </div>
    </div>"""
    return render("Students", content)


@app.route("/delete_student/<int:uid>", methods=["POST"])
def delete_student(uid):
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    with db_conn() as db:
        user = db.execute("SELECT * FROM users WHERE id=? AND role='student'", (uid,)).fetchone()
        if user:
            db.execute(
                f"DELETE FROM attendance WHERE {attendance_filter_sql()}",
                (uid, user["full_name"]),
            )
            db.execute("DELETE FROM users WHERE id=?", (uid,))
            db.commit()

            # Remove both current (*_id{uid}_*.jpg) and legacy (User.{uid}.*.jpg) dataset images
            patterns = [
                os.path.join(DATASET_DIR, f"*_id{uid}_*.jpg"),
                os.path.join(DATASET_DIR, f"User.{uid}.*.jpg"),
            ]
            for pattern in patterns:
                for path in glob.glob(pattern):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            with tracker_lock:
                blink_tracker.pop(uid, None)
                attendance_events.pop(uid, None)
            train_model()
            flash(f"Student '{user['full_name']}' and all their data deleted.", "warning")
    return redirect(url_for("students"))


# ======================= ADMIN: RECORDS =======================
@app.route("/records")
def records():
    if "user_id" not in session:
        return redirect(url_for("login"))
    if session.get("role") != "admin":
        return redirect(url_for("my_attendance"))
    query = request.args.get("q", "").strip()
    date_filter = request.args.get("date", "").strip()
    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1

    sql, params = "SELECT * FROM attendance WHERE 1=1", []
    if query:
        sql += " AND student_name LIKE ?"
        params.append(f"%{query}%")
    if date_filter:
        sql += " AND date=?"
        params.append(date_filter)

    with db_conn() as db:
        total = db.execute(sql.replace("SELECT *", "SELECT COUNT(*)"), params).fetchone()[0]
        total_pages = max(1, (total + PER_PAGE - 1) // PER_PAGE)
        page = min(page, total_pages)
        logs = db.execute(
            sql + f" ORDER BY id DESC LIMIT {PER_PAGE} OFFSET {(page - 1) * PER_PAGE}",
            params,
        ).fetchall()

    from urllib.parse import urlencode

    def page_link(p):
        qs = {"page": p}
        if query:
            qs["q"] = query
        if date_filter:
            qs["date"] = date_filter
        return "/records?" + urlencode(qs)

    rows = "".join(
        [
            f"""<tr>
              <td style="font-size:11.5px;color:var(--text-muted)">#A{l['id']:04d}</td>
              <td><div class="d-flex align-items-center gap-2">
                <div style="width:28px;height:28px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:11px;color:#fff;font-weight:700">{h((l['student_name'] or '?')[0].upper())}</div>
                <span style="font-weight:500">{h(l['student_name'])}</span>
              </div></td>
              <td style="color:var(--text-secondary)">{h(l['date'])}</td>
              <td style="color:var(--text-secondary)">{h(l['time'])}</td>
              <td><span class="status-badge {'status-manual' if l['entry_type']=='manual' else 'status-approved'}">{'✏️ Manual' if l['entry_type']=='manual' else '✓ Auto'}</span></td>
              <td style="font-size:11.5px;color:var(--text-muted)">{h((l['notes'] or '')[:40] or '—')}</td>
              <td style="font-size:11.5px;color:var(--text-muted)">{h(l['marked_by'] or 'system')}</td>
              <td>
                <form method="POST" action="/delete_record/{l['id']}" onsubmit="return confirm('Delete this record?')" class="d-inline">
                  {csrf_input()}
                  <button type="submit" class="btn btn-sm btn-outline-danger"><i class="bi bi-trash"></i></button>
                </form>
              </td>
            </tr>"""
            for l in logs
        ]
    )
    pg_html = ""
    if total_pages > 1:
        pg_html = '<div class="d-flex gap-1 flex-wrap mt-3 justify-content-center">'
        for p in range(1, total_pages + 1):
            active = "btn-primary" if p == page else "btn-outline-secondary"
            pg_html += f'<a href="{h(page_link(p))}" class="btn btn-sm {active}">{p}</a>'
        pg_html += "</div>"

    content = f"""
    <div class="card mb-4 p-4 no-print">
      <form method="GET" class="row g-3 align-items-end">
        <div class="col-md-5"><label class="form-label">Search by Name</label><div class="search-wrap"><i class="bi bi-search si"></i><input type="text" name="q" class="form-control" placeholder="Student name..." value="{h(query)}"></div></div>
        <div class="col-md-3"><label class="form-label">Filter by Date</label><input type="date" name="date" class="form-control" value="{h(date_filter)}"></div>
        <div class="col-md-4 d-flex gap-2 flex-wrap">
          <button class="btn btn-primary flex-fill btn-mobile-lg"><i class="bi bi-funnel me-1"></i>Filter</button>
          <a href="/records" class="btn btn-outline-secondary btn-mobile-lg">Reset</a>
          <button type="button" onclick="window.print()" class="btn btn-outline-secondary btn-mobile-lg"><i class="bi bi-printer"></i></button>
        </div>
      </form>
    </div>
    <div class="card table-card">
      <div class="d-flex align-items-center justify-content-between flex-wrap gap-2 p-4 pb-0">
        <div><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">Attendance Records</h6><small style="color:var(--text-muted)">{total} record(s) found &bull; Page {page} of {total_pages}</small></div>
        <a href="/export_excel" class="btn btn-sm btn-outline-success no-print"><i class="bi bi-file-earmark-excel me-1"></i>Export Excel</a>
      </div>
      <div class="p-4 table-responsive">
        <table class="table mb-0">
          <thead><tr><th>#</th><th>Student</th><th>Date</th><th>Time</th><th>Type</th><th>Notes</th><th>Marked By</th><th></th></tr></thead>
          <tbody>{rows or '<tr><td colspan=8 class="text-center py-5" style="color:var(--text-muted)">No records found</td></tr>'}</tbody>
        </table>
        {pg_html}
      </div>
    </div>"""
    return render("Records", content)


@app.route("/delete_record/<int:rec_id>", methods=["POST"])
def delete_record(rec_id):
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    with db_conn() as db:
        db.execute("DELETE FROM attendance WHERE id=?", (rec_id,))
        db.commit()
    flash("Attendance record deleted.", "warning")
    return redirect(url_for("records"))


# ======================= ADMIN: MANUAL ATTENDANCE =======================
@app.route("/manual_attendance", methods=["GET", "POST"])
def manual_attendance():
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    with db_conn() as db:
        if request.method == "POST":
            student_id = request.form.get("student_id")
            att_date = request.form.get("att_date") or date.today().strftime("%Y-%m-%d")
            att_time = request.form.get("att_time") or datetime.now().strftime("%H:%M")
            if len(att_time) == 5:
                att_time += ":00"
            notes = (request.form.get("notes") or "").strip()
            student = db.execute(
                "SELECT * FROM users WHERE id=? AND role='student' AND status='Approved'",
                (student_id,),
            ).fetchone()
            if student:
                exists = db.execute(
                    f"SELECT id FROM attendance WHERE {attendance_filter_sql()} AND date=?",
                    (student["id"], student["full_name"], att_date),
                ).fetchone()
                if exists:
                    flash(f"Attendance for {student['full_name']} on {att_date} already exists.", "warning")
                else:
                    marker = session.get("full_name") or session.get("username") or "admin"
                    db.execute(
                        """INSERT INTO attendance (student_id, student_name, date, time, entry_type, notes, marked_by)
                           VALUES (?, ?, ?, ?, 'manual', ?, ?)""",
                        (student["id"], student["full_name"], att_date, att_time, notes, marker),
                    )
                    db.commit()
                    send_attendance_email(student["email"], student["full_name"], att_date, att_time, "manual")
                    flash(f"Manual attendance marked for {student['full_name']} on {att_date}.", "success")
            else:
                flash("Student not found or not approved.", "danger")
            return redirect(url_for("manual_attendance"))

        studs = db.execute(
            "SELECT id, full_name, username, department FROM users WHERE role='student' AND status='Approved' ORDER BY full_name"
        ).fetchall()

    opts = "".join(
        [
            f'<option value="{s["id"]}">{h(s["full_name"])} ({h(s["username"])}) — {h(s["department"] or "—")}</option>'
            for s in studs
        ]
    )
    marker_name = h(session.get("full_name") or session.get("username") or "admin")
    content = f"""
    <div class="row g-4 justify-content-center">
      <div class="col-md-7">
        <div class="card p-4">
          <h6 class="mb-4" style="font-weight:700;color:var(--text-primary)"><i class="bi bi-pencil-square me-2 text-primary"></i>Manual Attendance Entry</h6>
          <form action="/manual_attendance" method="POST">
            {csrf_input()}
            <div class="mb-3"><label class="form-label">Select Student</label><select name="student_id" class="form-select" required><option value="">— Choose approved student —</option>{opts}</select></div>
            <div class="row g-3">
              <div class="col-md-6"><label class="form-label">Date</label><input type="date" name="att_date" class="form-control" value="{date.today().strftime('%Y-%m-%d')}" required></div>
              <div class="col-md-6"><label class="form-label">Time</label><input type="time" name="att_time" class="form-control" value="{datetime.now().strftime('%H:%M')}" required></div>
            </div>
            <div class="mb-4 mt-3"><label class="form-label">Notes (optional)</label><input type="text" name="notes" class="form-control" placeholder="e.g. Late entry, Medical exemption..."></div>
            <div class="alert p-3" style="background:#fef9c3;border:1px solid #fde68a;border-radius:10px;font-size:12.5px;color:#a16207">
              Manual entries are tagged <strong>Manual</strong> and attributed to <strong>{marker_name}</strong>.
            </div>
            <button class="btn btn-primary px-5 btn-mobile-full btn-mobile-lg"><i class="bi bi-plus-circle me-2"></i>Mark Attendance</button>
          </form>
        </div>
      </div>
    </div>"""
    return render("Manual Entry", content)


# ======================= ADMIN: ANALYTICS =======================
@app.route("/analytics")
def analytics():
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    today = date.today()
    with db_conn() as db:
        monthly_labels, monthly_counts = [], []
        for i in range(5, -1, -1):
            m = today.month - i
            y = today.year
            while m <= 0:
                m += 12
                y -= 1
            monthly_labels.append(datetime(y, m, 1).strftime("%b %Y"))
            cnt = db.execute(
                "SELECT COUNT(DISTINCT COALESCE(CAST(student_id AS TEXT), student_name)) FROM attendance WHERE strftime('%Y-%m', date)=?",
                (f"{y}-{m:02d}",),
            ).fetchone()[0]
            monthly_counts.append(cnt)
        top_students = db.execute(
            "SELECT student_name, COUNT(*) as cnt FROM attendance GROUP BY COALESCE(CAST(student_id AS TEXT), student_name) ORDER BY cnt DESC LIMIT 10"
        ).fetchall()
        dept_data = db.execute(
            """SELECT u.department, COUNT(DISTINCT u.id) as cnt
               FROM attendance a
               JOIN users u ON (a.student_id = u.id OR (a.student_id IS NULL AND a.student_name = u.full_name))
               WHERE u.department != ''
               GROUP BY u.department"""
        ).fetchall()
        total_students = db.execute("SELECT COUNT(*) FROM users WHERE role='student' AND status='Approved'").fetchone()[0]
        total_logs = db.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
        today_present = db.execute(
            "SELECT COUNT(DISTINCT COALESCE(CAST(student_id AS TEXT), student_name)) FROM attendance WHERE date=?",
            (today.strftime("%Y-%m-%d"),),
        ).fetchone()[0]
        manual_count = db.execute("SELECT COUNT(*) FROM attendance WHERE entry_type='manual'").fetchone()[0]

    top_labels = [s["student_name"] for s in top_students]
    top_vals = [s["cnt"] for s in top_students]
    dept_labels = [d["department"] for d in dept_data]
    dept_vals = [d["cnt"] for d in dept_data]
    content = f"""
    <div class="row g-4 mb-4">
      <div class="col-6 col-md-3"><div class="stat-card purple"><div class="value">{total_students}</div><div class="label">Total Students</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card blue"><div class="value">{total_logs}</div><div class="label">Total Logs</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card green"><div class="value">{today_present}</div><div class="label">Present Today</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card teal"><div class="value">{manual_count}</div><div class="label">Manual Entries</div></div></div>
    </div>
    <div class="row g-4 mb-4">
      <div class="col-md-7"><div class="card p-4 h-100"><h6 class="mb-3" style="font-weight:700">6-Month Attendance Trend</h6><div class="chart-wrap"><canvas id="lineChart"></canvas></div></div></div>
      <div class="col-md-5"><div class="card p-4 h-100"><h6 class="mb-3" style="font-weight:700">Department Breakdown</h6><div class="chart-wrap"><canvas id="deptChart"></canvas></div></div></div>
    </div>
    <div class="card p-4"><h6 class="mb-3" style="font-weight:700">Top 10 Most Present Students</h6><div class="chart-wrap-tall"><canvas id="topChart"></canvas></div></div>"""
    scripts = f"""<script>
    const lCtx=document.getElementById('lineChart').getContext('2d');
    const lg=lCtx.createLinearGradient(0,0,0,220);
    lg.addColorStop(0,'rgba(99,102,241,.4)');lg.addColorStop(1,'rgba(99,102,241,0)');
    new Chart(lCtx,{{type:'line',data:{{labels:{j(monthly_labels)},datasets:[{{label:'Students Present',data:{j(monthly_counts)},borderColor:'#6366f1',backgroundColor:lg,borderWidth:2.5,fill:true,tension:.4}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{beginAtZero:true,ticks:{{stepSize:1,color:'#94a3b8'}}}},x:{{grid:{{display:false}},ticks:{{color:'#94a3b8'}}}}}}}}}});
    new Chart(document.getElementById('deptChart').getContext('2d'),{{
      type:'doughnut',
      data:{{labels:{j(dept_labels)},datasets:[{{data:{j(dept_vals)},backgroundColor:['#6366f1','#22c55e','#f59e0b','#ef4444','#14b8a6','#a855f7']}}]}},
      options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{position:'bottom'}}}}}}
    }});
    new Chart(document.getElementById('topChart').getContext('2d'),{{
      type:'bar',
      data:{{labels:{j(top_labels)},datasets:[{{data:{j(top_vals)},backgroundColor:'#6366f1',borderRadius:6}}]}},
      options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{beginAtZero:true,ticks:{{stepSize:1,color:'#94a3b8'}}}},x:{{grid:{{display:false}},ticks:{{color:'#94a3b8',maxRotation:45,minRotation:0}}}}}}}}
    }});
    </script>"""
    return render("Analytics", content, scripts)


@app.route("/send_daily_summary_now", methods=["POST"])
def send_daily_summary_now():
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    if not mail_configured():
        flash("Email is not configured. Set MAIL_USERNAME and MAIL_PASSWORD first.", "warning")
        return redirect(url_for("dashboard"))
    if IS_PYTHONANYWHERE:
        send_daily_summary()
        flash("Daily attendance summary emails processed.", "success")
    else:
        threading.Thread(target=send_daily_summary, daemon=True).start()
        flash("Daily attendance summary emails have been queued.", "success")
    return redirect(url_for("dashboard"))


# ======================= ADMIN: LOW ATTENDANCE =======================
@app.route("/low_attendance")
def low_attendance():
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    today = date.today()
    month_str = today.strftime("%Y-%m")
    total_working = today.day
    low_students = []
    with db_conn() as db:
        studs = db.execute(
            "SELECT id, full_name, username, department, year FROM users WHERE role='student' AND status='Approved'"
        ).fetchall()
        for s in studs:
            present = db.execute(
                f"SELECT COUNT(DISTINCT date) FROM attendance WHERE {attendance_filter_sql()} AND strftime('%Y-%m', date)=?",
                (s["id"], s["full_name"], month_str),
            ).fetchone()[0]
            pct = round(present / total_working * 100) if total_working else 0
            if pct < 75:
                low_students.append(
                    {
                        "name": s["full_name"],
                        "username": s["username"],
                        "dept": s["department"] or "—",
                        "year": s["year"] or "—",
                        "present": present,
                        "absent": max(0, total_working - present),
                        "pct": pct,
                    }
                )
    low_students.sort(key=lambda item: item["pct"])
    rows = "".join(
        [
            f"""<tr>
              <td><div style="font-weight:600">{h(s['name'])}</div><div style="font-size:10.5px;color:var(--text-muted)">{h(s['dept'])} &bull; {h(s['year'])}</div></td>
              <td><code>{h(s['username'])}</code></td>
              <td>{s['present']}</td>
              <td>{s['absent']}</td>
              <td><strong style="color:{'#ef4444' if s['pct']<50 else '#f59e0b'}">{s['pct']}%</strong></td>
            </tr>"""
            for s in low_students
        ]
    )
    content = f"""
    <div class="row g-4 mb-4">
      <div class="col-6 col-md-4"><div class="stat-card rose"><div class="value">{len(low_students)}</div><div class="label">Students Below 75%</div></div></div>
      <div class="col-6 col-md-4"><div class="stat-card orange"><div class="value">{total_working}</div><div class="label">Days Elapsed This Month</div></div></div>
      <div class="col-12 col-md-4"><div class="stat-card teal"><div class="value">{h(today.strftime('%b %Y'))}</div><div class="label">Current Month</div></div></div>
    </div>
    <div class="card table-card">
      <div class="p-4 pb-0 d-flex justify-content-between align-items-center flex-wrap gap-2">
        <div><h6 class="mb-1" style="font-weight:700">Low Attendance Report — {h(today.strftime('%B %Y'))}</h6><small style="color:var(--text-muted)">{len(low_students)} student(s) below 75%</small></div>
        <button onclick="window.print()" class="btn btn-sm btn-outline-secondary no-print"><i class="bi bi-printer me-1"></i>Print</button>
      </div>
      <div class="p-4 table-responsive">
        <table class="table mb-0">
          <thead><tr><th>Student</th><th>Roll No</th><th>Present</th><th>Absent</th><th>Rate</th></tr></thead>
          <tbody>{rows or '<tr><td colspan=5 class="text-center py-5" style="color:var(--text-muted)">All students are at or above 75%!</td></tr>'}</tbody>
        </table>
      </div>
    </div>"""
    return render("Low Attendance", content)


# ======================= ADMIN: RETRAIN =======================
@app.route("/retrain", methods=["POST"])
def retrain():
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    count = (
        len([f for f in os.listdir(DATASET_DIR) if f.lower().endswith(".jpg")])
        if os.path.exists(DATASET_DIR)
        else 0
    )
    if train_model():
        flash(f"Model retrained successfully using {count} face image(s).", "success")
    else:
        flash("No face images found in dataset. Register students first.", "warning")
    return redirect(url_for("dashboard"))


# ======================= BROWSER-BASED LIVE SCANNER =======================
@app.route("/live_scanner")
def live_scanner():
    if "user_id" not in session:
        return redirect(url_for("login"))
    if session.get("role") != "admin":
        flash("Access denied. Only admins can access the live scanner.", "danger")
        return redirect(url_for("dashboard"))
    if not model_loaded and not load_model():
        flash("Model not trained yet. Register and approve students first.", "warning")
        return redirect(url_for("dashboard"))

    content = """
    <div id="attPopupContainer" style="position:fixed;bottom:24px;right:24px;z-index:9999;display:flex;flex-direction:column;gap:12px;pointer-events:none;"></div>
    <div class="row g-4">
      <div class="col-md-8">
        <div class="card p-4">
          <div class="d-flex align-items-center justify-content-between mb-3 flex-wrap gap-2">
            <div class="d-flex align-items-center gap-2 flex-wrap">
              <span class="live-dot" id="scanDot" style="background:#94a3b8;animation:none"></span>
              <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Live Scanner</h6>
              <span id="scanStatus" class="cam-status-pill">Idle</span>
            </div>
            <div class="scan-controls" id="scanControls">
              <button id="switchCamBtn" class="btn btn-outline-secondary btn-sm btn-mobile-lg" title="Switch Front / Rear Camera"><i class="bi bi-arrow-repeat me-1"></i><span id="camLabel">Front</span></button>
              <button id="startScanBtn" class="btn btn-primary btn-sm btn-mobile-lg"><i class="bi bi-camera-video-fill me-1"></i>Start Camera</button>
              <button id="stopScanBtn" class="btn btn-outline-danger btn-sm btn-mobile-lg" style="display:none"><i class="bi bi-stop-fill me-1"></i>Stop</button>
            </div>
          </div>
          <div id="scanAlert" class="alert py-2 px-3 mb-3" style="display:none;font-size:12.5px">
            <strong id="scanAlertTitle" class="d-block mb-1"></strong>
            <span id="scanAlertDetail"></span>
            <div class="mt-2 d-flex gap-2 flex-wrap">
              <button type="button" id="retryScanBtn" class="btn btn-sm btn-outline-danger"><i class="bi bi-arrow-clockwise me-1"></i>Retry Camera Access</button>
            </div>
          </div>
          <div class="camera-frame" style="min-height:280px;display:flex;align-items:center;justify-content:center">
            <div class="camera-overlay" id="liveBadge" style="display:none"><span class="live-dot" style="width:5px;height:5px;margin-right:3px"></span> LIVE</div>
            <video id="scanVideo" autoplay playsinline webkit-playsinline muted style="display:none"></video>
            <canvas id="scanOverlay" class="overlay"></canvas>
            <div id="scanPlaceholder" style="padding:52px 18px;color:#94a3b8;text-align:center">
              <i class="bi bi-camera-video" style="font-size:46px;display:block;margin-bottom:10px"></i>
              Tap <strong>Start Camera</strong> to begin scanning.<br>
              <small>Allow Camera permission when your phone asks.</small>
            </div>
          </div>
        </div>
      </div>
      <div class="col-md-4">
        <div class="card p-4 h-100 d-flex flex-column">
          <h6 class="mb-3" style="font-weight:700;color:var(--text-primary)"><i class="bi bi-info-circle me-2 text-primary"></i>Scanner Guide</h6>
          <ul class="list-unstyled" style="font-size:13px;color:var(--text-secondary)">
            <li class="mb-2">1. Ensure good lighting on the student's face.</li>
            <li class="mb-2">2. Look directly at the camera from ~50 cm.</li>
            <li class="mb-2">3. <strong>Green</strong> = verified &bull; <strong>Orange</strong> = blink needed &bull; <strong>Red</strong> = unknown.</li>
            <li class="mb-2">4. <strong>Blink once</strong> to prove liveness — static photos won't pass.</li>
          </ul>
          <div class="mt-auto p-3 rounded-3" style="background:#f0fdf4;border:1px solid #bbf7d0">
            <div style="font-size:12px;color:#15803d;font-weight:600"><i class="bi bi-shield-check me-1"></i>Mobile Camera Ready</div>
            <div style="font-size:11px;color:#16a34a;margin-top:2px">Uses HTTPS front/rear camera access. If blocked, allow Camera in site settings and tap Retry.</div>
          </div>
          <div class="mt-3">
            <a href="/records" class="btn btn-outline-primary w-100 btn-sm btn-mobile-lg"><i class="bi bi-journal-richtext me-2"></i>View Today's Records</a>
          </div>
        </div>
      </div>
    </div>"""
    scripts = """<script>
    const video = document.getElementById('scanVideo');
    const overlay = document.getElementById('scanOverlay');
    const placeholder = document.getElementById('scanPlaceholder');
    const startBtn = document.getElementById('startScanBtn');
    const stopBtn = document.getElementById('stopScanBtn');
    const switchCamBtn = document.getElementById('switchCamBtn');
    const camLabel = document.getElementById('camLabel');
    const statusEl = document.getElementById('scanStatus');
    const dotEl = document.getElementById('scanDot');
    const liveBadge = document.getElementById('liveBadge');
    const scanAlert = document.getElementById('scanAlert');
    const scanAlertTitle = document.getElementById('scanAlertTitle');
    const scanAlertDetail = document.getElementById('scanAlertDetail');
    const retryScanBtn = document.getElementById('retryScanBtn');
    const captureCanvas = document.createElement('canvas');

    let stream = null;
    let timer = null;
    let inFlight = false;
    let scanBusy = false;
    let facingMode = 'user';
    let actualFacing = 'user';
    let wakeLock = null;
    let lastFaces = [];
    let lastFrameSize = { w: 480, h: 360 };

    function setScanStatus(text, cls){
      statusEl.textContent = text;
      statusEl.className = 'cam-status-pill' + (cls ? ' ' + cls : '');
    }
    function showScanAlert(info){
      scanAlert.className = 'alert py-2 px-3 mb-3 alert-' + (info.kind || 'danger');
      scanAlertTitle.textContent = info.title;
      scanAlertDetail.textContent = info.detail;
      retryScanBtn.style.display = info.canRetry === false ? 'none' : 'inline-flex';
      scanAlert.style.display = 'block';
    }
    function hideScanAlert(){
      scanAlert.style.display = 'none';
    }
    async function requestWakeLock(){
      try {
        if('wakeLock' in navigator && !wakeLock){
          wakeLock = await navigator.wakeLock.request('screen');
          wakeLock.addEventListener('release', () => { wakeLock = null; });
        }
      } catch(_){}
    }
    async function releaseWakeLock(){
      try {
        if(wakeLock){ await wakeLock.release(); wakeLock = null; }
      } catch(_){ wakeLock = null; }
    }

    function showAttPopup(name, time, date){
      const container = document.getElementById('attPopupContainer');
      const popup = document.createElement('div');
      popup.style.cssText = 'background:#fff;border-left:5px solid #22c55e;border-radius:14px;padding:12px 16px;box-shadow:0 20px 50px rgba(0,0,0,.18);display:flex;align-items:center;gap:12px;width:100%;max-width:340px;pointer-events:all;';
      popup.innerHTML = `<div style="font-size:20px">✅</div><div style="flex:1;min-width:0"><div style="font-size:12.5px;font-weight:700;color:#0f172a">Attendance Marked!</div><div style="font-size:12.5px;font-weight:600;color:#15803d;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escapeHtml(name)}</div><div style="font-size:11px;color:#64748b">${escapeHtml(time)} | ${escapeHtml(date)}</div></div>`;
      container.appendChild(popup);
      setTimeout(()=>{ popup.remove(); }, 5000);
    }

    function clearOverlay(){
      const ctx = overlay.getContext('2d');
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, overlay.width, overlay.height);
    }

    function drawFaces(faces, fw, fh){
      lastFaces = faces || [];
      lastFrameSize = { w: fw, h: fh };
      if(!stream || !video.videoWidth || !fw || !fh){ clearOverlay(); return; }

      const vRect = video.getBoundingClientRect();
      const oRect = overlay.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cssW = Math.max(1, oRect.width);
      const cssH = Math.max(1, oRect.height);
      overlay.width = Math.round(cssW * dpr);
      overlay.height = Math.round(cssH * dpr);
      const ctx = overlay.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      const contW = vRect.width;
      const contH = vRect.height;
      const frameRatio = fw / fh;
      const contRatio = contW / contH;
      let drawW, drawH, innerX, innerY;
      if(contRatio > frameRatio){
        drawH = contH;
        drawW = contH * frameRatio;
        innerX = (contW - drawW) / 2;
        innerY = 0;
      } else {
        drawW = contW;
        drawH = contW / frameRatio;
        innerX = 0;
        innerY = (contH - drawH) / 2;
      }
      const offX = (vRect.left - oRect.left) + innerX;
      const offY = (vRect.top - oRect.top) + innerY;
      const sx = drawW / fw;
      const sy = drawH / fh;
      const mirrored = actualFacing === 'user';

      lastFaces.forEach(f => {
        const color = f.status === 'verified' ? '#22c55e' : (f.status === 'blink' ? '#f59e0b' : '#ef4444');
        const w = f.w * sx;
        const h = f.h * sy;
        const x = mirrored ? (offX + drawW - (f.x + f.w) * sx) : (offX + f.x * sx);
        const y = offY + f.y * sy;
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, w, h);
        ctx.font = '600 12.5px Inter, sans-serif';
        const label = f.label || '';
        const tw = ctx.measureText(label).width + 14;
        const lx = Math.max(offX, Math.min(x, offX + drawW - tw));
        const ty = Math.max(offY, y - 24);
        ctx.fillStyle = color;
        ctx.fillRect(lx, ty, tw, 22);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, lx + 7, ty + 15);
      });
    }

    function stopScanner(statusText){
      if(timer){ clearInterval(timer); timer = null; }
      inFlight = false;
      lastFaces = [];
      releaseWakeLock();
      const s = stream;
      stream = null;
      SmartCam.stopStream(s, video);
      video.style.display = 'none';
      placeholder.style.display = 'block';
      liveBadge.style.display = 'none';
      startBtn.style.display = 'inline-flex';
      stopBtn.style.display = 'none';
      setScanStatus(statusText || 'Stopped', statusText === 'Paused' ? 'warn' : '');
      dotEl.style.background = '#94a3b8';
      dotEl.style.animation = 'none';
      clearOverlay();
    }

    async function scanOnce(){
      if(!stream || inFlight || !video.videoWidth || !video.videoHeight) return;
      inFlight = true;
      const fw = 480;
      const fh = Math.round(video.videoHeight * (fw / video.videoWidth));
      captureCanvas.width = fw;
      captureCanvas.height = fh;
      captureCanvas.getContext('2d').drawImage(video, 0, 0, fw, fh);
      const image = captureCanvas.toDataURL('image/jpeg', 0.65);
      try {
        const res = await fetch('/api/scan_frame', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': getCsrfToken() },
          body: JSON.stringify({ image })
        });
        const data = await res.json();
        if(!stream) return;
        if(res.ok && data.ok){
          drawFaces(data.faces || [], data.frame_w || fw, data.frame_h || fh);
          (data.faces || []).forEach(f => {
            if(f.newly_marked){
              showAttPopup(f.name, f.time, f.date);
            }
          });
        } else {
          setScanStatus(data.error || 'Scan error', 'err');
        }
      } catch(e){
        if(stream) setScanStatus('Network issue...', 'warn');
      } finally {
        inFlight = false;
      }
    }

    async function startScanner(){
      if(scanBusy) return false;
      scanBusy = true;
      hideScanAlert();
      startBtn.disabled = true;
      switchCamBtn.disabled = true;
      setScanStatus('Requesting...', 'warn');
      try {
        const nextStream = await SmartCam.openStream(facingMode, 640, 480);
        stream = nextStream;
        actualFacing = SmartCam.getActualFacing(stream, facingMode);
        camLabel.textContent = actualFacing === 'user' ? 'Front' : 'Rear';
        const track = stream.getVideoTracks()[0];
        if(track){
          track.addEventListener('ended', () => {
            if(stream){
              stopScanner('Paused');
              showScanAlert({
                title: 'Camera Paused',
                detail: 'The camera stopped (for example due to another app or call). Tap Retry to resume scanning.',
                canRetry: true,
                kind: 'warning'
              });
            }
          });
        }
        await SmartCam.attachVideo(video, stream, actualFacing);
        placeholder.style.display = 'none';
        video.style.display = 'block';
        liveBadge.style.display = 'flex';
        startBtn.style.display = 'none';
        stopBtn.style.display = 'inline-flex';
        setScanStatus('Scanning (' + (actualFacing === 'user' ? 'Front' : 'Rear') + ')', 'ok');
        dotEl.style.background = '#22c55e';
        dotEl.style.animation = 'pulse 1.5s infinite';
        requestWakeLock();
        timer = setInterval(scanOnce, 450);
        return true;
      } catch(err){
        stopScanner('Blocked');
        setScanStatus('Camera Blocked', 'err');
        showScanAlert(SmartCam.describeError(err));
        return false;
      } finally {
        startBtn.disabled = false;
        switchCamBtn.disabled = false;
        scanBusy = false;
      }
    }

    (async () => {
      if(!window.isSecureContext){
        setScanStatus('HTTPS needed', 'warn');
        showScanAlert(SmartCam.describeError({ name: 'SecurityError' }));
      } else if(SmartCam.isInAppBrowser()){
        setScanStatus('In-app browser', 'warn');
        showScanAlert(SmartCam.describeError({ name: 'Unknown' }));
      } else {
        const perm = await SmartCam.queryPermission();
        if(perm === 'denied'){
          setScanStatus('Blocked', 'err');
          showScanAlert(SmartCam.describeError({ name: 'NotAllowedError' }));
        } else if(perm === 'granted'){
          setScanStatus('Ready', 'ok');
        }
      }
    })();

    startBtn.addEventListener('click', startScanner);
    retryScanBtn.addEventListener('click', startScanner);
    switchCamBtn.addEventListener('click', async () => {
      const prevFacing = facingMode;
      const nextFacing = facingMode === 'user' ? 'environment' : 'user';
      facingMode = nextFacing;
      camLabel.textContent = facingMode === 'user' ? 'Front' : 'Rear';
      if(stream){
        stopScanner('Switching...');
        await SmartCam.wait(220);
        const ok = await startScanner();
        if(!ok){
          facingMode = prevFacing;
          camLabel.textContent = facingMode === 'user' ? 'Front' : 'Rear';
        }
      }
    });
    stopBtn.addEventListener('click', () => stopScanner('Stopped'));
    window.addEventListener('beforeunload', () => stopScanner('Stopped'));
    window.addEventListener('resize', () => { if(lastFaces.length) drawFaces(lastFaces, lastFrameSize.w, lastFrameSize.h); });
    window.addEventListener('orientationchange', () => setTimeout(() => { if(lastFaces.length) drawFaces(lastFaces, lastFrameSize.w, lastFrameSize.h); }, 250));
    document.addEventListener('visibilitychange', () => {
      if(document.hidden && stream){
        stopScanner('Paused');
      }
    });
    </script>"""
    return render("Scanner", content, scripts)


@app.route("/api/scan_frame", methods=["POST"])
def api_scan_frame():
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "Authentication required."}), 401
    if session.get("role") != "admin":
        return jsonify({"ok": False, "error": "Admin access required."}), 403
    if not model_loaded and not load_model():
        return jsonify({"ok": False, "error": "Model not trained yet."}), 400

    payload = request.get_json(silent=True) or {}
    frame = decode_data_url_image(payload.get("image"))
    if frame is None:
        return jsonify({"ok": False, "error": "Invalid frame."}), 400

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fh, fw = gray.shape[:2]
    detected = face_cascade.detectMultiScale(gray, 1.3, 5)
    results = []

    with db_conn() as db:
        for (x, y, w, h_box) in detected:
            roi = cv2.resize(gray[y : y + h_box, x : x + w], FACE_SIZE)
            with model_lock:
                if not model_loaded:
                    return jsonify({"ok": False, "error": "Model not trained yet."}), 400
                uid, conf = recognizer.predict(roi)

            if conf < CONFIDENCE_THRESHOLD:
                user = db.execute(
                    "SELECT * FROM users WHERE id=? AND role='student' AND status='Approved'",
                    (int(uid),),
                ).fetchone()
                if not user:
                    results.append(
                        {"x": int(x), "y": int(y), "w": int(w), "h": int(h_box), "status": "unknown", "label": "Unknown"}
                    )
                    continue

                with tracker_lock:
                    _cleanup_trackers()
                    state = blink_tracker.setdefault(
                        int(uid),
                        {"prev_eyes_open": None, "blink_count": 0, "verified": False, "updated": time.time()},
                    )
                    state["updated"] = time.time()
                    if not state["verified"]:
                        raw_roi = gray[y : y + h_box, x : x + w]
                        eyes = eye_cascade.detectMultiScale(
                            raw_roi,
                            scaleFactor=1.1,
                            minNeighbors=5,
                            minSize=(max(10, int(w * 0.1)), max(10, int(h_box * 0.1))),
                        )
                        eyes_open = len(eyes) >= 2
                        if state["prev_eyes_open"] is True and not eyes_open:
                            state["blink_count"] += 1
                        state["prev_eyes_open"] = eyes_open
                        if state["blink_count"] >= 1:
                            state["verified"] = True
                    verified = state["verified"]

                if verified:
                    today_str = date.today().strftime("%Y-%m-%d")
                    now_time = datetime.now().strftime("%H:%M:%S")
                    newly_marked = False
                    exists = db.execute(
                        f"SELECT id FROM attendance WHERE {attendance_filter_sql()} AND date=?",
                        (user["id"], user["full_name"], today_str),
                    ).fetchone()
                    if not exists:
                        db.execute(
                            """INSERT INTO attendance (student_name, student_id, date, time, entry_type, marked_by)
                               VALUES (?, ?, ?, ?, 'auto', 'system')""",
                            (user["full_name"], user["id"], today_str, now_time),
                        )
                        db.commit()
                        newly_marked = True
                        with tracker_lock:
                            attendance_events[int(uid)] = {
                                "name": user["full_name"],
                                "date": today_str,
                                "time": now_time,
                                "new": True,
                                "ts": time.time(),
                            }
                        send_attendance_email(user["email"], user["full_name"], today_str, now_time, "auto")
                    results.append(
                        {
                            "x": int(x),
                            "y": int(y),
                            "w": int(w),
                            "h": int(h_box),
                            "status": "verified",
                            "label": f"{user['full_name']} [LIVE]",
                            "name": user["full_name"],
                            "date": today_str,
                            "time": now_time,
                            "newly_marked": newly_marked,
                        }
                    )
                else:
                    results.append(
                        {
                            "x": int(x),
                            "y": int(y),
                            "w": int(w),
                            "h": int(h_box),
                            "status": "blink",
                            "label": f"{user['full_name']} — Blink to verify",
                        }
                    )
            else:
                results.append(
                    {"x": int(x), "y": int(y), "w": int(w), "h": int(h_box), "status": "unknown", "label": "Unknown"}
                )

    return jsonify({"ok": True, "faces": results, "frame_w": fw, "frame_h": fh})


# ======================= EXPORT EXCEL =======================
@app.route("/export_excel")
def export_excel():
    if session.get("role") != "admin":
        return redirect(url_for("dashboard"))
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    with db_conn() as db:
        rows = db.execute(
            "SELECT student_name, date, time, entry_type, notes, marked_by FROM attendance ORDER BY date DESC, time DESC"
        ).fetchall()

    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance Report"
    ws.merge_cells("A1:F1")
    ws["A1"] = "POTE PATIL COLLEGE — SmartScan Attendance Report"
    ws["A1"].font = Font(name="Calibri", bold=True, size=14, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="6366F1")
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 36
    ws.merge_cells("A2:F2")
    ws["A2"] = f"Generated on {datetime.now().strftime('%d %B %Y at %H:%M:%S')}"
    ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="94A3B8")
    ws["A2"].alignment = Alignment(horizontal="center")

    headers = ["Student Name", "Date", "Time", "Entry Type", "Notes", "Marked By"]
    thin = Side(style="thin", color="D1D5DB")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill("solid", fgColor="E0E7FF")
    for col, title in enumerate(headers, 1):
        cell = ws.cell(row=3, column=col, value=title)
        cell.font = Font(name="Calibri", bold=True, size=11, color="4338CA")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

    fill_light = PatternFill("solid", fgColor="FAFAFA")
    fill_alt = PatternFill("solid", fgColor="F0F4FF")
    fill_manual = PatternFill("solid", fgColor="DBEAFE")
    for i, row in enumerate(rows, 4):
        fill = fill_manual if row["entry_type"] == "manual" else (fill_alt if i % 2 == 0 else fill_light)
        data = [
            row["student_name"],
            row["date"],
            row["time"],
            "Manual" if row["entry_type"] == "manual" else "Auto",
            row["notes"] or "",
            row["marked_by"] or "system",
        ]
        for col, val in enumerate(data, 1):
            cell = ws.cell(row=i, column=col, value=val)
            cell.fill = fill
            cell.font = Font(name="Calibri", size=10)
            cell.alignment = Alignment(vertical="center")
            cell.border = border

    for col, width in enumerate((30, 14, 12, 14, 30, 20), 1):
        ws.column_dimensions[get_column_letter(col)].width = width

    ws2 = wb.create_sheet("Summary")
    ws2["A1"] = "Summary"
    ws2["A1"].font = Font(bold=True, size=12)
    total = len(rows)
    manual = sum(1 for r in rows if r["entry_type"] == "manual")
    for idx, (label, val) in enumerate(
        [
            ("Total Records", total),
            ("Auto (Face)", total - manual),
            ("Manual Entries", manual),
            ("Report Date", datetime.now().strftime("%Y-%m-%d")),
        ],
        2,
    ):
        ws2.cell(row=idx, column=1, value=label).font = Font(bold=True)
        ws2.cell(row=idx, column=2, value=val)

    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    download_name = f"SmartScan_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return send_file(
        buffer,
        as_attachment=True,
        download_name=download_name,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


# ======================= SCHEDULER =======================
_debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
_enable_scheduler = os.environ.get(
    "ENABLE_SCHEDULER", "false" if IS_PYTHONANYWHERE else "true"
).lower() == "true"
_scheduler = None


def _start_scheduler():
    global _scheduler
    if not _enable_scheduler or _scheduler is not None:
        return
    if _debug_mode and os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        return
    _scheduler = BackgroundScheduler(timezone=os.environ.get("TIMEZONE", "Asia/Kolkata"))
    _scheduler.add_job(
        func=send_daily_summary,
        trigger="cron",
        hour=18,
        minute=0,
        id="daily_summary",
        replace_existing=True,
    )
    _scheduler.start()
    atexit.register(lambda: _scheduler.shutdown(wait=False) if _scheduler else None)


_start_scheduler()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    app.run(debug=_debug_mode, host=host, port=port)
