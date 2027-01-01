
from flask import Flask, request, redirect, url_for, session, flash, render_template_string, Response, jsonify
from flask_mail import Mail, Message
from apscheduler.schedulers.background import BackgroundScheduler
import sqlite3, cv2, os, hashlib, numpy as np, pandas as pd, math
from datetime import datetime, date, timedelta

app = Flask(__name__)
app.secret_key = "pote_patil_college_amravati_2026"

# ======================= MAIL CONFIG =======================
app.config['MAIL_SERVER']   = os.environ.get('MAIL_SERVER', 'smtp.gmail.com')
app.config['MAIL_PORT']     = int(os.environ.get('MAIL_PORT', 587))
app.config['MAIL_USE_TLS']  = True
app.config['MAIL_USERNAME'] = os.environ.get('MAIL_USERNAME', '')
app.config['MAIL_PASSWORD'] = os.environ.get('MAIL_PASSWORD', '')
app.config['MAIL_DEFAULT_SENDER'] = os.environ.get('MAIL_USERNAME', 'noreply@smartscan.app')
mail = Mail(app)

# ======================= DATABASE =======================
def init_db():
    for d in ["dataset", "exports"]:
        if not os.path.exists(d): os.makedirs(d)
    conn = sqlite3.connect("attendance.db")
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE, password TEXT, full_name TEXT, email TEXT,
        role TEXT DEFAULT 'student', status TEXT DEFAULT 'Pending',
        department TEXT DEFAULT '', year TEXT DEFAULT '', phone TEXT DEFAULT '',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    c.execute("""CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_name TEXT, student_id INTEGER, date TEXT, time TEXT,
        entry_type TEXT DEFAULT 'auto', notes TEXT DEFAULT '',
        marked_by TEXT DEFAULT 'system',
        FOREIGN KEY(student_id) REFERENCES users(id))""")
    for col in [("email","''"),("department","''"),("year","''"),("phone","''")]:
        try: c.execute(f"ALTER TABLE users ADD COLUMN {col[0]} TEXT DEFAULT {col[1]}")
        except: pass
    for col in [("entry_type","'auto'"),("notes","''"),("marked_by","'system'")]:
        try: c.execute(f"ALTER TABLE attendance ADD COLUMN {col[0]} TEXT DEFAULT {col[1]}")
        except: pass
    hpw = hashlib.sha256("admin123".encode()).hexdigest()
    c.execute("INSERT OR IGNORE INTO users (username,password,full_name,role,status) VALUES (?,?,?,?,?)",
              ('admin', hpw, 'System Administrator', 'admin', 'Approved'))
    conn.commit(); conn.close()

init_db()

def get_db():
    conn = sqlite3.connect("attendance.db")
    conn.row_factory = sqlite3.Row
    return conn

# ======================= FACE RECOGNITION =======================
# FIX: defined only ONCE each
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
recognizer   = cv2.face.LBPHFaceRecognizer_create()

attendance_events = {}

def train_model():
    import re
    path = 'dataset'
    image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
    faces, ids = [], []
    for img_path in image_paths:
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            filename = os.path.split(img_path)[-1]
            match = re.search(r'_id(\d+)_', filename)
            if match:
                uid = int(match.group(1))
            else:
                uid = int(filename.split(".")[1])
            faces.append(img); ids.append(uid)
        except: pass
    if faces:
        recognizer.train(faces, np.array(ids))
        recognizer.save('trainer.yml')
        return True
    return False

# ======================= EMAIL =======================
def send_approval_email(to_email, full_name, username):
    if not to_email or not app.config['MAIL_USERNAME']: return
    try:
        msg = Message(subject="✅ SmartScan – Account Approved!", recipients=[to_email])
        msg.html = f"""<div style="font-family:Inter,Arial,sans-serif;max-width:560px;margin:auto;background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,.08)">
          <div style="background:linear-gradient(135deg,#6366f1,#a855f7);padding:40px 32px;text-align:center">
            <h1 style="color:#fff;margin:0;font-size:24px;font-weight:700">SmartScan</h1>
            <p style="color:rgba(255,255,255,.8);margin:6px 0 0;font-size:13px">Pote Patil College, Amravati</p>
          </div>
          <div style="padding:36px 32px">
            <h2 style="color:#0f172a;font-size:20px;margin:0 0 8px">Hello, {full_name.split()[0]}!</h2>
            <p style="color:#475569;font-size:14px;line-height:1.7">Your account has been <strong style="color:#22c55e">approved</strong>! Login with username: <code style="background:#e0e7ff;color:#4338ca;padding:2px 8px;border-radius:4px">{username}</code></p>
            <a href="#" style="display:block;background:linear-gradient(135deg,#6366f1,#a855f7);color:#fff;text-align:center;padding:14px;border-radius:10px;text-decoration:none;font-weight:600;margin-top:20px">Sign In to SmartScan →</a>
            <p style="color:#94a3b8;font-size:12px;text-align:center;margin-top:20px">If you did not register, ignore this email.</p>
          </div>
        </div>"""
        mail.send(msg)
    except Exception as e: print(f"[Mail Error] {e}")

def send_attendance_email(to_email, full_name, att_date, att_time, entry_type='auto'):
    if not to_email or not app.config['MAIL_USERNAME']: return
    try:
        entry_label = 'Manual Entry' if entry_type == 'manual' else 'Face Recognition (Auto)'
        entry_icon  = '✏️' if entry_type == 'manual' else '📸'
        msg = Message(subject="✅ SmartScan — Attendance Marked!", recipients=[to_email])
        msg.html = f"""
        <div style="font-family:Inter,Arial,sans-serif;max-width:560px;margin:auto;background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,.08)">
          <div style="background:linear-gradient(135deg,#22c55e,#16a34a);padding:40px 32px;text-align:center">
            <h1 style="color:#fff;margin:0;font-size:24px;font-weight:700">SmartScan</h1>
            <p style="color:rgba(255,255,255,.8);margin:6px 0 0;font-size:13px">Pote Patil College, Amravati</p>
          </div>
          <div style="padding:36px 32px">
            <h2 style="color:#0f172a;font-size:20px;margin:0 0 8px">Hello, {full_name.split()[0]}! 👋</h2>
            <p style="color:#475569;font-size:14px;line-height:1.7">Your attendance has been successfully recorded.</p>
            <div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:12px;padding:20px;margin:20px 0">
              <table style="width:100%;font-size:13.5px;color:#0f172a">
                <tr><td style="padding:7px 0;color:#64748b;font-weight:600">👤 Name</td><td style="padding:7px 0;font-weight:700">{full_name}</td></tr>
                <tr><td style="padding:7px 0;color:#64748b;font-weight:600">📅 Date</td><td style="padding:7px 0;font-weight:700">{att_date}</td></tr>
                <tr><td style="padding:7px 0;color:#64748b;font-weight:600">🕐 Time</td><td style="padding:7px 0;font-weight:700">{att_time}</td></tr>
                <tr><td style="padding:7px 0;color:#64748b;font-weight:600">{entry_icon} Method</td><td style="padding:7px 0;font-weight:700">{entry_label}</td></tr>
              </table>
            </div>
            <div style="background:#fef9c3;border:1px solid #fde68a;border-radius:10px;padding:12px 16px;font-size:12.5px;color:#a16207;">
              <strong>⚠️ Not you?</strong> Please contact the administrator immediately.
            </div>
            <p style="color:#94a3b8;font-size:12px;text-align:center;margin-top:20px">This is an automated message from SmartScan — Pote Patil College</p>
          </div>
        </div>"""
        mail.send(msg)
    except Exception as e:
        print(f"[Attendance Mail Error] {e}")

def send_daily_summary():
    today_str = date.today().strftime("%Y-%m-%d")
    today_label = date.today().strftime("%d %B %Y")
    db = get_db()
    students = db.execute(
        "SELECT id, full_name, email, department, year FROM users WHERE role='student' AND status='Approved'"
    ).fetchall()
    for student in students:
        if not student['email']:
            continue
        att = db.execute(
            "SELECT time, entry_type FROM attendance WHERE student_name=? AND date=?",
            (student['full_name'], today_str)
        ).fetchone()
        is_present = att is not None
        att_time   = att['time'] if att else None
        entry_type = att['entry_type'] if att else None
        y, m = date.today().year, date.today().month
        month_str = f"{y}-{m:02d}"
        from calendar import monthrange
        _, num_days = monthrange(y, m)
        today_dt = date.today()
        total_working = sum(1 for d in range(1, num_days+1) if date(y, m, d) <= today_dt)
        month_present = db.execute(
            "SELECT COUNT(*) FROM attendance WHERE student_name=? AND strftime('%Y-%m', date)=?",
            (student['full_name'], month_str)
        ).fetchone()[0]
        month_absent = max(0, total_working - month_present)
        pct = round(month_present / total_working * 100) if total_working else 0
        status_color  = '#22c55e' if is_present else '#ef4444'
        status_label  = 'Present ✅' if is_present else 'Absent ❌'
        status_bg     = '#f0fdf4' if is_present else '#fef2f2'
        status_border = '#bbf7d0' if is_present else '#fca5a5'
        pct_color     = '#22c55e' if pct >= 75 else '#ef4444'
        bar_width     = pct
        warn_html = ""
        if pct < 75:
            warn_html = """<div style="background:#fef9c3;border:1px solid #fde68a;border-radius:10px;padding:12px 16px;margin-top:16px;font-size:13px;color:#a16207;">
              <strong>⚠️ Low Attendance Alert!</strong><br>Your attendance is below 75%. Please attend classes regularly to avoid academic consequences.</div>"""
        entry_html = ""
        if is_present and att_time:
            method = '✏️ Manual Entry' if entry_type == 'manual' else '📸 Face Recognition'
            entry_html = f"""
            <tr><td style="padding:7px 0;color:#64748b;font-weight:600">🕐 Time</td><td style="padding:7px 0;font-weight:700">{att_time}</td></tr>
            <tr><td style="padding:7px 0;color:#64748b;font-weight:600">📋 Method</td><td style="padding:7px 0;font-weight:700">{method}</td></tr>"""
        try:
            msg = Message(subject=f"📋 SmartScan Daily Summary — {today_label}", recipients=[student['email']])
            msg.html = f"""
            <div style="font-family:Inter,Arial,sans-serif;max-width:580px;margin:auto;background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,.08)">
              <div style="background:linear-gradient(135deg,#6366f1,#a855f7);padding:36px 32px;text-align:center">
                <h1 style="color:#fff;margin:0;font-size:24px;font-weight:800">SmartScan</h1>
                <p style="color:rgba(255,255,255,.75);margin:5px 0 0;font-size:13px">Pote Patil College, Amravati</p>
                <div style="background:rgba(255,255,255,.15);border-radius:20px;display:inline-block;padding:5px 18px;margin-top:12px;font-size:13px;color:#fff;font-weight:600">📅 Daily Summary — {today_label}</div>
              </div>
              <div style="padding:32px">
                <p style="color:#475569;font-size:14px;margin:0 0 20px">Hello, <strong style="color:#0f172a">{student['full_name'].split()[0]}</strong> 👋 Here is your attendance summary for today.</p>
                <div style="background:{status_bg};border:1px solid {status_border};border-radius:12px;padding:18px 20px;margin-bottom:20px">
                  <div style="font-size:12px;font-weight:700;color:#64748b;text-transform:uppercase;letter-spacing:.5px;margin-bottom:8px">Today's Status</div>
                  <table style="width:100%;font-size:13.5px;color:#0f172a">
                    <tr><td style="padding:7px 0;color:#64748b;font-weight:600">📛 Status</td><td style="padding:7px 0;font-weight:800;color:{status_color}">{status_label}</td></tr>
                    <tr><td style="padding:7px 0;color:#64748b;font-weight:600">📅 Date</td><td style="padding:7px 0;font-weight:700">{today_label}</td></tr>
                    {entry_html}
                  </table>
                </div>
                <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:18px 20px;margin-bottom:20px">
                  <div style="font-size:12px;font-weight:700;color:#64748b;text-transform:uppercase;letter-spacing:.5px;margin-bottom:14px">📊 {date.today().strftime('%B %Y')} Summary</div>
                  <div style="display:flex;gap:10px;margin-bottom:14px">
                    <div style="flex:1;background:#dcfce7;border-radius:10px;padding:14px;text-align:center;border:1px solid #bbf7d0"><div style="font-size:26px;font-weight:800;color:#15803d">{month_present}</div><div style="font-size:11px;color:#16a34a;font-weight:600">Days Present</div></div>
                    <div style="flex:1;background:#fee2e2;border-radius:10px;padding:14px;text-align:center;border:1px solid #fca5a5"><div style="font-size:26px;font-weight:800;color:#dc2626">{month_absent}</div><div style="font-size:11px;color:#ef4444;font-weight:600">Days Absent</div></div>
                    <div style="flex:1;background:#e0e7ff;border-radius:10px;padding:14px;text-align:center;border:1px solid #c7d2fe"><div style="font-size:26px;font-weight:800;color:{pct_color}">{pct}%</div><div style="font-size:11px;color:#4338ca;font-weight:600">Rate</div></div>
                  </div>
                  <div style="background:#e2e8f0;border-radius:99px;height:10px;overflow:hidden"><div style="width:{bar_width}%;height:100%;background:{pct_color};border-radius:99px;"></div></div>
                  <div style="display:flex;justify-content:space-between;margin-top:6px">
                    <span style="font-size:11px;color:#94a3b8">0%</span>
                    <span style="font-size:11px;color:#94a3b8;font-weight:600">{pct}% attended of {total_working} working days</span>
                    <span style="font-size:11px;color:#94a3b8">100%</span>
                  </div>
                  {warn_html}
                </div>
                <p style="color:#94a3b8;font-size:12px;text-align:center;margin-top:20px">This is an automated daily summary from SmartScan.<br>Pote Patil College of Engineering, Amravati — 2026</p>
              </div>
            </div>"""
            mail.send(msg)
            print(f"[Daily Summary] Sent to {student['full_name']} — {student['email']}")
        except Exception as e:
            print(f"[Daily Summary Error] {student['full_name']}: {e}")
    db.close()
    print(f"[Daily Summary] Completed for {today_label}")

# ======================= BASE TEMPLATE =======================
BASE = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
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
body{background:var(--bg);margin:0;color:var(--text-primary);}
.sidebar{background:var(--sidebar-bg);width:var(--sidebar-w);min-height:100vh;position:fixed;top:0;left:0;display:flex;flex-direction:column;z-index:1000;box-shadow:4px 0 24px rgba(0,0,0,.3);transition:transform .3s ease;}
.sidebar.collapsed{transform:translateX(calc(-1 * var(--sidebar-w)));}
.sidebar-brand{padding:26px 22px 18px;border-bottom:1px solid rgba(255,255,255,.07);}
.sidebar-brand .logo{display:flex;align-items:center;gap:12px;color:#fff;text-decoration:none;}
.sidebar-brand .logo .icon-wrap{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,var(--accent),#a855f7);display:flex;align-items:center;justify-content:center;font-size:19px;color:#fff;flex-shrink:0;box-shadow:0 4px 12px rgba(99,102,241,.4);}
.sidebar-brand .logo span{font-size:17px;font-weight:800;letter-spacing:-.3px;}
.sidebar-brand .logo small{display:block;font-size:9.5px;color:#475569;font-weight:400;}
.sidebar-nav{padding:14px 10px;flex:1;overflow-y:auto;}
.nav-section-label{font-size:9.5px;font-weight:700;color:#334155;text-transform:uppercase;letter-spacing:1.2px;padding:14px 12px 5px;}
.nav-link{display:flex;align-items:center;gap:10px;color:#64748b;padding:10px 13px;border-radius:10px;margin-bottom:2px;font-size:13px;font-weight:500;text-decoration:none;transition:all .18s;}
.nav-link i{font-size:15px;width:17px;text-align:center;flex-shrink:0;}
.nav-link:hover{background:rgba(255,255,255,.06);color:#e2e8f0;}
.nav-link.active{background:linear-gradient(135deg,rgba(99,102,241,.3),rgba(168,85,247,.2));color:var(--accent-light);border:1px solid rgba(99,102,241,.3);box-shadow:0 2px 8px rgba(99,102,241,.2);}
.nav-link.green-link{color:#4ade80!important;}
.nav-link.green-link:hover{background:rgba(34,197,94,.1);}
.nav-link.red-link{color:#f87171!important;}
.nav-link.red-link:hover{background:rgba(239,68,68,.1);}
.nav-badge{margin-left:auto;background:var(--warning);color:#fff;font-size:10px;border-radius:99px;padding:2px 7px;font-weight:700;}
.sidebar-user{padding:12px 16px;border-top:1px solid rgba(255,255,255,.07);display:flex;align-items:center;gap:10px;}
.user-avatar{width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,var(--accent),#a855f7);display:flex;align-items:center;justify-content:center;font-size:13px;color:#fff;font-weight:700;flex-shrink:0;box-shadow:0 2px 8px rgba(99,102,241,.3);}
.user-info{flex:1;overflow:hidden;}
.user-info .name{font-size:12px;font-weight:600;color:#e2e8f0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.user-info .role-lbl{font-size:10px;color:#475569;}
.sidebar-action-btn{color:#475569;font-size:15px;text-decoration:none;padding:4px 6px;border-radius:6px;}
.sidebar-action-btn:hover{color:#ef4444;background:rgba(239,68,68,.12);}
.sidebar-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:999;}
.sidebar-overlay.show{display:block;}
.main{margin-left:var(--sidebar-w);min-height:100vh;transition:margin-left .3s ease;display:flex;flex-direction:column;}
.main.expanded{margin-left:0;}
.topbar{background:var(--topbar-bg);padding:13px 26px;border-bottom:1px solid var(--border-color);display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:100;box-shadow:0 1px 4px rgba(0,0,0,.06);}
.topbar-left{display:flex;align-items:center;gap:12px;}
.hamburger-btn{background:none;border:none;cursor:pointer;color:var(--text-secondary);font-size:20px;padding:4px 8px;border-radius:8px;display:flex;align-items:center;transition:background .15s;}
.hamburger-btn:hover{background:var(--border-color);color:var(--text-primary);}
.topbar-title{font-size:16px;font-weight:700;color:var(--text-primary);}
.topbar-title small{display:block;font-size:10.5px;font-weight:400;color:var(--text-muted);}
.topbar-right{display:flex;align-items:center;gap:8px;}
.badge-role{background:linear-gradient(135deg,var(--accent),#a855f7);color:#fff;padding:5px 11px;border-radius:20px;font-size:10.5px;font-weight:600;}
.live-dot{width:7px;height:7px;border-radius:50%;background:var(--success);animation:pulse 1.5s infinite;display:inline-block;margin-right:3px;}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.8)}}
.topbar-clock{font-size:12px;font-weight:600;color:var(--text-muted);font-variant-numeric:tabular-nums;min-width:72px;}
.notif-btn{position:relative;background:none;border:none;cursor:pointer;color:var(--text-secondary);font-size:17px;padding:6px 8px;border-radius:8px;transition:background .15s;}
.notif-btn:hover{background:var(--border-color);color:var(--text-primary);}
.notif-badge{position:absolute;top:3px;right:3px;width:8px;height:8px;background:#ef4444;border-radius:50%;border:2px solid var(--topbar-bg);display:none;}
.notif-dropdown{position:absolute;right:0;top:calc(100% + 10px);width:330px;background:var(--card-bg);border:1px solid var(--border-color);border-radius:16px;box-shadow:0 20px 40px rgba(0,0,0,.18);z-index:9999;overflow:hidden;display:none;}
.notif-dropdown.show{display:block;animation:fadeDown .2s ease;}
@keyframes fadeDown{from{opacity:0;transform:translateY(-8px)}to{opacity:1;transform:translateY(0)}}
.notif-header{padding:14px 16px;border-bottom:1px solid var(--border-color);display:flex;justify-content:space-between;align-items:center;}
.notif-header h6{margin:0;font-size:12.5px;font-weight:700;color:var(--text-primary);}
.notif-item{padding:11px 16px;display:flex;align-items:center;gap:11px;border-bottom:1px solid var(--border-color);transition:background .15s;}
.notif-item:last-child{border-bottom:none;}
.notif-item:hover{background:var(--table-hover);}
.notif-icon{width:32px;height:32px;border-radius:9px;background:#dcfce7;display:flex;align-items:center;justify-content:center;font-size:14px;flex-shrink:0;}
.notif-text strong{font-size:12px;color:var(--text-primary);font-weight:600;display:block;}
.notif-text span{font-size:10.5px;color:var(--text-muted);}
.notif-empty{padding:28px;text-align:center;color:var(--text-muted);font-size:12.5px;}
.theme-toggle{background:var(--border-color);border:none;border-radius:99px;padding:5px 11px;cursor:pointer;display:flex;align-items:center;gap:5px;font-size:12px;font-weight:600;color:var(--text-secondary);transition:background .15s;}
.theme-toggle:hover{opacity:.8;}
.page-body{padding:24px 28px;flex:1;}
.card{border:1px solid var(--border-color);border-radius:var(--card-radius);box-shadow:0 1px 3px rgba(0,0,0,.06);background:var(--card-bg);}
.stat-card{border-radius:var(--card-radius);padding:22px;position:relative;overflow:hidden;transition:transform .2s,box-shadow .2s;border:none;}
.stat-card:hover{transform:translateY(-4px);box-shadow:0 14px 35px rgba(0,0,0,.18);}
.stat-card .bg-icon{position:absolute;right:-8px;bottom:-8px;font-size:76px;opacity:.08;color:#fff;line-height:1;}
.stat-card .icon{width:44px;height:44px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:19px;margin-bottom:14px;background:rgba(255,255,255,.2);}
.stat-card .value{font-size:2.3rem;font-weight:800;line-height:1;color:#fff;}
.stat-card .label{font-size:12px;font-weight:500;margin-top:5px;color:rgba(255,255,255,.72);}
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
.toast-custom{min-width:295px;border-radius:14px;padding:13px 15px;box-shadow:0 10px 30px rgba(0,0,0,.15);display:flex;align-items:center;gap:11px;animation:slideIn .3s cubic-bezier(.175,.885,.32,1.275);}
@keyframes slideIn{from{transform:translateX(120%);opacity:0}to{transform:translateX(0);opacity:1}}
.toast-success{background:#dcfce7;border-left:4px solid #22c55e;}
.toast-danger{background:#fee2e2;border-left:4px solid #ef4444;}
.toast-warning{background:#fef9c3;border-left:4px solid #f59e0b;}
.toast-info{background:#dbeafe;border-left:4px solid #3b82f6;}
.toast-icon{font-size:17px;}
.toast-success .toast-icon{color:#22c55e;}
.toast-danger .toast-icon{color:#ef4444;}
.toast-warning .toast-icon{color:#f59e0b;}
.toast-info .toast-icon{color:#3b82f6;}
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
.pw-toggle{position:absolute;right:11px;top:50%;transform:translateY(-50%);background:none;border:none;color:var(--text-muted);cursor:pointer;font-size:14px;z-index:5;padding:0;}
.pw-toggle:hover{color:var(--accent);}
.login-page{min-height:100vh;background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 45%,#0f1b4c 70%,#0f172a 100%);display:flex;align-items:center;justify-content:center;position:relative;overflow:hidden;}
.login-page::before{content:'';position:absolute;inset:0;background:radial-gradient(ellipse at 20% 50%,rgba(99,102,241,.18) 0%,transparent 60%),radial-gradient(ellipse at 80% 20%,rgba(168,85,247,.12) 0%,transparent 55%);}
.login-bg-shape{position:absolute;border-radius:50%;opacity:.04;background:#6366f1;animation:floatUp linear infinite;}
@keyframes floatUp{0%{transform:translateY(110vh) scale(1) rotate(0deg);opacity:0}10%{opacity:.07}90%{opacity:.07}100%{transform:translateY(-120px) scale(1.5) rotate(720deg);opacity:0}}
.login-card{background:rgba(255,255,255,.97);border-radius:24px;padding:44px;width:430px;box-shadow:0 30px 60px rgba(0,0,0,.4);position:relative;z-index:1;border:1px solid rgba(255,255,255,.15);}
.login-logo{width:58px;height:58px;border-radius:18px;background:linear-gradient(135deg,var(--accent),#a855f7);display:flex;align-items:center;justify-content:center;font-size:28px;color:#fff;margin:0 auto 22px;box-shadow:0 8px 20px rgba(99,102,241,.4);}
.camera-frame{border-radius:14px;overflow:hidden;box-shadow:0 8px 30px rgba(0,0,0,.2);position:relative;}
.camera-overlay{position:absolute;top:10px;left:10px;background:rgba(0,0,0,.6);color:#fff;padding:4px 10px;border-radius:99px;font-size:10.5px;font-weight:600;display:flex;align-items:center;gap:5px;z-index:5;}
.att-day{width:30px;height:30px;border-radius:8px;display:inline-flex;align-items:center;justify-content:center;font-size:10px;font-weight:600;margin:2px;cursor:default;transition:transform .15s;}
.att-day:hover{transform:scale(1.15);}
.att-present{background:#dcfce7;color:#15803d;}
.att-absent{background:#fee2e2;color:#dc2626;}
.att-future{background:var(--th-bg);color:var(--text-muted);}
[data-theme="dark"] .att-present{background:rgba(34,197,94,.2);color:#4ade80;}
[data-theme="dark"] .att-absent{background:rgba(239,68,68,.18);color:#f87171;}
::-webkit-scrollbar{width:5px;}::-webkit-scrollbar-track{background:transparent;}::-webkit-scrollbar-thumb{background:#cbd5e1;border-radius:99px;}
[data-theme="dark"] ::-webkit-scrollbar-thumb{background:#334155;}
.progress{border-radius:99px;height:8px;background:var(--border-color);}
.progress-bar{border-radius:99px;}
.footer{padding:16px 28px;border-top:1px solid var(--border-color);display:flex;align-items:center;justify-content:space-between;background:var(--card-bg);}
.footer span{font-size:11px;color:var(--text-muted);}
.fade-in{animation:fadeIn .4s ease;}
@keyframes fadeIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.modal-content{background:var(--card-bg);border:1px solid var(--border-color);border-radius:20px;}
.modal-header{border-bottom:1px solid var(--border-color);}
.modal-footer{border-top:1px solid var(--border-color);}
.modal-title{color:var(--text-primary);}
code{background:var(--code-bg);color:var(--accent);padding:2px 7px;border-radius:5px;font-size:12px;}
.alert{border-radius:12px;}
@media print{.sidebar,.topbar,.no-print{display:none!important;}.main{margin-left:0!important;}.page-body{padding:0!important;}.card{box-shadow:none!important;}}
@media(max-width:768px){.sidebar{transform:translateX(calc(-1 * var(--sidebar-w)));}.sidebar.mobile-open{transform:translateX(0);}.main{margin-left:0!important;}.page-body{padding:16px;}.topbar{padding:11px 14px;}}
</style>
</head>
<body>

{% with messages = get_flashed_messages(with_categories=true) %}
{% if messages %}
<div class="toast-container" id="toastBox">
{% for cat, m in messages %}
{% set icon = '✅' if cat=='success' else ('❌' if cat=='danger' else ('⚠️' if cat=='warning' else 'ℹ️')) %}
<div class="toast-custom toast-{{cat}} mb-2">
  <span class="toast-icon">{{icon}}</span>
  <span class="toast-text">{{m}}</span>
  <button class="toast-close" onclick="this.parentElement.remove()">×</button>
</div>
{% endfor %}
</div>
<script>setTimeout(()=>{const b=document.getElementById('toastBox');if(b){b.style.transition='opacity .4s';b.style.opacity='0';setTimeout(()=>b.remove(),400);}},4000);</script>
{% endif %}
{% endwith %}

{% if session.user_id %}
<div class="sidebar-overlay" id="sidebarOverlay" onclick="closeSidebar()"></div>

<div class="sidebar" id="sidebar">
  <div class="sidebar-brand">
    <a href="/dashboard" class="logo">
      <div class="icon-wrap"><i class="bi bi-qr-code-scan"></i></div>
      <div><span>SmartScan</span><small>Pote Patil College • Amravati</small></div>
    </a>
  </div>
  <div class="sidebar-nav">
    <div class="nav-section-label">Navigation</div>
    <a href="/dashboard" class="nav-link {{'active' if title=='Dashboard'}}"><i class="bi bi-grid-1x2-fill"></i> Dashboard</a>
    <a href="/live_scanner" class="nav-link {{'active' if title=='Scanner'}}"><i class="bi bi-camera-video-fill"></i> Live Scanner</a>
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
    <a href="/retrain" class="nav-link {{'active' if title=='Retrain Model'}}"><i class="bi bi-cpu-fill"></i> Retrain Model</a>
    <a href="/send_daily_summary_now" class="nav-link"
       onclick="return confirm('Send daily summary email to ALL students now?')">
      <i class="bi bi-envelope-paper-fill"></i> Send Daily Summary
    </a>
    {% endif %}
  </div>
  <div class="sidebar-user">
    <div class="user-avatar">{{ session.username[0].upper() }}</div>
    <div class="user-info">
      <div class="name">{{ session.full_name or session.username }}</div>
      <div class="role-lbl">{{ session.role | capitalize }}</div>
    </div>
    <a href="/profile" class="sidebar-action-btn me-1" title="Profile"><i class="bi bi-person"></i></a>
    <a href="/logout" class="sidebar-action-btn" title="Logout"><i class="bi bi-box-arrow-right"></i></a>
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
          <div id="notifList"><div class="notif-empty"><i class="bi bi-hourglass-split d-block mb-2 fs-5"></i>Loading...</div></div>
        </div>
      </div>
      <button class="theme-toggle" onclick="toggleTheme()" id="themeBtn">
        <i class="bi bi-moon-fill"></i>
      </button>
      <span class="badge-role d-none d-md-inline"><i class="bi bi-person-fill me-1"></i>{{ session.role | capitalize }}</span>
    </div>
  </div>
  <div class="page-body fade-in">{{ content | safe }}</div>
  <div class="footer no-print">
    <span><i class="bi bi-buildings me-1"></i>Pote Patil College of Engineering, Amravati — 2026</span>
    <span>SmartScan v2.0 &nbsp;|&nbsp; Face Recognition Attendance System</span>
  </div>
</div>

{% else %}
{{ content | safe }}
{% endif %}

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.2/dist/chart.umd.min.js"></script>
<script>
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
  if(!btn) return;
  const dark=document.documentElement.getAttribute('data-theme')==='dark';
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
    s.classList.toggle('mobile-open');
    o.classList.toggle('show');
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
}
let notifOpen=false;
function toggleNotif(){
  const dd=document.getElementById('notifDropdown');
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
    if(!data.length){
      list.innerHTML='<div class="notif-empty"><i class="bi bi-inbox d-block mb-2 fs-4"></i>No recent activity</div>';
      if(badge) badge.style.display='none';
      return;
    }
    if(badge) badge.style.display='block';
    list.innerHTML=data.map(n=>`
      <div class="notif-item">
        <div class="notif-icon">${n.entry_type==='manual'?'✏️':'📸'}</div>
        <div class="notif-text">
          <strong>${n.student_name}</strong>
          <span>${n.time} &bull; ${n.date} &bull; ${n.entry_type==='manual'?'Manual':'Auto-scan'}</span>
        </div>
      </div>`).join('');
  }).catch(()=>{
    const list=document.getElementById('notifList');
    if(list) list.innerHTML='<div class="notif-empty">Unable to load</div>';
  });
}
fetch('/api/notifications').then(r=>r.json()).then(data=>{
  if(data.length){const b=document.getElementById('notifBadge');if(b)b.style.display='block';}
}).catch(()=>{});
setInterval(()=>{if(notifOpen)loadNotifications();},20000);
document.querySelectorAll('[data-count]').forEach(el=>{
  const target=parseInt(el.dataset.count)||0;
  if(target===0) return;
  const obs=new IntersectionObserver((entries)=>{
    if(entries[0].isIntersecting){
      let start=0;
      const step=Math.max(1,Math.ceil(target/60));
      const timer=setInterval(()=>{
        start+=step;
        if(start>=target){el.textContent=target;clearInterval(timer);}
        else el.textContent=start;
      },16);
      obs.disconnect();
    }
  });
  obs.observe(el);
});
function togglePw(id){
  const inp=document.getElementById(id);
  const btn=document.querySelector(`[onclick="togglePw('${id}')"]`);
  if(!inp) return;
  if(inp.type==='password'){inp.type='text';if(btn)btn.innerHTML='<i class="bi bi-eye-slash"></i>';}
  else{inp.type='password';if(btn)btn.innerHTML='<i class="bi bi-eye"></i>';}
}
</script>
{{ scripts | safe }}
</body>
</html>"""

def render(title, content, scripts=""):
    db = get_db()
    pending_count = db.execute("SELECT COUNT(*) FROM users WHERE status='Pending' AND role='student'").fetchone()[0]
    db.close()
    now = datetime.now()
    return render_template_string(BASE, title=title, content=content,
                                  scripts=scripts, pending_count=pending_count, now=now)

# ======================= API =======================
@app.route("/api/notifications")
def api_notifications():
    if 'user_id' not in session: return jsonify([])
    db = get_db()
    logs = db.execute("SELECT student_name, date, time, entry_type FROM attendance ORDER BY id DESC LIMIT 8").fetchall()
    db.close()
    return jsonify([dict(l) for l in logs])

@app.route("/api/attendance_event")
def api_attendance_event():
    new_events = []
    for uid, ev in list(attendance_events.items()):
        if ev.get('new'):
            new_events.append(ev)
            attendance_events[uid]['new'] = False
    return jsonify(new_events)

# ======================= AUTH =======================
@app.route("/")
@app.route("/login")
def login():
    content = """
    <div class="login-page">
      <div class="login-bg-shape" style="width:300px;height:300px;left:10%;animation-duration:18s;animation-delay:0s;"></div>
      <div class="login-bg-shape" style="width:200px;height:200px;left:60%;animation-duration:22s;animation-delay:5s;"></div>
      <div class="login-bg-shape" style="width:150px;height:150px;left:85%;animation-duration:15s;animation-delay:2s;"></div>
      <div class="login-card">
        <div class="login-logo"><i class="bi bi-qr-code-scan"></i></div>
        <h4 class="text-center mb-1" style="font-weight:800;color:#0f172a">Welcome Back</h4>
        <p class="text-center mb-4" style="font-size:13px;color:#94a3b8">Sign in to SmartScan Attendance</p>
        <form action="/do_login" method="POST">
          <div class="mb-3">
            <label class="form-label">Username / Roll No</label>
            <div class="input-group">
              <span class="input-group-text" style="border-radius:10px 0 0 10px;border-right:0"><i class="bi bi-person" style="color:#94a3b8"></i></span>
              <input type="text" name="un" class="form-control" placeholder="Enter username" style="border-left:0;border-radius:0 10px 10px 0" required autofocus>
            </div>
          </div>
          <div class="mb-4">
            <label class="form-label">Password</label>
            <div class="input-group pw-wrap">
              <span class="input-group-text" style="border-radius:10px 0 0 10px;border-right:0"><i class="bi bi-lock" style="color:#94a3b8"></i></span>
              <input type="password" name="pw" id="loginPw" class="form-control" placeholder="Enter password" style="border-left:0;border-radius:0 10px 10px 0;padding-right:40px" required>
              <button type="button" class="pw-toggle" style="right:14px" onclick="togglePw('loginPw')"><i class="bi bi-eye"></i></button>
            </div>
          </div>
          <button class="btn btn-primary w-100 py-2" style="font-size:14px;font-weight:700">Sign In &nbsp;<i class="bi bi-arrow-right"></i></button>
        </form>
        <div class="mt-4 text-center" style="font-size:12.5px;color:#94a3b8">
          New student? <a href="/student_register" style="color:#6366f1;font-weight:600">Register here →</a>
        </div>
        <div class="mt-4 p-3 rounded-3" style="background:#f8fafc;font-size:11.5px;color:#94a3b8;text-align:center;border:1px solid #e2e8f0">
          <i class="bi bi-info-circle me-1"></i>Default admin: <strong style="color:#6366f1">admin</strong> / <strong style="color:#6366f1">admin123</strong>
        </div>
      </div>
    </div>"""
    return render_template_string(BASE, title="Login", content=content, scripts="", pending_count=0, now=datetime.now())

@app.route("/do_login", methods=["POST"])
def do_login():
    un, pw = request.form.get('un'), request.form.get('pw')
    hpw = hashlib.sha256(pw.encode()).hexdigest()
    db = get_db()
    user = db.execute("SELECT * FROM users WHERE username=? AND password=?", (un, hpw)).fetchone()
    db.close()
    if user:
        if user['status'] == 'Pending':
            flash("Your account is awaiting admin approval.", "warning")
            return redirect(url_for('login'))
        if user['status'] == 'Rejected':
            flash("Your registration was rejected. Contact the administrator.", "danger")
            return redirect(url_for('login'))
        session.update({'user_id': user['id'], 'username': user['username'],
                        'role': user['role'], 'full_name': user['full_name']})
        flash(f"Welcome back, {user['full_name'].split()[0]}!", "success")
        return redirect(url_for('dashboard'))
    flash("Invalid username or password.", "danger")
    return redirect(url_for('login'))

@app.route("/student_register")
def student_register():
    content = """
    <div class="login-page">
      <div class="login-bg-shape" style="width:280px;height:280px;left:15%;animation-duration:20s;"></div>
      <div class="login-bg-shape" style="width:180px;height:180px;left:70%;animation-duration:16s;animation-delay:3s;"></div>
      <div class="login-card" style="width:480px">
        <div class="login-logo" style="background:linear-gradient(135deg,#22c55e,#16a34a)"><i class="bi bi-person-plus-fill"></i></div>
        <h4 class="text-center mb-1" style="font-weight:800;color:#0f172a">Student Registration</h4>
        <p class="text-center mb-4" style="font-size:12.5px;color:#94a3b8">Webcam will capture 30 face samples after submission</p>
        <form action="/do_register" method="POST">
          <div class="row g-3">
            <div class="col-12">
              <label class="form-label">Full Name</label>
              <input type="text" name="fname" class="form-control" placeholder="e.g. Rahul Sharma" required>
            </div>
            <div class="col-md-6">
              <label class="form-label">Roll No / Username</label>
              <input type="text" name="un" class="form-control" placeholder="e.g. CS2024001" required>
            </div>
            <div class="col-md-6">
              <label class="form-label">Department</label>
              <select name="dept" class="form-select">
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
              <select name="year" class="form-select">
                <option value="">Select Year</option>
                <option>1st Year</option>
                <option>2nd Year</option>
                <option>3rd Year</option>
                <option>4th Year</option>
              </select>
            </div>
            <div class="col-md-6">
              <label class="form-label">Phone <span style="color:#94a3b8;font-weight:400">(optional)</span></label>
              <input type="tel" name="phone" class="form-control" placeholder="9XXXXXXXXX">
            </div>
            <div class="col-12">
              <label class="form-label">Email <span style="color:#94a3b8;font-weight:400">(optional)</span></label>
              <input type="email" name="email" class="form-control" placeholder="student@example.com">
            </div>
            <div class="col-12">
              <label class="form-label">Password</label>
              <div class="pw-wrap">
                <input type="password" name="pw" id="regPw" class="form-control" placeholder="Create a password" style="padding-right:40px" required>
                <button type="button" class="pw-toggle" onclick="togglePw('regPw')"><i class="bi bi-eye"></i></button>
              </div>
            </div>
          </div>
          <div class="alert alert-info d-flex align-items-center gap-2 mt-3 mb-0" style="border-radius:10px;font-size:12.5px;padding:10px 14px">
            <i class="bi bi-camera-fill fs-5"></i>
            <span>Your webcam will open and capture 30 face samples automatically.</span>
          </div>
          <button class="btn btn-success w-100 py-2 mt-3" style="font-size:14px;font-weight:700"><i class="bi bi-camera me-2"></i>Capture Face & Register</button>
        </form>
        <div class="mt-3 text-center" style="font-size:12.5px;color:#94a3b8">
          Already registered? <a href="/login" style="color:#6366f1;font-weight:600">Sign in</a>
        </div>
      </div>
    </div>"""
    return render_template_string(BASE, title="Register", content=content, scripts="", pending_count=0, now=datetime.now())

@app.route("/do_register", methods=["POST"])
def do_register():
    fn    = request.form.get('fname')
    un    = request.form.get('un')
    pw    = request.form.get('pw')
    email = request.form.get('email', '').strip()
    dept  = request.form.get('dept', '')
    year  = request.form.get('year', '')
    phone = request.form.get('phone', '')
    hpw   = hashlib.sha256(pw.encode()).hexdigest()
    db    = get_db()
    try:
        cur = db.cursor()
        cur.execute("INSERT INTO users (username,password,full_name,email,department,year,phone) VALUES (?,?,?,?,?,?,?)",
                    (un, hpw, fn, email, dept, year, phone))
        new_id = cur.lastrowid; db.commit(); db.close()
        cap = cv2.VideoCapture(0)
        count = 0
        while count < 30:
            ret, frame = cap.read()
            if not ret: break
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                count += 1
                safe_name = fn.strip().replace(" ", "_")
                cv2.imwrite(f"dataset/{safe_name}_id{new_id}_{count}.jpg", gray[y:y+h, x:x+w])
            if count >= 30: break
        cap.release()
        train_model()
        flash(f"Registration successful! {count} face samples captured. Await admin approval.", "success")
        return redirect(url_for('login'))
    except Exception as e:
        flash(f"Registration failed: {str(e)}", "danger")
        return redirect(url_for('student_register'))

@app.route("/logout")
def logout():
    name = session.get('full_name', 'User')
    session.clear()
    flash(f"Goodbye, {name.split()[0]}! You've been signed out safely.", "info")
    return redirect(url_for('login'))

# ======================= PROFILE =======================
@app.route("/profile", methods=["GET", "POST"])
def profile():
    if 'user_id' not in session: return redirect(url_for('login'))
    db = get_db()
    user = db.execute("SELECT * FROM users WHERE id=?", (session['user_id'],)).fetchone()
    if request.method == "POST":
        action = request.form.get('action')
        if action == 'change_password':
            cur_pw  = request.form.get('cur_pw', '')
            new_pw  = request.form.get('new_pw', '')
            conf_pw = request.form.get('conf_pw', '')
            cur_hash = hashlib.sha256(cur_pw.encode()).hexdigest()
            if cur_hash != user['password']:
                flash("Current password is incorrect.", "danger")
            elif len(new_pw) < 6:
                flash("New password must be at least 6 characters.", "warning")
            elif new_pw != conf_pw:
                flash("Passwords do not match.", "danger")
            else:
                new_hash = hashlib.sha256(new_pw.encode()).hexdigest()
                db.execute("UPDATE users SET password=? WHERE id=?", (new_hash, session['user_id']))
                db.commit()
                flash("Password changed successfully! ✓", "success")
        db.close()
        return redirect(url_for('profile'))
    total_att = db.execute("SELECT COUNT(*) FROM attendance WHERE student_name=?", (user['full_name'],)).fetchone()[0]
    db.close()
    dept = user['department'] or '—'
    yr   = user['year'] or '—'
    ph   = user['phone'] or '—'
    em   = user['email'] or '—'
    content = f"""
    <div class="row g-4">
      <div class="col-md-4">
        <div class="card p-4 text-center">
          <div style="width:80px;height:80px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:32px;color:#fff;font-weight:800;margin:0 auto 16px;box-shadow:0 8px 20px rgba(99,102,241,.3)">{user['full_name'][0].upper()}</div>
          <h5 style="font-weight:800;color:var(--text-primary);margin-bottom:4px">{user['full_name']}</h5>
          <p style="font-size:12.5px;color:var(--text-muted);margin-bottom:16px">{dept} &bull; {yr}</p>
          <span class="status-badge status-{'approved' if user['status']=='Approved' else 'pending'} mx-auto">{user['status']}</span>
          <hr style="border-color:var(--border-color);margin:20px 0">
          <div class="row g-3 text-start">
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Roll No</span><div style="font-size:13.5px;font-weight:600;color:var(--text-primary);margin-top:2px"><code>{user['username']}</code></div></div>
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Email</span><div style="font-size:13px;color:var(--text-secondary);margin-top:2px">{em}</div></div>
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Phone</span><div style="font-size:13px;color:var(--text-secondary);margin-top:2px">{ph}</div></div>
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Member Since</span><div style="font-size:13px;color:var(--text-secondary);margin-top:2px">{user['created_at'][:10]}</div></div>
            <div class="col-12"><span style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Total Attendance Logs</span><div style="font-size:22px;font-weight:800;color:var(--accent);margin-top:2px">{total_att}</div></div>
          </div>
        </div>
      </div>
      <div class="col-md-8">
        <div class="card p-4">
          <h6 style="font-weight:700;color:var(--text-primary);margin-bottom:20px"><i class="bi bi-lock-fill me-2 text-primary"></i>Change Password</h6>
          <form action="/profile" method="POST">
            <input type="hidden" name="action" value="change_password">
            <div class="mb-3"><label class="form-label">Current Password</label><div class="pw-wrap"><input type="password" name="cur_pw" id="curPw" class="form-control" placeholder="Enter current password" style="padding-right:40px" required><button type="button" class="pw-toggle" onclick="togglePw('curPw')"><i class="bi bi-eye"></i></button></div></div>
            <div class="mb-3"><label class="form-label">New Password</label><div class="pw-wrap"><input type="password" name="new_pw" id="newPw" class="form-control" placeholder="Min 6 characters" style="padding-right:40px" required><button type="button" class="pw-toggle" onclick="togglePw('newPw')"><i class="bi bi-eye"></i></button></div></div>
            <div class="mb-4"><label class="form-label">Confirm New Password</label><div class="pw-wrap"><input type="password" name="conf_pw" id="confPw" class="form-control" placeholder="Repeat new password" style="padding-right:40px" required><button type="button" class="pw-toggle" onclick="togglePw('confPw')"><i class="bi bi-eye"></i></button></div></div>
            <button class="btn btn-primary px-4"><i class="bi bi-shield-lock me-2"></i>Update Password</button>
          </form>
        </div>
        <div class="card p-4 mt-4">
          <h6 style="font-weight:700;color:var(--text-primary);margin-bottom:12px"><i class="bi bi-info-circle me-2 text-primary"></i>Account Information</h6>
          <div class="row g-3">
            <div class="col-md-6"><div class="p-3 rounded-3" style="background:var(--th-bg);border:1px solid var(--border-color)"><div style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Department</div><div style="font-size:14px;font-weight:600;color:var(--text-primary);margin-top:4px">{dept}</div></div></div>
            <div class="col-md-6"><div class="p-3 rounded-3" style="background:var(--th-bg);border:1px solid var(--border-color)"><div style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Year</div><div style="font-size:14px;font-weight:600;color:var(--text-primary);margin-top:4px">{yr}</div></div></div>
            <div class="col-md-6"><div class="p-3 rounded-3" style="background:var(--th-bg);border:1px solid var(--border-color)"><div style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Role</div><div style="font-size:14px;font-weight:600;color:var(--text-primary);margin-top:4px">{user['role'].capitalize()}</div></div></div>
            <div class="col-md-6"><div class="p-3 rounded-3" style="background:var(--th-bg);border:1px solid var(--border-color)"><div style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase">Status</div><div style="font-size:14px;font-weight:600;margin-top:4px"><span class="status-badge status-{'approved' if user['status']=='Approved' else 'pending'}">{user['status']}</span></div></div></div>
          </div>
        </div>
      </div>
    </div>"""
    return render("Profile", content)

# ======================= DASHBOARD =======================
@app.route("/dashboard")
def dashboard():
    if 'user_id' not in session: return redirect(url_for('login'))
    db = get_db()
    if session.get('role') == 'student':
        full_name = session['full_name']
        today_str = date.today().strftime("%Y-%m-%d")
        month_str = date.today().strftime("%Y-%m")
        total_att   = db.execute("SELECT COUNT(*) FROM attendance WHERE student_name=?", (full_name,)).fetchone()[0]
        today_att   = db.execute("SELECT COUNT(*) FROM attendance WHERE student_name=? AND date=?", (full_name, today_str)).fetchone()[0]
        from calendar import monthrange
        y, m = date.today().year, date.today().month
        _, num_days = monthrange(y, m)
        total_working = sum(1 for d in range(1, num_days+1) if f"{y}-{m:02d}-{d:02d}" <= today_str)
        month_present = db.execute("SELECT COUNT(*) FROM attendance WHERE student_name=? AND strftime('%Y-%m', date)=?", (full_name, month_str)).fetchone()[0]
        month_absent  = max(0, total_working - month_present)
        pct = round(month_present / total_working * 100) if total_working else 0
        recent_logs = db.execute("SELECT * FROM attendance WHERE student_name=? ORDER BY id DESC LIMIT 8", (full_name,)).fetchall()
        db.close()
        pct_color = '#22c55e' if pct >= 75 else '#ef4444'
        status_card = 'green' if pct >= 75 else 'orange'
        warn_html = f'<div class="alert alert-warning mt-3 mb-0 p-2" style="font-size:12px;border-radius:8px"><i class="bi bi-exclamation-triangle me-1"></i>Your attendance is below 75%! Please attend classes regularly.</div>' if pct < 75 and total_working > 0 else ''
        today_badge = f'<span class="status-badge status-approved">✓ Present Today</span>' if today_att else '<span class="status-badge status-rejected">✗ Absent Today</span>'
        rows = "".join([f"""<tr><td style="font-size:11.5px;color:var(--text-muted)">#A{l['id']:04d}</td><td>{l['date']}</td><td>{l['time']}</td><td><span class="status-badge status-approved">✓ Present</span></td></tr>""" for l in recent_logs])
        content = f"""
        <div class="row g-4 mb-4">
          <div class="col-6 col-md-3"><div class="stat-card purple"><div class="bg-icon"><i class="bi bi-calendar-check"></i></div><div class="icon"><i class="bi bi-calendar2-check-fill" style="color:#fff"></i></div><div class="value" data-count="{month_present}">{month_present}</div><div class="label">Present This Month</div></div></div>
          <div class="col-6 col-md-3"><div class="stat-card rose"><div class="bg-icon"><i class="bi bi-calendar-x"></i></div><div class="icon"><i class="bi bi-calendar2-x-fill" style="color:#fff"></i></div><div class="value" data-count="{month_absent}">{month_absent}</div><div class="label">Absent This Month</div></div></div>
          <div class="col-6 col-md-3"><div class="stat-card {status_card}"><div class="bg-icon"><i class="bi bi-percent"></i></div><div class="icon"><i class="bi bi-percent" style="color:#fff"></i></div><div class="value">{pct}%</div><div class="label">Attendance Rate</div></div></div>
          <div class="col-6 col-md-3"><div class="stat-card blue"><div class="bg-icon"><i class="bi bi-journal"></i></div><div class="icon"><i class="bi bi-journal-check" style="color:#fff"></i></div><div class="value" data-count="{total_att}">{total_att}</div><div class="label">Total Logs (All Time)</div></div></div>
        </div>
        <div class="row g-4">
          <div class="col-md-4">
            <div class="card p-4 h-100">
              <h6 class="mb-3" style="font-weight:700;color:var(--text-primary)">My Status</h6>
              <div class="text-center mb-3">
                <div style="width:70px;height:70px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:28px;color:#fff;font-weight:800;margin:0 auto 10px">{full_name[0].upper()}</div>
                <div style="font-weight:700;font-size:15px;color:var(--text-primary)">{full_name}</div>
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
              <div class="d-flex align-items-center gap-3">
                <div style="position:relative;width:140px;height:140px;flex-shrink:0">
                  <canvas id="myDonut"></canvas>
                  <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;pointer-events:none">
                    <div style="font-size:20px;font-weight:800;color:var(--text-primary)">{pct}%</div>
                    <div style="font-size:10px;color:var(--text-muted)">Rate</div>
                  </div>
                </div>
                <div class="flex-fill">
                  <h6 style="font-weight:700;color:var(--text-primary)">{date.today().strftime('%B %Y')} Summary</h6>
                  <div class="row g-2 mt-1">
                    <div class="col-6"><div class="p-3 rounded-3 text-center" style="background:#dcfce7;border:1px solid #bbf7d0"><div style="font-size:22px;font-weight:800;color:#15803d">{month_present}</div><div style="font-size:10.5px;color:#16a34a;font-weight:600">Present</div></div></div>
                    <div class="col-6"><div class="p-3 rounded-3 text-center" style="background:#fee2e2;border:1px solid #fca5a5"><div style="font-size:22px;font-weight:800;color:#dc2626">{month_absent}</div><div style="font-size:10.5px;color:#ef4444;font-weight:600">Absent</div></div></div>
                    <div class="col-12"><div class="p-2 rounded-3 text-center" style="background:var(--th-bg);border:1px solid var(--border-color)"><span style="font-size:12px;color:var(--text-secondary)">Working Days This Month: <strong style="color:var(--text-primary)">{total_working}</strong></span></div></div>
                  </div>
                </div>
              </div>
            </div>
            <div class="card table-card">
              <div class="d-flex align-items-center justify-content-between p-4 pb-0">
                <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Recent Attendance</h6>
                <a href="/my_attendance" class="btn btn-sm btn-outline-primary">View All</a>
              </div>
              <div class="p-4">
                <table class="table mb-0">
                  <thead><tr><th>#</th><th>Date</th><th>Time</th><th>Status</th></tr></thead>
                  <tbody>{rows or '<tr><td colspan=4 class="text-center py-4" style="color:var(--text-muted)"><i class="bi bi-inbox fs-3 d-block mb-2"></i>No attendance records yet</td></tr>'}</tbody>
                </table>
              </div>
            </div>
          </div>
        </div>"""
        scripts = f"""<script>
        new Chart(document.getElementById('myDonut').getContext('2d'), {{
          type:'doughnut',
          data:{{labels:['Present','Absent'],datasets:[{{data:[{month_present},{month_absent}],backgroundColor:['{pct_color}','rgba(239,68,68,.15)'],borderColor:['{pct_color}','#ef4444'],borderWidth:2,hoverOffset:6}}]}},
          options:{{responsive:true,maintainAspectRatio:false,cutout:'70%',plugins:{{legend:{{display:false}}}}}}
        }});
        </script>"""
        return render("Dashboard", content, scripts)

    total_students = db.execute("SELECT COUNT(*) FROM users WHERE role='student' AND status='Approved'").fetchone()[0]
    pending        = db.execute("SELECT COUNT(*) FROM users WHERE status='Pending'").fetchone()[0]
    today_str      = date.today().strftime("%Y-%m-%d")
    today_present  = db.execute("SELECT COUNT(DISTINCT student_name) FROM attendance WHERE date=?", (today_str,)).fetchone()[0]
    today_absent   = max(0, total_students - today_present)
    total_logs     = db.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
    recent         = db.execute("SELECT * FROM attendance ORDER BY id DESC LIMIT 10").fetchall()
    bar_labels, bar_counts = [], []
    for i in range(6, -1, -1):
        d   = (date.today() - timedelta(days=i)).strftime("%Y-%m-%d")
        cnt = db.execute("SELECT COUNT(DISTINCT student_name) FROM attendance WHERE date=?", (d,)).fetchone()[0]
        bar_labels.append((date.today() - timedelta(days=i)).strftime("%d %b"))
        bar_counts.append(cnt)
    db.close()
    att_pct = round((today_present / total_students * 100) if total_students else 0)
    rows = "".join([f"""
      <tr>
        <td><div class="d-flex align-items-center gap-2">
          <div style="width:30px;height:30px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:11px;color:#fff;font-weight:700">{l['student_name'][0].upper()}</div>
          <span style="font-weight:500">{l['student_name']}</span>
        </div></td>
        <td style="color:var(--text-secondary)">{l['date']}</td>
        <td style="color:var(--text-secondary)">{l['time']}</td>
        <td><span class="status-badge {'status-manual' if l['entry_type']=='manual' else 'status-approved'}">{'✏️ Manual' if l['entry_type']=='manual' else '✓ Auto'}</span></td>
      </tr>""" for l in recent])
    content = f"""
    <div class="row g-4 mb-4">
      <div class="col-6 col-md-3"><div class="stat-card purple"><div class="bg-icon"><i class="bi bi-people"></i></div><div class="icon"><i class="bi bi-people-fill" style="color:#fff"></i></div><div class="value" data-count="{total_students}">{total_students}</div><div class="label">Approved Students</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card blue"><div class="bg-icon"><i class="bi bi-person-check"></i></div><div class="icon"><i class="bi bi-person-check-fill" style="color:#fff"></i></div><div class="value" data-count="{today_present}">{today_present}</div><div class="label">Present Today</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card orange"><div class="bg-icon"><i class="bi bi-hourglass"></i></div><div class="icon"><i class="bi bi-hourglass-split" style="color:#fff"></i></div><div class="value" data-count="{pending}">{pending}</div><div class="label">Pending Approvals</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card green"><div class="bg-icon"><i class="bi bi-journal"></i></div><div class="icon"><i class="bi bi-journal-check" style="color:#fff"></i></div><div class="value" data-count="{total_logs}">{total_logs}</div><div class="label">Total Logs</div></div></div>
    </div>
    <div class="row g-4 mb-4">
      <div class="col-md-7">
        <div class="card p-4 h-100">
          <div class="d-flex align-items-center justify-content-between mb-3">
            <div><h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">7-Day Attendance Trend</h6><small style="color:var(--text-muted)">Unique students present per day</small></div>
            <a href="/analytics" class="btn btn-sm btn-outline-primary no-print">View Analytics</a>
          </div>
          <canvas id="barChart" height="165"></canvas>
        </div>
      </div>
      <div class="col-md-5">
        <div class="card p-4 h-100">
          <div class="mb-3"><h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Today's Presence Ratio</h6><small style="color:var(--text-muted)">{today_str}</small></div>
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
          <div class="mt-4 p-3 rounded-3" style="background:var(--th-bg);border:1px solid var(--border-color)">
            <div class="d-flex justify-content-between mb-2"><span style="font-size:12px;font-weight:600;color:var(--text-secondary)">Today's Rate</span><span style="font-size:12px;font-weight:700;color:var(--accent)">{att_pct}%</span></div>
            <div class="progress"><div class="progress-bar" style="width:{att_pct}%;background:linear-gradient(90deg,#6366f1,#22c55e)"></div></div>
            <div style="font-size:11px;color:var(--text-muted);margin-top:5px">{today_present} of {total_students} students present</div>
          </div>
        </div>
      </div>
      <div class="col-md-8">
        <div class="card table-card">
          <div class="d-flex align-items-center justify-content-between p-4 pb-0">
            <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Recent Attendance Logs</h6>
            <div class="d-flex gap-2">
              <button onclick="window.print()" class="btn btn-sm btn-outline-secondary no-print"><i class="bi bi-printer me-1"></i>Print</button>
              <a href="/records" class="btn btn-sm btn-outline-primary">View All</a>
            </div>
          </div>
          <div class="p-4">
            <table class="table mb-0">
              <thead><tr><th>Student</th><th>Date</th><th>Time</th><th>Type</th></tr></thead>
              <tbody>{rows or '<tr><td colspan=4 class="text-center py-4" style="color:var(--text-muted)"><i class="bi bi-inbox fs-3 d-block mb-2"></i>No logs yet</td></tr>'}</tbody>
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
      data:{{labels:{bar_labels},datasets:[{{label:'Present',data:{bar_counts},backgroundColor:grad,borderColor:'#6366f1',borderWidth:2,borderRadius:8,borderSkipped:false}}]}},
      options:{{responsive:true,plugins:{{legend:{{display:false}}}},scales:{{y:{{beginAtZero:true,grid:{{color:'rgba(148,163,184,.12)'}},ticks:{{stepSize:1,color:'#94a3b8'}}}},x:{{grid:{{display:false}},ticks:{{color:'#94a3b8'}}}}}}}}
    }});
    new Chart(document.getElementById('donutChart').getContext('2d'), {{
      type:'doughnut',
      data:{{labels:['Present','Absent'],datasets:[{{data:[{today_present},{today_absent}],backgroundColor:['#22c55e','rgba(239,68,68,.15)'],borderColor:['#16a34a','#ef4444'],borderWidth:2,hoverOffset:8}}]}},
      options:{{responsive:true,maintainAspectRatio:false,cutout:'74%',plugins:{{legend:{{display:false}}}}}}
    }});
    </script>"""
    return render("Dashboard", content, scripts)

# ======================= MY ATTENDANCE =======================
@app.route("/my_attendance")
def my_attendance():
    if 'user_id' not in session: return redirect(url_for('login'))
    if session.get('role') == 'admin': return redirect(url_for('dashboard'))
    db        = get_db()
    full_name = session['full_name']
    month_str = request.args.get('month', date.today().strftime("%Y-%m"))
    try:
        month_dt = datetime.strptime(month_str, "%Y-%m")
    except:
        month_dt = datetime.today().replace(day=1)
    month_start = month_dt.strftime("%Y-%m-01")
    if month_dt.month < 12:
        month_end = month_dt.replace(month=month_dt.month + 1, day=1) - timedelta(days=1)
    else:
        month_end = month_dt.replace(month=12, day=31)
    month_end = month_end.strftime("%Y-%m-%d")
    logs = db.execute("SELECT * FROM attendance WHERE student_name=? AND date BETWEEN ? AND ? ORDER BY date DESC",
        (full_name, month_start, month_end)).fetchall()
    present_dates = {l['date'] for l in logs}
    db.close()
    from calendar import monthrange
    first_weekday, num_days = monthrange(month_dt.year, month_dt.month)
    today_str = date.today().strftime("%Y-%m-%d")
    day_headers = "".join([f'<th style="font-size:10.5px;color:var(--text-muted);font-weight:600;text-align:center;padding:5px">{d}</th>' for d in ['Mo','Tu','We','Th','Fr','Sa','Su']])
    cal_cells = '<td></td>' * first_weekday
    for d in range(1, num_days + 1):
        ds = f"{month_dt.year}-{month_dt.month:02d}-{d:02d}"
        if ds > today_str:
            cls, lbl = 'att-future', str(d)
        elif ds in present_dates:
            cls, lbl = 'att-present', '✓'
        else:
            cls, lbl = 'att-absent', '✗'
        cal_cells += f'<td style="text-align:center;padding:2px"><div class="att-day {cls}" title="{ds}">{lbl}</div></td>'
        if (first_weekday + d) % 7 == 0 and d < num_days:
            cal_cells += '</tr><tr>'
    total_working = sum(1 for d in range(1, num_days + 1) if f"{month_dt.year}-{month_dt.month:02d}-{d:02d}" <= today_str)
    pct = round(len(present_dates) / total_working * 100) if total_working else 0
    prev_m = f"{month_dt.year-1}-12" if month_dt.month == 1 else f"{month_dt.year}-{(month_dt.month-1):02d}"
    next_m = f"{month_dt.year+1}-01" if month_dt.month == 12 else f"{month_dt.year}-{(month_dt.month+1):02d}"
    log_rows = "".join([f"""<tr><td style="font-size:11.5px;color:var(--text-muted)">#A{l['id']:04d}</td><td>{l['date']}</td><td>{l['time']}</td><td><span class="status-badge status-approved">✓ Present</span></td></tr>""" for l in logs])
    pct_color = '#22c55e' if pct >= 75 else '#ef4444'
    absent_count = total_working - len(present_dates)
    warn_html = f'<div class="alert alert-warning p-2 mt-3 mb-0" style="font-size:12px;border-radius:8px"><i class="bi bi-exclamation-triangle me-1"></i>Attendance below 75% — attend classes regularly!</div>' if pct < 75 and total_working > 0 else ''
    content = f"""
    <div class="row g-4 mb-4">
      <div class="col-md-4"><div class="stat-card purple"><div class="bg-icon"><i class="bi bi-calendar-check"></i></div><div class="icon"><i class="bi bi-calendar2-check-fill" style="color:#fff"></i></div><div class="value" data-count="{len(present_dates)}">{len(present_dates)}</div><div class="label">Days Present this Month</div></div></div>
      <div class="col-md-4"><div class="stat-card rose"><div class="bg-icon"><i class="bi bi-calendar-x"></i></div><div class="icon"><i class="bi bi-calendar2-x-fill" style="color:#fff"></i></div><div class="value" data-count="{absent_count}">{absent_count}</div><div class="label">Days Absent this Month</div></div></div>
      <div class="col-md-4"><div class="stat-card {'green' if pct >= 75 else 'orange'}"><div class="bg-icon"><i class="bi bi-percent"></i></div><div class="icon"><i class="bi bi-percent" style="color:#fff"></i></div><div class="value">{pct}%</div><div class="label">Attendance Rate {'✓ Good' if pct >= 75 else '⚠ Low'}</div></div></div>
    </div>
    <div class="row g-4">
      <div class="col-md-5">
        <div class="card p-4">
          <div class="d-flex align-items-center justify-content-between mb-3">
            <a href="/my_attendance?month={prev_m}" class="btn btn-sm btn-outline-secondary"><i class="bi bi-chevron-left"></i></a>
            <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">{month_dt.strftime('%B %Y')}</h6>
            <a href="/my_attendance?month={next_m}" class="btn btn-sm btn-outline-secondary"><i class="bi bi-chevron-right"></i></a>
          </div>
          <table class="w-100"><thead><tr>{day_headers}</tr></thead><tbody><tr>{cal_cells}</tr></tbody></table>
          <div class="d-flex gap-3 mt-3 justify-content-center flex-wrap">
            <span class="d-flex align-items-center gap-1" style="font-size:11.5px;color:var(--text-secondary)"><span class="att-day att-present" style="width:20px;height:20px;font-size:9px">✓</span>Present</span>
            <span class="d-flex align-items-center gap-1" style="font-size:11.5px;color:var(--text-secondary)"><span class="att-day att-absent" style="width:20px;height:20px;font-size:9px">✗</span>Absent</span>
            <span class="d-flex align-items-center gap-1" style="font-size:11.5px;color:var(--text-secondary)"><span class="att-day att-future" style="width:20px;height:20px;font-size:9px"></span>Future</span>
          </div>
        </div>
      </div>
      <div class="col-md-7">
        <div class="card p-4 mb-4">
          <div class="row align-items-center">
            <div class="col-5" style="position:relative">
              <canvas id="myDonut" height="160"></canvas>
              <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;pointer-events:none">
                <div style="font-size:22px;font-weight:800;color:var(--text-primary)">{pct}%</div>
                <div style="font-size:10px;color:var(--text-muted)">Rate</div>
              </div>
            </div>
            <div class="col-7">
              <h6 style="font-weight:700;color:var(--text-primary)">{month_dt.strftime('%B %Y')} Summary</h6>
              <div class="mb-3">
                <div class="d-flex justify-content-between mb-1"><span style="font-size:12px;color:var(--text-secondary)">Attendance Rate</span><span style="font-size:12px;font-weight:700;color:{pct_color}">{pct}%</span></div>
                <div class="progress"><div class="progress-bar" style="width:{pct}%;background:{pct_color}"></div></div>
              </div>
              <div class="d-flex gap-2">
                <div class="p-3 rounded-3 text-center flex-fill" style="background:#dcfce7;border:1px solid #bbf7d0"><div style="font-size:22px;font-weight:800;color:#15803d">{len(present_dates)}</div><div style="font-size:10.5px;color:#16a34a;font-weight:600">Present</div></div>
                <div class="p-3 rounded-3 text-center flex-fill" style="background:#fee2e2;border:1px solid #fca5a5"><div style="font-size:22px;font-weight:800;color:#dc2626">{absent_count}</div><div style="font-size:10.5px;color:#ef4444;font-weight:600">Absent</div></div>
              </div>
              {warn_html}
            </div>
          </div>
        </div>
        <div class="card table-card">
          <div class="p-4 pb-0 d-flex align-items-center justify-content-between">
            <h6 style="font-weight:700;color:var(--text-primary)">Log — {month_dt.strftime('%B %Y')}</h6>
            <button onclick="window.print()" class="btn btn-sm btn-outline-secondary no-print"><i class="bi bi-printer me-1"></i>Print</button>
          </div>
          <div class="p-4">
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
      data:{{labels:['Present','Absent'],datasets:[{{data:[{len(present_dates)},{absent_count}],backgroundColor:['{pct_color}','rgba(239,68,68,.15)'],borderColor:['{pct_color}','#ef4444'],borderWidth:2,hoverOffset:6}}]}},
      options:{{responsive:true,maintainAspectRatio:false,cutout:'70%',plugins:{{legend:{{display:false}}}}}}
    }});
    </script>"""
    return render("My Attendance", content, scripts)

# ======================= ADMIN: APPROVALS =======================
@app.route("/manage_approvals")
def manage_approvals():
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db    = get_db()
    users = db.execute("SELECT * FROM users WHERE status='Pending' AND role='student' ORDER BY created_at DESC").fetchall()
    db.close()
    rows = "".join([f"""
      <tr>
        <td><div class="d-flex align-items-center gap-2">
          <div style="width:36px;height:36px;border-radius:50%;background:linear-gradient(135deg,#f59e0b,#ef4444);display:flex;align-items:center;justify-content:center;font-size:13px;color:#fff;font-weight:700;flex-shrink:0">{u['full_name'][0].upper()}</div>
          <div><div style="font-weight:600;font-size:13px;color:var(--text-primary)">{u['full_name']}</div><div style="font-size:11px;color:var(--text-muted)">{u['department'] or 'No dept'} &bull; {u['year'] or 'No year'} &bull; {u['created_at'][:16]}</div></div>
        </div></td>
        <td><code>{u['username']}</code></td>
        <td>{u['email'] or '<span style="color:var(--text-muted)">—</span>'}</td>
        <td><span class="status-badge status-pending">⏳ Pending</span></td>
        <td>
          <a href="/approve/{u['id']}" class="btn btn-sm btn-success me-1"><i class="bi bi-check-lg me-1"></i>Approve</a>
          <a href="/reject/{u['id']}"  class="btn btn-sm btn-outline-danger"><i class="bi bi-x-lg"></i></a>
        </td>
      </tr>""" for u in users])
    content = f"""
    <div class="card table-card">
      <div class="d-flex align-items-center justify-content-between p-4 pb-0">
        <div><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">Pending Approvals</h6>
          <small style="color:var(--text-muted)">{len(users)} student(s) awaiting approval &bull; Email notification sent upon approval</small></div>
        {'<a href="/manage_approvals" class="btn btn-sm btn-outline-primary">Refresh</a>' if users else ''}
      </div>
      <div class="p-4">
        <table class="table mb-0">
          <thead><tr><th>Student</th><th>Roll No</th><th>Email</th><th>Status</th><th>Action</th></tr></thead>
          <tbody>{rows or '<tr><td colspan=5 class="text-center py-5" style="color:var(--text-muted)"><i class="bi bi-check-circle-fill text-success fs-2 d-block mb-2"></i>All caught up! No pending approvals.</td></tr>'}</tbody>
        </table>
      </div>
    </div>"""
    return render("Approvals", content)

@app.route("/approve/<int:id>")
def approve(id):
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db   = get_db()
    user = db.execute("SELECT * FROM users WHERE id=?", (id,)).fetchone()
    if user:
        db.execute("UPDATE users SET status='Approved' WHERE id=?", (id,))
        db.commit()
        send_approval_email(user['email'], user['full_name'], user['username'])
        flash(f"✓ {user['full_name']} approved. Email notification sent.", "success")
    db.close()
    return redirect(url_for('manage_approvals'))

@app.route("/reject/<int:id>")
def reject(id):
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db   = get_db()
    user = db.execute("SELECT full_name FROM users WHERE id=?", (id,)).fetchone()
    db.execute("UPDATE users SET status='Rejected' WHERE id=?", (id,))
    db.commit()
    db.close()
    flash(f"Student {user['full_name']} has been rejected.", "warning")
    return redirect(url_for('manage_approvals'))

# ======================= ADMIN: STUDENTS =======================
@app.route("/students")
def students():
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db      = get_db()
    studs   = db.execute("""SELECT u.*,
        (SELECT COUNT(*) FROM attendance a WHERE a.student_name=u.full_name) as att_count
        FROM users u WHERE u.role='student' ORDER BY u.created_at DESC""").fetchall()
    db.close()
    rows = "".join([f"""
      <tr>
        <td><div class="d-flex align-items-center gap-2">
          <div style="width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:12px;color:#fff;font-weight:700;flex-shrink:0">{s['full_name'][0].upper()}</div>
          <div><div style="font-weight:600;font-size:13px;color:var(--text-primary)">{s['full_name']}</div><div style="font-size:10.5px;color:var(--text-muted)">ID #{s['id']} &bull; {s['department'] or '—'}</div></div>
        </div></td>
        <td><code>{s['username']}</code></td>
        <td style="font-size:12.5px;color:var(--text-secondary)">{s['year'] or '—'}</td>
        <td style="font-size:12.5px;color:var(--text-secondary)">{s['email'] or '<span style="color:var(--text-muted)">—</span>'}</td>
        <td><span class="status-badge {'status-approved' if s['status']=='Approved' else 'status-pending' if s['status']=='Pending' else 'status-rejected'}">{s['status']}</span></td>
        <td><span class="badge bg-light text-dark" style="font-size:11.5px">{s['att_count']} logs</span></td>
        <td><a href="/delete_student/{s['id']}" onclick="return confirm('Delete {s['full_name']} and all their data?')" class="btn btn-sm btn-outline-danger"><i class="bi bi-trash"></i></a></td>
      </tr>""" for s in studs])
    content = f"""
    <div class="card table-card">
      <div class="d-flex align-items-center justify-content-between p-4 pb-0">
        <div><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">All Students</h6><small style="color:var(--text-muted)">{len(studs)} registered</small></div>
        <a href="/export_excel" class="btn btn-sm btn-outline-success"><i class="bi bi-file-earmark-excel me-1"></i>Export</a>
      </div>
      <div class="p-4">
        <table class="table mb-0">
          <thead><tr><th>Student</th><th>Roll No</th><th>Year</th><th>Email</th><th>Status</th><th>Attendance</th><th>Action</th></tr></thead>
          <tbody>{rows or '<tr><td colspan=7 class="text-center py-4" style="color:var(--text-muted)">No students yet</td></tr>'}</tbody>
        </table>
      </div>
    </div>"""
    return render("Students", content)

@app.route("/delete_student/<int:id>")
def delete_student(id):
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db   = get_db()
    user = db.execute("SELECT * FROM users WHERE id=? AND role='student'", (id,)).fetchone()
    if user:
        db.execute("DELETE FROM attendance WHERE student_id=?", (id,))
        db.execute("DELETE FROM users WHERE id=?", (id,))
        db.commit()
        import glob
        for f in glob.glob(f"dataset/User.{id}.*.jpg"):
            try: os.remove(f)
            except: pass
        train_model()
        flash(f"Student '{user['full_name']}' and all their data deleted.", "warning")
    db.close()
    return redirect(url_for('students'))

# ======================= ADMIN: RECORDS =======================
PER_PAGE = 20

@app.route("/records")
def records():
    if 'user_id' not in session: return redirect(url_for('login'))
    db          = get_db()
    query       = request.args.get('q', '')
    date_filter = request.args.get('date', '')
    page        = max(1, int(request.args.get('page', 1)))
    sql, params = "SELECT * FROM attendance WHERE 1=1", []
    if query:       sql += " AND student_name LIKE ?";  params.append(f"%{query}%")
    if date_filter: sql += " AND date=?";               params.append(date_filter)
    total = db.execute(sql.replace("SELECT *", "SELECT COUNT(*)"), params).fetchone()[0]
    sql += f" ORDER BY id DESC LIMIT {PER_PAGE} OFFSET {(page-1)*PER_PAGE}"
    logs  = db.execute(sql, params).fetchall()
    db.close()
    total_pages = math.ceil(total / PER_PAGE)
    q_str = f"&q={query}" if query else ""
    d_str = f"&date={date_filter}" if date_filter else ""
    def get_record_row(l, is_admin):
        action_cell = f'<td><a href="/delete_record/{l["id"]}" onclick="return confirm(\'Delete this record?\')" class="btn btn-sm btn-outline-danger"><i class="bi bi-trash"></i></a></td>' if is_admin else '<td></td>'
        entry_type = l['entry_type'] or 'auto'
        entry_badge = 'status-manual' if entry_type == 'manual' else 'status-approved'
        entry_label = '✏️ Manual' if entry_type == 'manual' else '✓ Auto'
        return f"""
      <tr>
        <td style="font-size:11.5px;color:var(--text-muted)">#A{l['id']:04d}</td>
        <td><div class="d-flex align-items-center gap-2">
          <div style="width:28px;height:28px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#a855f7);display:flex;align-items:center;justify-content:center;font-size:11px;color:#fff;font-weight:700">{l['student_name'][0].upper()}</div>
          <span style="font-weight:500">{l['student_name']}</span>
        </div></td>
        <td style="color:var(--text-secondary)">{l['date']}</td>
        <td style="color:var(--text-secondary)">{l['time']}</td>
        <td><span class="status-badge {entry_badge}">{entry_label}</span></td>
        <td style="font-size:11.5px;color:var(--text-muted)">{(l['notes'] or '')[:30] or '—'}</td>
        {action_cell}
      </tr>"""
    rows = "".join([get_record_row(l, session.get('role')=='admin') for l in logs])
    pg_html = ""
    if total_pages > 1:
        pg_html = '<div class="d-flex gap-1 flex-wrap mt-3 justify-content-center">'
        for p in range(1, total_pages + 1):
            active = 'btn-primary' if p == page else 'btn-outline-secondary'
            pg_html += f'<a href="/records?page={p}{q_str}{d_str}" class="btn btn-sm {active}">{p}</a>'
        pg_html += '</div>'
    content = f"""
    <div class="card mb-4 p-4 no-print">
      <form method="GET" class="row g-3 align-items-end">
        <div class="col-md-5"><label class="form-label">Search by Name</label><div class="search-wrap"><i class="bi bi-search si"></i><input type="text" name="q" class="form-control" placeholder="Student name..." value="{query}"></div></div>
        <div class="col-md-3"><label class="form-label">Filter by Date</label><input type="date" name="date" class="form-control" value="{date_filter}"></div>
        <div class="col-md-4 d-flex gap-2">
          <button class="btn btn-primary flex-fill"><i class="bi bi-funnel me-1"></i>Filter</button>
          <a href="/records" class="btn btn-outline-secondary">Reset</a>
          <button type="button" onclick="window.print()" class="btn btn-outline-secondary"><i class="bi bi-printer"></i></button>
        </div>
      </form>
    </div>
    <div class="card table-card">
      <div class="d-flex align-items-center justify-content-between p-4 pb-0">
        <div><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">Attendance Records</h6><small style="color:var(--text-muted)">{total} record(s) found &bull; Page {page} of {total_pages}</small></div>
        <a href="/export_excel" class="btn btn-sm btn-outline-success no-print"><i class="bi bi-file-earmark-excel me-1"></i>Export</a>
      </div>
      <div class="p-4">
        <table class="table mb-0">
          <thead><tr><th>#</th><th>Student</th><th>Date</th><th>Time</th><th>Type</th><th>Notes</th><th></th></tr></thead>
          <tbody>{rows or '<tr><td colspan=7 class="text-center py-5" style="color:var(--text-muted)"><i class="bi bi-inbox fs-3 d-block mb-2"></i>No records found</td></tr>'}</tbody>
        </table>
        {pg_html}
      </div>
    </div>"""
    return render("Records", content)

@app.route("/delete_record/<int:id>")
def delete_record(id):
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db = get_db()
    db.execute("DELETE FROM attendance WHERE id=?", (id,))
    db.commit()
    db.close()
    flash("Attendance record deleted.", "warning")
    return redirect(url_for('records'))

# ======================= ADMIN: MANUAL ATTENDANCE =======================
@app.route("/manual_attendance", methods=["GET", "POST"])
def manual_attendance():
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db = get_db()
    if request.method == "POST":
        student_id = request.form.get('student_id')
        att_date   = request.form.get('att_date', date.today().strftime("%Y-%m-%d"))
        att_time   = request.form.get('att_time', datetime.now().strftime("%H:%M:%S"))
        notes      = request.form.get('notes', '')
        student = db.execute("SELECT * FROM users WHERE id=? AND role='student' AND status='Approved'", (student_id,)).fetchone()
        if student:
            exists = db.execute("SELECT id FROM attendance WHERE student_name=? AND date=?", (student['full_name'], att_date)).fetchone()
            if exists:
                flash(f"Attendance for {student['full_name']} on {att_date} already exists.", "warning")
            else:
                db.execute("INSERT INTO attendance (student_id, student_name, date, time, entry_type, notes) VALUES (?, ?, ?, ?, 'manual', ?)",
                           (student['id'], student['full_name'], att_date, att_time, notes))
                db.commit()
                send_attendance_email(student['email'], student['full_name'], att_date, att_time, 'manual')
                flash(f"Manual attendance marked for {student['full_name']} on {att_date}.", "success")
        else:
            flash("Student not found or not approved.", "danger")
        db.close()
        return redirect(url_for('manual_attendance'))
    studs = db.execute("SELECT id, full_name, username, department, year FROM users WHERE role='student' AND status='Approved' ORDER BY full_name").fetchall()
    db.close()
    opts = "".join([f'<option value="{s["id"]}">{s["full_name"]} ({s["username"]}) — {s["department"] or "—"}</option>' for s in studs])
    content = f"""
    <div class="row g-4 justify-content-center">
      <div class="col-md-7">
        <div class="card p-4">
          <h6 class="mb-4" style="font-weight:700;color:var(--text-primary)"><i class="bi bi-pencil-square me-2 text-primary"></i>Manual Attendance Entry</h6>
          <form action="/manual_attendance" method="POST">
            <div class="mb-3"><label class="form-label">Select Student <span style="color:#ef4444">*</span></label><select name="student_id" class="form-select" required><option value="">— Choose approved student —</option>{opts}</select></div>
            <div class="row g-3">
              <div class="col-md-6"><label class="form-label">Date <span style="color:#ef4444">*</span></label><input type="date" name="att_date" class="form-control" value="{date.today().strftime('%Y-%m-%d')}" required></div>
              <div class="col-md-6"><label class="form-label">Time <span style="color:#ef4444">*</span></label><input type="time" name="att_time" class="form-control" value="{datetime.now().strftime('%H:%M')}" required></div>
            </div>
            <div class="mb-4 mt-3"><label class="form-label">Notes <span style="font-weight:400;color:var(--text-muted)">(optional)</span></label><input type="text" name="notes" class="form-control" placeholder="e.g. Late entry, Medical exemption..."></div>
            <div class="alert d-flex align-items-center gap-2 p-3" style="background:#fef9c3;border:1px solid #fde68a;border-radius:10px;font-size:12.5px;color:#a16207">
              <i class="bi bi-info-circle-fill"></i>
              <span>Manual entries are tagged <strong>Manual</strong> and attributed to <strong>{session['full_name']}</strong>. Duplicate daily entries are prevented.</span>
            </div>
            <button class="btn btn-primary px-5"><i class="bi bi-plus-circle me-2"></i>Mark Attendance</button>
          </form>
        </div>
      </div>
      <div class="col-md-5">
        <div class="card p-4" style="background:linear-gradient(135deg,#6366f1,#a855f7);border:none">
          <h6 style="font-weight:700;color:#fff;margin-bottom:16px"><i class="bi bi-lightbulb-fill me-2"></i>Manual Entry Guidelines</h6>
          <ul style="color:rgba(255,255,255,.85);font-size:13px;padding-left:18px;line-height:2">
            <li>Only for approved students</li>
            <li>One entry allowed per student per day</li>
            <li>Entries appear in all reports &amp; exports</li>
            <li>Tagged as <strong>Manual</strong> for audit trail</li>
            <li>Your name is logged as the marker</li>
          </ul>
        </div>
      </div>
    </div>"""
    return render("Manual Entry", content)

# ======================= ADMIN: ANALYTICS =======================
@app.route("/analytics")
def analytics():
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db = get_db()
    today = date.today()
    monthly_labels, monthly_counts = [], []
    for i in range(5, -1, -1):
        m = today.month - i
        y = today.year
        while m <= 0: m += 12; y -= 1
        label = datetime(y, m, 1).strftime('%b %Y')
        cnt = db.execute("SELECT COUNT(DISTINCT student_name) FROM attendance WHERE strftime('%Y-%m', date)=?", (f"{y}-{m:02d}",)).fetchone()[0]
        monthly_labels.append(label)
        monthly_counts.append(cnt)
    top_students = db.execute("SELECT student_name, COUNT(*) as cnt FROM attendance GROUP BY student_name ORDER BY cnt DESC LIMIT 10").fetchall()
    top_labels = [s['student_name'] for s in top_students]
    top_vals   = [s['cnt'] for s in top_students]
    dept_data = db.execute("""SELECT u.department, COUNT(DISTINCT a.student_name) as cnt
        FROM attendance a JOIN users u ON a.student_name=u.full_name
        WHERE u.department!='' GROUP BY u.department""").fetchall()
    dept_labels = [d['department'] for d in dept_data]
    dept_vals   = [d['cnt'] for d in dept_data]
    total_students = db.execute("SELECT COUNT(*) FROM users WHERE role='student' AND status='Approved'").fetchone()[0]
    total_logs     = db.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
    today_str      = today.strftime("%Y-%m-%d")
    today_present  = db.execute("SELECT COUNT(DISTINCT student_name) FROM attendance WHERE date=?", (today_str,)).fetchone()[0]
    manual_count   = db.execute("SELECT COUNT(*) FROM attendance WHERE entry_type='manual'").fetchone()[0]
    db.close()
    content = f"""
    <div class="row g-4 mb-4">
      <div class="col-6 col-md-3"><div class="stat-card purple"><div class="bg-icon"><i class="bi bi-people"></i></div><div class="icon"><i class="bi bi-people-fill" style="color:#fff"></i></div><div class="value" data-count="{total_students}">{total_students}</div><div class="label">Total Students</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card blue"><div class="bg-icon"><i class="bi bi-journal"></i></div><div class="icon"><i class="bi bi-journal-check" style="color:#fff"></i></div><div class="value" data-count="{total_logs}">{total_logs}</div><div class="label">Total Logs</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card green"><div class="bg-icon"><i class="bi bi-person-check"></i></div><div class="icon"><i class="bi bi-person-check-fill" style="color:#fff"></i></div><div class="value" data-count="{today_present}">{today_present}</div><div class="label">Present Today</div></div></div>
      <div class="col-6 col-md-3"><div class="stat-card teal"><div class="bg-icon"><i class="bi bi-pencil"></i></div><div class="icon"><i class="bi bi-pencil-fill" style="color:#fff"></i></div><div class="value" data-count="{manual_count}">{manual_count}</div><div class="label">Manual Entries</div></div></div>
    </div>
    <div class="row g-4 mb-4">
      <div class="col-md-7"><div class="card p-4"><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">6-Month Attendance Trend</h6><small class="text-muted d-block mb-3">Unique students present per month</small><canvas id="lineChart" height="180"></canvas></div></div>
      <div class="col-md-5"><div class="card p-4"><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">Department Breakdown</h6><small class="text-muted d-block mb-3">Attendance by department</small><canvas id="deptChart" height="200"></canvas></div></div>
    </div>
    <div class="card p-4"><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">Top 10 Most Present Students</h6><small class="text-muted d-block mb-3">All-time attendance logs</small><canvas id="topChart" height="120"></canvas></div>"""
    scripts = f"""<script>
    const lCtx=document.getElementById('lineChart').getContext('2d');
    const lg=lCtx.createLinearGradient(0,0,0,220);
    lg.addColorStop(0,'rgba(99,102,241,.4)');lg.addColorStop(1,'rgba(99,102,241,0)');
    new Chart(lCtx,{{type:'line',data:{{labels:{monthly_labels},datasets:[{{label:'Students Present',data:{monthly_counts},borderColor:'#6366f1',backgroundColor:lg,borderWidth:2.5,fill:true,tension:.4,pointBackgroundColor:'#6366f1',pointRadius:5,pointHoverRadius:7}}]}},options:{{responsive:true,plugins:{{legend:{{display:false}}}},scales:{{y:{{beginAtZero:true,grid:{{color:'rgba(148,163,184,.1)'}},ticks:{{color:'#94a3b8',stepSize:1}}}},x:{{grid:{{display:false}},ticks:{{color:'#94a3b8'}}}}}}}}
    }});
    new Chart(document.getElementById('deptChart').getContext('2d'),{{
      type:'doughnut',
      data:{{labels:{dept_labels},datasets:[{{data:{dept_vals},backgroundColor:['#6366f1','#22c55e','#f59e0b','#ef4444','#14b8a6','#a855f7'],borderWidth:2,hoverOffset:8}}]}},
      options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{position:'bottom',labels:{{font:{{size:11}},padding:8,color:'#94a3b8'}}}}}}}}
    }});
    const colors=['#6366f1','#3b82f6','#22c55e','#f59e0b','#ef4444','#14b8a6','#a855f7','#f43f5e','#0ea5e9','#84cc16'];
    new Chart(document.getElementById('topChart').getContext('2d'),{{
      type:'bar',
      data:{{labels:{top_labels},datasets:[{{data:{top_vals},backgroundColor:colors.slice(0,{len(top_labels)}),borderRadius:6}}]}},
      options:{{responsive:true,plugins:{{legend:{{display:false}}}},scales:{{y:{{beginAtZero:true,grid:{{color:'rgba(148,163,184,.1)'}},ticks:{{stepSize:1,color:'#94a3b8'}}}},x:{{grid:{{display:false}},ticks:{{color:'#94a3b8',maxRotation:30}}}}}}}}
    }});
    </script>"""
    return render("Analytics", content, scripts)

@app.route("/send_daily_summary_now")
def send_daily_summary_now():
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    send_daily_summary()
    flash("✅ Daily attendance summary emails sent to all students!", "success")
    return redirect(url_for('dashboard'))

# ======================= ADMIN: LOW ATTENDANCE =======================
@app.route("/low_attendance")
def low_attendance():
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    db = get_db()
    studs = db.execute("SELECT id, full_name, username, department, year FROM users WHERE role='student' AND status='Approved'").fetchall()
    today = date.today()
    y, m = today.year, today.month
    from calendar import monthrange
    _, num_days = monthrange(y, m)
    today_str = today.strftime("%Y-%m-%d")
    total_working = sum(1 for d in range(1, num_days + 1) if f"{y}-{m:02d}-{d:02d}" <= today_str)
    low_students = []
    for s in studs:
        present = db.execute("SELECT COUNT(*) FROM attendance WHERE student_name=? AND strftime('%Y-%m', date)=?", (s['full_name'], f"{y}-{m:02d}")).fetchone()[0]
        pct = round(present / total_working * 100) if total_working else 0
        if pct < 75:
            low_students.append({'name': s['full_name'], 'username': s['username'],
                                  'dept': s['department'] or '—', 'year': s['year'] or '—',
                                  'present': present, 'absent': total_working - present, 'pct': pct})
    db.close()
    low_students.sort(key=lambda x: x['pct'])
    rows = "".join([f"""<tr>
      <td><div class="d-flex align-items-center gap-2">
        <div style="width:32px;height:32px;border-radius:50%;background:linear-gradient(135deg,#ef4444,#f97316);display:flex;align-items:center;justify-content:center;font-size:12px;color:#fff;font-weight:700">{s['name'][0].upper()}</div>
        <div><div style="font-weight:600;font-size:13px;color:var(--text-primary)">{s['name']}</div><div style="font-size:10.5px;color:var(--text-muted)">{s['dept']} &bull; {s['year']}</div></div>
      </div></td>
      <td><code>{s['username']}</code></td>
      <td style="color:var(--text-secondary)">{s['present']}</td>
      <td style="color:var(--text-secondary)">{s['absent']}</td>
      <td><div class="d-flex align-items-center gap-2">
        <div class="progress flex-fill" style="height:6px;width:80px"><div class="progress-bar" style="width:{s['pct']}%;background:{'#ef4444' if s['pct']<50 else '#f59e0b'}"></div></div>
        <span style="font-size:12.5px;font-weight:700;color:{'#ef4444' if s['pct']<50 else '#f59e0b'}">{s['pct']}%</span>
      </div></td>
    </tr>""" for s in low_students])
    content = f"""
    <div class="row g-4 mb-4">
      <div class="col-md-4"><div class="stat-card rose"><div class="bg-icon"><i class="bi bi-exclamation-triangle"></i></div><div class="icon"><i class="bi bi-exclamation-triangle-fill" style="color:#fff"></i></div><div class="value" data-count="{len(low_students)}">{len(low_students)}</div><div class="label">Students Below 75%</div></div></div>
      <div class="col-md-4"><div class="stat-card orange"><div class="bg-icon"><i class="bi bi-calendar"></i></div><div class="icon"><i class="bi bi-calendar3" style="color:#fff"></i></div><div class="value">{total_working}</div><div class="label">Working Days This Month</div></div></div>
      <div class="col-md-4"><div class="stat-card teal"><div class="bg-icon"><i class="bi bi-graph-up"></i></div><div class="icon"><i class="bi bi-graph-up-arrow" style="color:#fff"></i></div><div class="value">{today.strftime('%b %Y')}</div><div class="label">Current Month</div></div></div>
    </div>
    <div class="card table-card">
      <div class="p-4 pb-0 d-flex align-items-center justify-content-between">
        <div><h6 class="mb-1" style="font-weight:700;color:var(--text-primary)">⚠️ Low Attendance Report — {today.strftime('%B %Y')}</h6><small style="color:var(--text-muted)">{len(low_students)} students below 75% threshold &bull; Sorted by attendance rate</small></div>
        <button onclick="window.print()" class="btn btn-sm btn-outline-secondary no-print"><i class="bi bi-printer me-1"></i>Print</button>
      </div>
      <div class="p-4">
        <table class="table mb-0">
          <thead><tr><th>Student</th><th>Roll No</th><th>Present</th><th>Absent</th><th>Rate</th></tr></thead>
          <tbody>{rows or '<tr><td colspan=5 class="text-center py-5" style="color:var(--text-muted)"><i class="bi bi-check-circle-fill text-success fs-2 d-block mb-2"></i>All students have attendance above 75%! Great!</td></tr>'}</tbody>
        </table>
      </div>
    </div>"""
    return render("Low Attendance", content)

# ======================= ADMIN: RETRAIN =======================
@app.route("/retrain")
def retrain():
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    count = len([f for f in os.listdir('dataset') if f.endswith('.jpg')]) if os.path.exists('dataset') else 0
    result = train_model()
    if result:
        flash(f"✓ Model retrained successfully using {count} face images!", "success")
    else:
        flash("No face images found in dataset. Register students first.", "warning")
    return redirect(url_for('dashboard'))

# ======================= SCANNER =======================
@app.route("/live_scanner")
def live_scanner():
    if 'user_id' not in session: return redirect(url_for('login'))
    if session.get('role') != 'admin':
        flash("Access denied. Students cannot access the live scanner.", "danger")
        return redirect(url_for('dashboard'))
    if not os.path.exists("trainer.yml"):
        flash("Model not trained. Register and approve students first.", "warning")
        return redirect(url_for('dashboard'))
    # FIX: added missing closing > on col-md-4 div
    content = """
    <div id="attPopupContainer" style="position:fixed;bottom:24px;right:24px;z-index:9999;display:flex;flex-direction:column;gap:12px;pointer-events:none;"></div>
    <div class="row g-4">
      <div class="col-md-8">
        <div class="card p-4">
          <div class="d-flex align-items-center gap-2 mb-3">
            <span class="live-dot"></span>
            <h6 class="mb-0" style="font-weight:700;color:var(--text-primary)">Live Camera Feed</h6>
            <span style="font-size:11px;color:var(--text-muted);margin-left:4px">Attendance marks automatically</span>
          </div>
          <div class="camera-frame text-center bg-dark" style="min-height:300px">
            <div class="camera-overlay"><span class="live-dot" style="width:5px;height:5px;margin-right:3px"></span> LIVE</div>
            <img src="/video_feed" class="img-fluid w-100" style="display:block" onerror="this.style.display='none';document.getElementById('camErr').style.display='block'">
            <div id="camErr" style="display:none;padding:60px 20px;color:#94a3b8">
              <i class="bi bi-camera-video-off-fill" style="font-size:48px;display:block;margin-bottom:12px"></i>
              Camera unavailable. Check webcam connection.
            </div>
          </div>
        </div>
      </div>
      <div class="col-md-4">
        <div class="card p-4 h-100 d-flex flex-column">
          <h6 class="mb-3" style="font-weight:700;color:var(--text-primary)"><i class="bi bi-info-circle me-2 text-primary"></i>Scanner Guide</h6>
          <ul class="list-unstyled" style="font-size:13px;color:var(--text-secondary)">
            <li class="mb-3 d-flex gap-2"><span style="width:24px;height:24px;border-radius:50%;background:#dcfce7;color:#15803d;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;flex-shrink:0">1</span>Ensure good lighting on your face</li>
            <li class="mb-3 d-flex gap-2"><span style="width:24px;height:24px;border-radius:50%;background:#dbeafe;color:#1d4ed8;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;flex-shrink:0">2</span>Look directly at the camera from ~50cm</li>
            <li class="mb-3 d-flex gap-2"><span style="width:24px;height:24px;border-radius:50%;background:#fef9c3;color:#a16207;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;flex-shrink:0">3</span><span>Green = verified &bull; Orange = blink needed &bull; Blue = unknown</span></li>
            <li class="mb-3 d-flex gap-2"><span style="width:24px;height:24px;border-radius:50%;background:#fce7f3;color:#be185d;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;flex-shrink:0">4</span><span><strong>Blink once</strong> to prove liveness — photos won't work!</span></li>
          </ul>
          <div class="mt-auto p-3 rounded-3" style="background:#f0fdf4;border:1px solid #bbf7d0">
            <div style="font-size:12px;color:#15803d;font-weight:600"><i class="bi bi-shield-check me-1"></i>Confidence threshold: 55%</div>
            <div style="font-size:11px;color:#4ade80;margin-top:2px">Only approved students recognized</div>
          </div>
          <div class="mt-3">
            <a href="/records" class="btn btn-outline-primary w-100 btn-sm"><i class="bi bi-journal-richtext me-2"></i>View Today's Records</a>
          </div>
        </div>
      </div>
    </div>"""
    scripts = """<script>
    function showAttPopup(name, time, date) {
        const container = document.getElementById('attPopupContainer');
        const popup = document.createElement('div');
        popup.style.cssText = `background:#ffffff;border-left:5px solid #22c55e;border-radius:16px;padding:16px 20px;box-shadow:0 20px 50px rgba(0,0,0,0.18);display:flex;align-items:center;gap:14px;min-width:300px;max-width:360px;pointer-events:all;animation:popupIn .4s cubic-bezier(.175,.885,.32,1.275);`;
        popup.innerHTML = `
            <div style="width:48px;height:48px;border-radius:50%;background:linear-gradient(135deg,#22c55e,#16a34a);display:flex;align-items:center;justify-content:center;font-size:22px;flex-shrink:0;box-shadow:0 4px 12px rgba(34,197,94,.4);">✅</div>
            <div style="flex:1">
                <div style="font-size:13.5px;font-weight:700;color:#0f172a;">Attendance Marked!</div>
                <div style="font-size:13px;font-weight:600;color:#15803d;margin-top:2px;">${name}</div>
                <div style="font-size:11px;color:#94a3b8;margin-top:3px;"><i class="bi bi-clock me-1"></i>${time} &nbsp;|&nbsp; <i class="bi bi-calendar me-1"></i>${date}</div>
            </div>
            <button onclick="this.parentElement.remove()" style="background:none;border:none;color:#94a3b8;font-size:18px;cursor:pointer;padding:0;line-height:1;flex-shrink:0;">×</button>
        `;
        container.appendChild(popup);
        setTimeout(() => {
            popup.style.transition = 'opacity .4s, transform .4s';
            popup.style.opacity = '0';
            popup.style.transform = 'translateX(40px)';
            setTimeout(() => popup.remove(), 400);
        }, 5000);
    }
    const style = document.createElement('style');
    style.textContent = `@keyframes popupIn { from { opacity:0; transform:translateX(60px) scale(.9); } to { opacity:1; transform:translateX(0) scale(1); } }`;
    document.head.appendChild(style);
    setInterval(() => {
        fetch('/api/attendance_event').then(r => r.json()).then(events => {
            events.forEach(ev => { showAttPopup(ev.name, ev.time, ev.date); });
        }).catch(() => {});
    }, 2000);
    </script>"""
    return render("Scanner", content, scripts)

def gen_frames():
    if os.path.exists('trainer.yml'):
        recognizer.read('trainer.yml')
    cap = cv2.VideoCapture(0)
    blink_tracker = {}
    while True:
        success, frame = cap.read()
        if not success: break
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            uid, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 55:
                db   = get_db()
                user = db.execute("SELECT * FROM users WHERE id=? AND status='Approved'", (uid,)).fetchone()
                if user:
                    if uid not in blink_tracker:
                        blink_tracker[uid] = {'prev_eyes_open': None, 'blink_count': 0, 'verified': False}
                    state = blink_tracker[uid]
                    if not state['verified']:
                        face_roi = gray[y:y+h, x:x+w]
                        eyes = eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=5, minSize=(int(w*0.1), int(h*0.1)))
                        eyes_open_now = len(eyes) >= 2
                        if state['prev_eyes_open'] is True and not eyes_open_now:
                            state['blink_count'] += 1
                        state['prev_eyes_open'] = eyes_open_now
                        if state['blink_count'] >= 1:
                            state['verified'] = True
                    if state['verified']:
                        today = date.today().strftime("%Y-%m-%d")
                        t     = datetime.now().strftime("%H:%M:%S")
                        exists = db.execute("SELECT id FROM attendance WHERE student_name=? AND date=?", (user['full_name'], today)).fetchone()
                        if not exists:
                            db.execute("INSERT INTO attendance (student_name,student_id,date,time,entry_type,marked_by) VALUES (?,?,?,?,?,?)",
                                       (user['full_name'], user['id'], today, t, 'auto', 'system'))
                            db.commit()
                            attendance_events[uid] = {'name': user['full_name'], 'date': today, 'time': t, 'new': True}
                            send_attendance_email(user['email'], user['full_name'], today, t, 'auto')
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 200, 80), 2)
                        cv2.putText(frame, f"  {user['full_name']} [LIVE]", (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 200, 80), 2)
                    else:
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 165, 255), 2)
                        cv2.putText(frame, f"  {user['full_name']} — Blink to verify!", (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
                db.close()
            else:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (60, 80, 255), 2)
                cv2.putText(frame, "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (60, 80, 255), 2)
        ret, buf = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

@app.route('/video_feed')
def video_feed():
    if session.get('role') != 'admin':
        return "", 403
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ======================= EXPORT EXCEL =======================
@app.route("/export_excel")
def export_excel():
    if session.get('role') != 'admin': return redirect(url_for('dashboard'))
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
        db = get_db()
        rows = db.execute("SELECT student_name, date, time, entry_type, notes, marked_by FROM attendance ORDER BY date DESC, time DESC").fetchall()
        db.close()
        wb = Workbook()
        ws = wb.active
        ws.title = "Attendance Report"
        ws.merge_cells('A1:F1')
        ws['A1'] = "POTE PATIL COLLEGE — SmartScan Attendance Report"
        ws['A1'].font = Font(name='Calibri', bold=True, size=14, color='FFFFFF')
        ws['A1'].fill = PatternFill("solid", fgColor="6366F1")
        ws['A1'].alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[1].height = 36
        ws.merge_cells('A2:F2')
        ws['A2'] = f"Generated on {datetime.now().strftime('%d %B %Y at %H:%M:%S')}"
        ws['A2'].font = Font(name='Calibri', size=10, italic=True, color='94A3B8')
        ws['A2'].alignment = Alignment(horizontal='center')
        ws.row_dimensions[2].height = 20
        headers = ["Student Name", "Date", "Time", "Entry Type", "Notes", "Marked By"]
        header_fill = PatternFill("solid", fgColor="E0E7FF")
        thin = Side(style='thin', color='D1D5DB')
        border = Border(left=thin, right=thin, top=thin, bottom=thin)
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=3, column=col, value=h)
            cell.font = Font(name='Calibri', bold=True, size=11, color='4338CA')
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = border
        ws.row_dimensions[3].height = 22
        fill_light  = PatternFill("solid", fgColor="FAFAFA")
        fill_alt    = PatternFill("solid", fgColor="F0F4FF")
        fill_manual = PatternFill("solid", fgColor="DBEAFE")
        for i, row in enumerate(rows, 4):
            fill = fill_manual if row['entry_type'] == 'manual' else (fill_alt if i % 2 == 0 else fill_light)
            data = [row['student_name'], row['date'], row['time'],
                    ('✏ Manual' if row['entry_type'] == 'manual' else '📸 Auto'),
                    row['notes'] or '', row['marked_by'] or 'system']
            for col, val in enumerate(data, 1):
                cell = ws.cell(row=i, column=col, value=val)
                cell.fill = fill
                cell.font = Font(name='Calibri', size=10)
                cell.alignment = Alignment(vertical='center')
                cell.border = border
            ws.row_dimensions[i].height = 18
        col_widths = [30, 14, 12, 14, 30, 20]
        for col, w in enumerate(col_widths, 1):
            ws.column_dimensions[get_column_letter(col)].width = w
        ws2 = wb.create_sheet("Summary")
        ws2['A1'] = "Summary"; ws2['A1'].font = Font(bold=True, size=12)
        total  = len(rows)
        manual = sum(1 for r in rows if r['entry_type'] == 'manual')
        auto   = total - manual
        for r, (label, val) in enumerate([("Total Records", total), ("Auto (Face)", auto), ("Manual Entries", manual), ("Report Date", datetime.now().strftime('%Y-%m-%d'))], 2):
            ws2.cell(row=r, column=1, value=label).font = Font(bold=True)
            ws2.cell(row=r, column=2, value=val)
        fname = os.path.join("exports", f"SmartScan_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
        wb.save(fname)
        flash(f"✓ Formatted Excel report generated: {fname} ({total} records)", "success")
    except ImportError:
        db = get_db()
        df = pd.read_sql_query("SELECT student_name AS 'Student Name', date AS 'Date', time AS 'Time', entry_type AS 'Type', notes AS 'Notes' FROM attendance ORDER BY date DESC", db)
        db.close()
        fname = os.path.join("exports", f"SmartScan_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
        df.to_excel(fname, index=False)
        flash(f"✓ Excel report generated: {fname}", "success")
    except Exception as e:
        flash(f"Export error: {str(e)}", "danger")
    return redirect(url_for('records'))

# ======================= SCHEDULER =======================
scheduler = BackgroundScheduler()
scheduler.add_job(func=send_daily_summary, trigger='cron', hour=18, minute=0,
                  id='daily_summary', replace_existing=True)
scheduler.start()

import atexit
atexit.register(lambda: scheduler.shutdown())

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
