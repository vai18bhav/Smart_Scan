from flask import Flask, request, redirect, url_for, session, flash
import sqlite3
import cv2
import os
import numpy as np
from datetime import datetime

app = Flask(__name__)
app.secret_key = "smartattendance_secret_key"

# ---------------- DATABASE INITIALIZATION ----------------
def init_db():
    conn = sqlite3.connect("attendance.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            status TEXT DEFAULT 'Pending'
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT,
            date TEXT,
            time TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ---------------- MODERN UI LAYOUT ----------------
def layout(content, title="Dashboard"):
    # Check if user is logged in for nav visibility
    nav_links = ""
    if session.get('admin'):
        nav_links = """
            <li class="nav-item"><a class="nav-link" href="/dashboard"><i class="fas fa-th-large me-1"></i> Dashboard</a></li>
            <li class="nav-item"><a class="nav-link" href="/register"><i class="fas fa-user-plus me-1"></i> Register</a></li>
            <li class="nav-item"><a class="nav-link" href="/approve"><i class="fas fa-check-double me-1"></i> Approve</a></li>
            <li class="nav-item"><a class="nav-link" href="/records"><i class="fas fa-clipboard-list me-1"></i> Records</a></li>
            <li class="nav-item ms-lg-3"><a href="/attendance" class="btn btn-primary btn-sm rounded-pill px-3"><i class="fas fa-camera me-1"></i> Launch Scanner</a></li>
            <li class="nav-item ms-lg-2"><a href="/logout" class="nav-link text-danger"><i class="fas fa-power-off"></i></a></li>
        """

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{title} | Smart Attendance</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.2/css/all.min.css">
        <style>
            body {{ background-color: #f4f7f6; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }}
            .navbar {{ background: #1a1d20 !important; box-shadow: 0 2px 15px rgba(0,0,0,0.1); }}
            .card {{ border: none; border-radius: 15px; box-shadow: 0 5px 20px rgba(0,0,0,0.05); }}
            .btn-primary {{ background: #4e73df; border: none; }}
            .nav-link {{ font-size: 0.9rem; transition: 0.3s; }}
            .nav-link:hover {{ color: #4e73df !important; }}
            .table thead {{ background: #f8f9fc; }}
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark bg-dark mb-4">
            <div class="container">
                <a class="navbar-brand fw-bold" href="/dashboard"><i class="fas fa-shield-alt text-primary me-2"></i>SMART SCAN</a>
                <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarNav">
                    <span class="navbar-toggler-icon"></span>
                </button>
                <div class="collapse navbar-collapse" id="navbarNav">
                    <ul class="navbar-nav ms-auto align-items-center">
                        {nav_links}
                    </ul>
                </div>
            </div>
        </nav>
        <div class="container">
            {content}
        </div>
        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>
    """

# ---------------- ROUTES ----------------

@app.route('/', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        if request.form['username']=="admin" and request.form['password']=="1234":
            session['admin']=True
            return redirect(url_for('dashboard'))
    
    login_card = """
    <div class="row justify-content-center mt-5">
        <div class="col-md-4">
            <div class="card p-4">
                <div class="text-center mb-4">
                    <h3 class="fw-bold">Admin Login</h3>
                    <p class="text-muted">Enter credentials to access portal</p>
                </div>
                <form method='POST'>
                    <div class="mb-3">
                        <input name='username' class="form-control" placeholder='Username' required>
                    </div>
                    <div class="mb-3">
                        <input name='password' type='password' class="form-control" placeholder='Password' required>
                    </div>
                    <button class="btn btn-primary w-100">Sign In</button>
                </form>
            </div>
        </div>
    </div>
    """
    return layout(login_card, "Login")

@app.route('/dashboard')
def dashboard():
    if 'admin' not in session: return redirect(url_for('login'))

    conn = sqlite3.connect("attendance.db")
    cursor = conn.cursor()
    total_students = cursor.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    pending = cursor.execute("SELECT COUNT(*) FROM students WHERE status='Pending'").fetchone()[0]
    total_att = cursor.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
    conn.close()

    content = f"""
    <div class="row g-4">
        <div class="col-md-4">
            <div class="card p-4 border-start border-primary border-5">
                <div class="d-flex justify-content-between align-items-center">
                    <div><h6 class="text-primary fw-bold text-uppercase mb-1">Total Students</h6>
                    <h2 class="fw-bold">{total_students}</h2></div>
                    <i class="fas fa-users fa-2x text-gray-300"></i>
                </div>
            </div>
        </div>
        <div class="col-md-4">
            <div class="card p-4 border-start border-warning border-5">
                <div class="d-flex justify-content-between align-items-center">
                    <div><h6 class="text-warning fw-bold text-uppercase mb-1">Pending Approval</h6>
                    <h2 class="fw-bold">{pending}</h2></div>
                    <i class="fas fa-clock fa-2x text-gray-300"></i>
                </div>
            </div>
        </div>
        <div class="col-md-4">
            <div class="card p-4 border-start border-success border-5">
                <div class="d-flex justify-content-between align-items-center">
                    <div><h6 class="text-success fw-bold text-uppercase mb-1">Logged Attendance</h6>
                    <h2 class="fw-bold">{total_att}</h2></div>
                    <i class="fas fa-calendar-check fa-2x text-gray-300"></i>
                </div>
            </div>
        </div>
    </div>
    """
    return layout(content)

@app.route('/register', methods=['GET','POST'])
def register():
    if 'admin' not in session: return redirect(url_for('login'))
    
    if request.method == 'POST':
        name = request.form['name']
        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()
        cursor.execute("INSERT INTO students (name,status) VALUES (?,?)",(name,"Pending"))
        student_id = cursor.lastrowid
        conn.commit()
        conn.close()

        if not os.path.exists("dataset"): os.makedirs("dataset")
        cam = cv2.VideoCapture(0)
        detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        count = 0
        while True:
            ret, img = cam.read()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray,1.3,5)
            for (x,y,w,h) in faces:
                count+=1
                cv2.imwrite(f"dataset/User.{student_id}.{count}.jpg",gray[y:y+h,x:x+w])
                cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
            cv2.imshow("Registering - Keep Looking at Camera",img)
            if cv2.waitKey(1)==27 or count>=30: break
        cam.release()
        cv2.destroyAllWindows()
        train_model()
        return redirect(url_for('approve'))

    content="""
    <div class="card p-4 col-md-6 mx-auto">
        <h4 class="mb-4 fw-bold"><i class="fas fa-user-plus me-2 text-primary"></i>Register New Student</h4>
        <form method='POST'>
            <div class="mb-3">
                <label class="form-label">Full Name</label>
                <input name='name' class='form-control form-control-lg' placeholder='Enter student name' required>
            </div>
            <p class="text-muted small"><i class="fas fa-info-circle me-1"></i> Camera will open to capture 30 face samples.</p>
            <button class='btn btn-primary w-100 py-2'>Start Face Capture</button>
        </form>
    </div>
    """
    return layout(content)

def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = [], []
    for file in os.listdir("dataset"):
        img = cv2.imread(os.path.join("dataset",file),cv2.IMREAD_GRAYSCALE)
        ids.append(int(file.split(".")[1]))
        faces.append(img)
    recognizer.train(faces,np.array(ids))
    recognizer.save("trainer.yml")

@app.route('/approve')
def approve():
    conn = sqlite3.connect("attendance.db")
    students = conn.execute("SELECT * FROM students WHERE status='Pending'").fetchall()
    conn.close()
    
    rows=""
    for s in students:
        rows+=f"""<tr><td>{s[0]}</td><td class='fw-bold'>{s[1]}</td>
        <td><a href='/approve_student/{s[0]}' class='btn btn-success btn-sm me-2'>Approve</a>
        <a href='/reject_student/{s[0]}' class='btn btn-outline-danger btn-sm'>Reject</a></td></tr>"""

    content=f"""
    <div class="card p-4">
        <h4 class="mb-4">Pending Registrations</h4>
        <table class='table table-hover align-middle'>
            <thead class="table-light"><tr><th>ID</th><th>Name</th><th>Action</th></tr></thead>
            <tbody>{rows if rows else '<tr><td colspan="3" class="text-center">No pending requests</td></tr>'}</tbody>
        </table>
    </div>"""
    return layout(content)

@app.route('/approve_student/<int:id>')
def approve_student(id):
    conn = sqlite3.connect("attendance.db")
    conn.execute("UPDATE students SET status='Approved' WHERE id=?",(id,))
    conn.commit()
    conn.close()
    return redirect(url_for('approve'))

@app.route('/attendance')
def attendance():
    if not os.path.exists("trainer.yml"): return "Model not trained yet."
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer.yml")
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cam = cv2.VideoCapture(0)

    while True:
        ret,img = cam.read()
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray,1.3,5)

        for(x,y,w,h) in faces:
            id,conf = recognizer.predict(gray[y:y+h,x:x+w])
            if conf < 65:
                conn = sqlite3.connect("attendance.db")
                cursor = conn.cursor()
                res = cursor.execute("SELECT name FROM students WHERE id=? AND status='Approved'",(id,)).fetchone()
                if res:
                    name = res[0]
                    now = datetime.now()
                    date, time = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
                    # Check if already marked in last hour
                    last = cursor.execute("SELECT time FROM attendance WHERE student_name=? AND date=? ORDER BY id DESC LIMIT 1",(name,date)).fetchone()
                    if not last or (datetime.strptime(time,"%H:%M:%S")-datetime.strptime(last[0],"%H:%M:%S")).seconds > 3600:
                        cursor.execute("INSERT INTO attendance (student_name,date,time) VALUES (?,?,?)",(name,date,time))
                        conn.commit()
                        color = (0,255,0)
                        label = f"{name} (Marked)"
                    else:
                        color = (0,165,255)
                        label = f"{name} (Already Marked)"
                conn.close()
            else:
                color, label = (0,0,255), "Unknown"
            
            cv2.rectangle(img,(x,y),(x+w,y+h),color,2)
            cv2.putText(img,label,(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)

        cv2.imshow("Smart Attendance Scanner - Press ESC to Exit",img)
        if cv2.waitKey(1)==27: break
    cam.release()
    cv2.destroyAllWindows()
    return redirect(url_for('dashboard'))

@app.route('/records')
def records():
    conn = sqlite3.connect("attendance.db")
    data = conn.execute("SELECT * FROM attendance ORDER BY id DESC").fetchall()
    conn.close()
    rows = "".join([f"<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td></tr>" for r in data])
    content=f"""
    <div class="card p-4">
        <div class="d-flex justify-content-between mb-4">
            <h4>Attendance History</h4>
            <button class="btn btn-outline-secondary btn-sm" onclick="window.print()"><i class="fas fa-print me-1"></i> Export PDF</button>
        </div>
        <table class='table table-striped'>
            <thead><tr><th>Ref ID</th><th>Student Name</th><th>Date</th><th>Time</th></tr></thead>
            <tbody>{rows}</tbody>
        </table>
    </div>"""
    return layout(content)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

if __name__=="__main__":
    app.run(debug=True)