# Smart_Scan

Smart Scan – Face Recognition Attendance System. Automated attendance management using facial recognition (OpenCV LBPH) with blink-based liveness detection to identify users and mark attendance accurately in real time, reducing manual effort and proxy attendance.

## Project Structure

- `new/123.py` — **SmartScan v2.0** (main Flask app): role-based login (`admin` / `student`), webcam face registration, admin approval workflow, live MJPEG scanner with blink liveness verification, manual attendance entry, attendance records & pagination, Chart.js analytics, low-attendance report, Excel export, dark/light theme, and scheduled daily email summaries.
- `new/app.py` — Legacy **v1 prototype** using desktop `cv2.imshow` windows.
- `requirements.txt` — Python dependencies (`opencv-contrib-python` is required for `cv2.face.LBPHFaceRecognizer_create`).
- `.env.example` — Template for optional email notification settings.

> **Note:** Local runtime data (`dataset/`, `exports/`, `trainer.yml`, `*.db`, `attendance.csv`, and `*.log`) is excluded via `.gitignore` so personal face images, databases, and logs are not pushed to GitHub.

## Quick Start

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Optional: configure email notifications**
   Set these environment variables (see `.env.example`) for account-approval, attendance, and daily 18:00 summary emails:
   - `MAIL_SERVER` (default: `smtp.gmail.com`)
   - `MAIL_PORT` (default: `587`)
   - `MAIL_USERNAME`
   - `MAIL_PASSWORD`

4. **Run the app**
   ```powershell
   cd new
   python 123.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
   - Default admin login: `admin` / `admin123` (**change this before any real deployment**)
   - Students register at `/student_register`, get captured via webcam, and wait for admin approval before logging in or being recognized.
