# app.py (Final Complete and Corrected Version)

import os
import sqlite3
import datetime
from pathlib import Path
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify, send_from_directory, Response
)
from werkzeug.utils import secure_filename
import threading
import time
import cv2
import traceback

# Import all tracking functions
from tracker import (
    detect_image,
    extract_frame,
    track_yolo11x_accurate,
    track_yolo11n_fast,
    track_fasterrcnn_deepsort,
    detect_frame_for_preview
)

# ---------------- Configuration & Path Setup ----------------
app = Flask(__name__)
app.secret_key = "supersecretkey" # CHANGE IN PRODUCTION!
DB_PATH = "database.db"
UPLOAD_FOLDER = "uploads"

# Base output structure
BASE_OUTPUT_DIR = Path(__file__).parent / "static" / "outputs"
IMAGE_OUTPUT_DIR = BASE_OUTPUT_DIR / "image_outputs"
PREVIEW_OUTPUT_DIR = BASE_OUTPUT_DIR / "previews"
TRACKED_OUTPUT_DIR = BASE_OUTPUT_DIR / "tracked_outputs"

# Create all necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TRACKED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Global: job_key → {"current": int, "total": int, "progress": int}
tracking_progress = {}

# MAPPING: Frontend model name (e.g., from request.form) to the tracker function
MODEL_MAP = {
    # Original, standard keys:
    "yolo11x_deepsort": track_yolo11x_accurate,
    "yolo11n_deepsort": track_yolo11n_fast,
    "frcnn_deepsort": track_fasterrcnn_deepsort,
    
    # FIX for the IDs received from the frontend:
    "yolov11_deepsort": track_yolo11n_fast,
    "track_yolo11n_fast": track_yolo11n_fast,
    "track_yolo11x_accurate": track_yolo11x_accurate,
    "track_fasterrcnn_deepsort": track_fasterrcnn_deepsort
}

# ---------------- File Path Helper Functions ----------------
def get_file_base_name(filename):
    """Returns the filename stem without extension."""
    return Path(filename).stem

def get_detection_output_path(input_filename, prompt, ext=".jpg"):
    base_name = get_file_base_name(input_filename)
    safe_prompt = prompt if prompt is not None else ""
    tag = (safe_prompt.strip() or "all").lower().replace(" ", "_").replace(",", "")
    output_filename = f"{base_name}detected{tag}{ext}"
    return str(IMAGE_OUTPUT_DIR / output_filename)

def get_preview_output_path(input_filename, frame_idx, ext=".jpg"):
    base_name = get_file_base_name(input_filename)
    output_filename = f"{base_name}preview{frame_idx}{ext}"
    return str(PREVIEW_OUTPUT_DIR / output_filename)

def get_tracking_output_path(input_filename, selected_labels, model_id, ext=".mp4"):
    base_name = get_file_base_name(input_filename)
    labels_str = "_".join(sorted(list(set(selected_labels))))
    tag = labels_str or "all"
    output_filename = f"{base_name}tracked_{model_id}_{tag}{ext}" # Added model_id
    return str(TRACKED_OUTPUT_DIR / output_filename)

# ---------------- Progress Stream ----------------
@app.route("/progress")
def progress():
    key = request.args.get("key")
    def stream():
        last_sent = ""
        while True:
            # The tracking thread removes the key on completion/error, so check for its existence
            if key not in tracking_progress:
                break
                
            data = tracking_progress.get(key, {"current": 0, "total": 1, "progress": 0})
            message = f"{data['progress']}|{data['current']}|{data['total']}"
            
            if message != last_sent:
                yield f"data: {message}\n\n"
                last_sent = message
                
            # Exit stream on completion (100) or error (-1)
            if data["progress"] >= 100 or data["progress"] == -1:
                break
                
            time.sleep(0.3)
            
        # We REMOVED the tracking_progress.pop(key, None) from here to fix the race condition.
    return Response(stream(), mimetype="text/event-stream")

# ---------------- Security Questions & DB ----------------
SECURITY_QUESTIONS = [
    "What was the name of your first pet?",
    "What is your mother’s maiden name?",
    "What was the make of your first car?",
    "In which city were you born?",
    "What is your favorite book?",
    "What is your favorite food?",
    "What was the name of your elementary school?",
    "What is your father’s middle name?",
    "What is your favorite color?",
    "What was your childhood nickname?",
    "What street did you grow up on?",
    "What was the name of your first teacher?",
    "What is the name of your best friend from childhood?",
    "What was your dream job as a child?",
    "What is your favorite movie?",
    "What is your favorite sport?",
    "What is the name of your first stuffed animal?",
    "Where did you go on your first vacation?",
    "What is your favorite holiday destination?",
    "What is your favorite restaurant?"
]

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT,
        security_question TEXT,
        security_answer TEXT,
        last_login TEXT
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS activity (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        filename TEXT,
        file_type TEXT,
        model TEXT,
        date TEXT
    )''')
    conn.commit()
    conn.close()

def get_user(username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=?", (username,))
    user = c.fetchone()
    conn.close()
    return user

def create_user(username, password, question, answer):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO users (username,password,security_question,security_answer,last_login) VALUES (?,?,?,?,?)",
        (username, password, question, answer, 'Never')
    )
    conn.commit()
    conn.close()

def update_password(username, new_password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE users SET password=? WHERE username=?", (new_password, username))
    conn.commit()
    conn.close()

def update_last_login(username):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE users SET last_login=? WHERE username=?", (now, username))
    conn.commit()
    conn.close()

def log_activity(username, filename, file_type, model):
    date = datetime.datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO activity (username,filename,file_type,model,date) VALUES (?,?,?,?,?)",
        (username, filename, file_type, model, date)
    )
    conn.commit()
    conn.close()

def get_activity(username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM activity WHERE username=? ORDER BY id DESC", (username,))
    rows = c.fetchall()
    conn.close()
    return rows

# ---------------- Thread Target Function (MUST BE OUTSIDE ROUTE) ----------------
def run_tracking(job_key, video_path, original_name, model_id, sel_boxes, sel_labels, tracking_output_path, username, app_ctx):
    
    # Activate the application context inside the thread
    with app_ctx:
        callback = lambda curr, total: tracking_progress.update({
            job_key: {
                "current": curr,
                "total": total,
                "progress": int((curr / total) * 100) if total > 0 else 0
            }
        })

        try:
            tracking_func = MODEL_MAP.get(model_id)
            if not tracking_func:
                raise ValueError(f"Unknown model ID received: {model_id}")
                
            tracking_func(
                video_path,
                output_path=tracking_output_path,
                selected_boxes=sel_boxes,
                selected_labels=sel_labels,
                progress_callback=callback
            )
            
            # SUCCESS PATH
            log_activity(username, original_name, "video", model_id)
            tracking_progress[job_key]["progress"] = 100
            
        except Exception as e:
            # ERROR PATH
            print(f"Tracking error for job {job_key}: {e}")
            traceback.print_exc()
            if job_key in tracking_progress:
                tracking_progress[job_key]["progress"] = -1 # Signal error

        finally:
            # === CRITICAL FIX: THREAD-SAFE CLEANUP ===
            # Wait briefly to ensure the progress stream has time to fetch the final 100/-1 status.
            time.sleep(5) 
            # Safely remove the key after everything else is complete
            tracking_progress.pop(job_key, None) 
            # ========================================

# ---------------- Routes ----------------
@app.route("/")
def home():
    return redirect(url_for("auth"))

@app.route("/auth", methods=["GET", "POST"])
def auth():
    tab = request.args.get("tab", "login")
    if request.method == "POST":
        action = request.form.get("action")
        if action == "register":
            username = request.form.get("username")
            password = request.form.get("password")
            confirm = request.form.get("confirm_password")
            question = request.form.get("question")
            answer = request.form.get("answer")
            if password != confirm:
                flash("Passwords do not match!", "danger")
                return redirect(url_for("auth", tab="register"))
            if get_user(username):
                flash("Username exists!", "danger")
                return redirect(url_for("auth", tab="register"))
            create_user(username, password, question, answer)
            flash("Registered successfully!", "success")
            return redirect(url_for("auth", tab="login"))
        elif action == "login":
            username = request.form.get("username")
            password = request.form.get("password")
            user = get_user(username)
            if user and user[2] == password:
                session["user"] = username
                update_last_login(username)
                return redirect(url_for("dashboard"))
            flash("Invalid username or password!", "danger")
    return render_template("auth.html", questions=SECURITY_QUESTIONS, active_tab=tab)

@app.route("/forgot", methods=["GET", "POST"])
def forgot():
    if request.method == "POST":
        username = request.form.get("username")
        question = request.form.get("question")
        answer = request.form.get("answer")
        user = get_user(username)
        if user and user[3] == question and user[4] == answer:
            session["reset_user"] = username
            return redirect(url_for("reset_password"))
        flash("Invalid username or security answer!", "danger")
    return render_template("forgot.html", questions=SECURITY_QUESTIONS)

@app.route("/reset_password", methods=["GET", "POST"])
def reset_password():
    if "reset_user" not in session:
        return redirect(url_for("forgot"))
    if request.method == "POST":
        new_pass = request.form.get("new_password")
        confirm = request.form.get("confirm_new_password")
        if new_pass != confirm:
            flash("Passwords do not match!", "danger")
            return redirect(url_for("reset_password"))
        update_password(session["reset_user"], new_pass)
        flash("Password updated! Please login.", "success")
        session.pop("reset_user")
        return redirect(url_for("auth"))
    return render_template("reset_password.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out successfully", "success")
    return redirect(url_for("auth"))

@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "user" not in session:
        return redirect(url_for("auth"))
    username = session["user"]
    user = get_user(username)
    
    if request.method == "POST":
        upload_type = request.form.get("upload_type")
        operation = request.form.get("operation")
        model_id = request.form.get("model") # Use model_id for clarity
        prompt = request.form.get("prompt") if operation == "find" else None
        frame_choice = request.form.get("frame_choice", "first")
        file = request.files.get("file")
        if not file:
            return jsonify({"ok": False, "message": "No file uploaded."}), 400

        filename = secure_filename(file.filename)
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
        saved_name = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
        file.save(filepath)

        try:
            if upload_type == "image":
                detection_output_path = get_detection_output_path(filename, prompt)
                output_file, obj_count, boxes = detect_image(filepath, prompt=prompt, output_path=detection_output_path)
                model_used = f"Find: {prompt}" if prompt else "YOLO11x (all)"
                input_url = None
                output_url = url_for("output_file", filename=Path(output_file).name, directory="image_outputs")
            else:
                # Video Preview
                output_file_temp, obj_count, boxes = detect_frame_for_preview(filepath, choice=frame_choice, conf=0.1)
                
                # Use the original filename to generate the final preview name
                preview_output_path = get_preview_output_path(filename, frame_choice)
                
                # Move/Rename the temporary output file to the final preview location
                if os.path.exists(preview_output_path):
                    os.remove(preview_output_path)
                os.rename(output_file_temp, preview_output_path)
                
                model_used = "YOLO11x Preview"
                input_url = url_for("uploaded_file", filename=saved_name)
                output_url = url_for("output_file", filename=Path(preview_output_path).name, directory="previews")
        
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({"ok": False, "message": f"Processing failed: {str(e)}"}), 500

        log_activity(username, filename, upload_type, model_used)

        return jsonify({
            "ok": True,
            "input": input_url,
            "output": output_url,
            "saved_name": saved_name,
            "original_name": filename,
            "object_count": obj_count,
            "boxes": boxes,
            "model_ids": list(MODEL_MAP.keys()) # Provide available models to the frontend
        })

    activities = get_activity(username)
    # Provide available models to the dashboard template
    return render_template(
        "dashboard.html", 
        username=username, 
        last_login=user[5], 
        history=activities, 
        question=user[3],
        model_names=list(MODEL_MAP.keys())
    )

@app.route("/start_tracking", methods=["POST"])
def start_tracking():
    if "user" not in session:
        return jsonify({"ok": False, "message": "Not authenticated"}), 401

    data = request.get_json()
    saved_name = data.get("saved_name")
    original_name = data.get("original_name")
    model_id = data.get("model", "yolo11n_deepsort") # Use the model ID string
    sel_boxes = data.get("selected_boxes", [])
    sel_labels = data.get("selected_labels", [])

    # Capture the username BEFORE the session context dies
    username = session["user"]
    
    # Create the application context object to pass to the thread
    app_ctx = app.app_context()

    # Safe path resolution for OpenCV on Windows
    video_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
    video_path = str(Path(video_path).resolve()) 
    if not os.path.exists(video_path):
        return jsonify({"ok": False, "message": "Video not found"}), 404

    # Use model_id in the output path generation
    tracking_output_path = get_tracking_output_path(original_name, sel_labels, model_id) 
    job_key = f"{saved_name}_{int(datetime.datetime.now().timestamp())}"

    # Verify video readability before starting the thread
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    # Check if the video failed to open
    if total_frames <= 0:
        return jsonify({"ok": False, "message": "Failed to read video frames. Check file format/codecs."}), 500


    tracking_progress[job_key] = {"current": 0, "total": total_frames, "progress": 0}

    # Start the tracking thread
    threading.Thread(
        target=run_tracking,
        args=(job_key, video_path, original_name, model_id, sel_boxes, sel_labels, tracking_output_path, username, app_ctx),
        daemon=True
    ).start()
    
    return jsonify({"ok": True, "progress_key": job_key})

@app.route("/profile", methods=["POST"])
def profile():
    if "user" not in session:
        return redirect(url_for("auth"))
    username = session["user"]
    user = get_user(username)
    current = request.form.get("current_password")
    new_pass = request.form.get("new_password")
    confirm = request.form.get("confirm_new_password")
    question = request.form.get("question")
    answer = request.form.get("answer")
    if current != user[2]:
        flash("Current password incorrect", "danger")
    elif new_pass != confirm:
        flash("New passwords do not match", "danger")
    else:
        update_password(username, new_pass)
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("UPDATE users SET security_question=?, security_answer=? WHERE username=?", (question, answer, username))
        conn.commit()
        conn.close()
        flash("Profile updated successfully", "success")
    return redirect(url_for("dashboard"))

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route("/outputs/<directory>/<filename>")
def output_file(directory, filename):
    if directory not in ["image_outputs", "previews", "tracked_outputs"]:
        return "Invalid output directory", 404
    return send_from_directory(BASE_OUTPUT_DIR / directory, filename)

if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)