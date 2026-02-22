from flask import Flask, render_template, Response, request, redirect, url_for
import cv2
import face_recognition
import os
import pickle
import pandas as pd
from datetime import datetime

app = Flask(__name__)

DATASET_DIR = "dataset"
ENCODING_FILE = "encodings.pickle"
ATTENDANCE_FILE = "attendance.csv"

camera = cv2.VideoCapture(0)

def load_encodings():
    if os.path.exists(ENCODING_FILE):
        with open(ENCODING_FILE, "rb") as f:
            return pickle.load(f)
    return {"encodings": [], "names": []}

def save_encodings(encodings, names):
    data = {"encodings": encodings, "names": names}
    with open(ENCODING_FILE, "wb") as f:
        pickle.dump(data, f)

def encode_faces():
    known_encodings = []
    known_names = []

    for person in os.listdir(DATASET_DIR):
        person_path = os.path.join(DATASET_DIR, person)
        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)

            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(person)

    save_encodings(known_encodings, known_names)

def mark_attendance(name):
    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=["Name", "Time", "Date"])
        df.to_csv(ATTENDANCE_FILE, index=False)

    df = pd.read_csv(ATTENDANCE_FILE)

    today = datetime.now().strftime("%Y-%m-%d")
    if not ((df["Name"] == name) & (df["Date"] == today)).any():
        now = datetime.now().strftime("%H:%M:%S")
        new_row = pd.DataFrame([[name, now, today]],
                               columns=["Name", "Time", "Date"])
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)

def gen_frames():
    data = load_encodings()
    known_encodings = data["encodings"]
    known_names = data["names"]

    while True:
        success, frame = camera.read()
        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, faces)

        for encode, face_loc in zip(encodings, faces):
            matches = face_recognition.compare_faces(known_encodings, encode)
            name = "Unknown"

            if True in matches:
                match_index = matches.index(True)
                name = known_names[match_index]
                mark_attendance(name)

            top, right, bottom, left = face_loc
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/attendance')
def attendance():
    return render_template('attendance.html')

@app.route('/video')
def video():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        person_dir = os.path.join(DATASET_DIR, name)

        if not os.path.exists(person_dir):
            os.makedirs(person_dir)

        ret, frame = camera.read()
        if ret:
            count = len(os.listdir(person_dir))
            img_path = f"{person_dir}/{count+1}.jpg"
            cv2.imwrite(img_path, frame)
            encode_faces()

        return redirect(url_for('home'))

    return render_template('register.html')

@app.route('/dashboard')
def dashboard():
    if os.path.exists(ATTENDANCE_FILE):
        df = pd.read_csv(ATTENDANCE_FILE)
        records = df.to_dict(orient='records')
    else:
        records = []
    return render_template('dashboard.html', records=records)

if __name__ == '__main__':
    app.run(debug=True)