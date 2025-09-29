from flask import Flask, render_template, request, redirect, url_for, jsonify, session
import cv2, pickle, numpy as np, os, pandas as pd, time
from datetime import datetime
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)
app.secret_key = "supersecretkey"  

ADMIN_PASSWORD = "1234"  
if not os.path.exists("data"):
    os.makedirs("data")
if not os.path.exists("Attendance"):
    os.makedirs("Attendance")

def load_model():
    """Load trained faces and names if available"""
    if "names.pkl" in os.listdir("data/") and "faces_data.pkl" in os.listdir("data/"):
        with open("data/names.pkl", "rb") as f:
            names = pickle.load(f)
        with open("data/faces_data.pkl", "rb") as f:
            faces = pickle.load(f)
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(faces, names)
        return knn, names, faces
    return None, [], []


def mark_attendance(name):
    """Mark attendance in CSV file"""
    ts = time.time()
    date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
    timestamp = datetime.fromtimestamp(ts).strftime("%H:%M-%S")
    file_path = f"Attendance/Attendance_{date}.csv"

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
    else:
        df = pd.DataFrame(columns=["NAME", "TIME"])

    df.loc[len(df)] = [name, timestamp]
    df.to_csv(file_path, index=False)



@app.route("/")
def home():
    return render_template("index.html")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        password = request.form.get("password")
        if password == ADMIN_PASSWORD:
            session["admin_logged_in"] = True
            return redirect(url_for("admin_panel"))
        else:
            return render_template("admin_login.html", error="Invalid password")
    return render_template("admin_login.html")


@app.route("/admin/logout")
def admin_logout():
    session.pop("admin_logged_in", None)
    return redirect(url_for("home"))


@app.route("/admin")
def admin_panel():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    ts = time.time()
    date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
    file_path = f"Attendance/Attendance_{date}.csv"

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        data = df.to_dict(orient="records")
    else:
        data = []

    return render_template("admin.html", data=data, date=date)


@app.route("/admin/add_face", methods=["POST"])
def add_face():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))

    name = request.form.get("name")
    if not name:
        return jsonify({"status": "error", "message": "Name is required"})

    video = cv2.VideoCapture(0)
    facedetect = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces_data = []
    i = 0

    while True:
        ret, frame = video.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facedetect.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            crop_image = frame[y:y+h, x:x+w]
            resized_image = cv2.resize(crop_image, (50, 50))
            if len(faces_data) <= 100 and i % 10 == 0:
                faces_data.append(resized_image)
            i += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 1)

        cv2.imshow("Adding Face", frame)
        k = cv2.waitKey(1)
        if k == ord('q') or len(faces_data) == 100:
            break

    video.release()
    cv2.destroyAllWindows()

    faces_data = np.array(faces_data)
    faces_data = faces_data.reshape(faces_data.shape[0], -1)

    if "names.pkl" not in os.listdir("data/"):
        names = [name] * faces_data.shape[0]
        with open("data/names.pkl", "wb") as f:
            pickle.dump(names, f)
    else:
        with open("data/names.pkl", "rb") as f:
            names = pickle.load(f)
        names = names + [name] * faces_data.shape[0]
        with open("data/names.pkl", "wb") as f:
            pickle.dump(names, f)

    if "faces_data.pkl" not in os.listdir("data/"):
        with open("data/faces_data.pkl", "wb") as f:
            pickle.dump(faces_data, f)
    else:
        with open("data/faces_data.pkl", "rb") as f:
            faces = pickle.load(f)
        faces = np.append(faces, faces_data, axis=0)
        with open("data/faces_data.pkl", "wb") as f:
            pickle.dump(faces, f)

    return jsonify({"status": "success", "message": f"Face data for {name} added."})


@app.route("/user")
def user_panel():
    return render_template("user.html")


@app.route("/user/mark", methods=["GET"])
def mark():
    knn, names, faces = load_model()
    if knn is None:
        return jsonify({"status": "error", "message": "No training data found. Please ask admin to add faces first."})

    video = cv2.VideoCapture(0)
    facedetect = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    name_detected = None

    while True:
        ret, frame = video.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_rects = facedetect.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces_rects:
            crop_img = frame[y:y+h, x:x+w, :]
            resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
            output = knn.predict(resized_img)
            name_detected = str(output[0])

            cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 2)
            cv2.putText(frame, name_detected, (x, y-10),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Mark Attendance", frame)
        k = cv2.waitKey(1)
        if k == ord('o') and name_detected:
            mark_attendance(name_detected)
            video.release()
            cv2.destroyAllWindows()
            return jsonify({"status": "success", "message": f"Attendance marked for {name_detected}"})
        elif k == ord('q'):
            break

    video.release()
    cv2.destroyAllWindows()
    return jsonify({"status": "failed", "message": "No attendance marked."})


if __name__ == "__main__":
    app.run(debug=True)
