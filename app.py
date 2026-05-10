from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import sqlite3, numpy as np, os, hashlib, traceback
from PIL import Image

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)
app.secret_key = "blood_secret_key"

# -------------------------------
# CONFIG
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "users.db")
MODEL_PATH = os.path.join(BASE_DIR, "models", "mobilenet_model.h5")

CLASS_NAMES = ["basophil", "erythroblast", "monocyte", "myeloblast", "seg_neutrophil"]
IMG_SIZE = 224

# -------------------------------
# DATABASE
# -------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            email TEXT UNIQUE,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

def hash_password(p):
    return hashlib.sha256(p.encode()).hexdigest()

# -------------------------------
# MODEL
# -------------------------------
model = None

def get_model():
    global model
    if model is None:
        from tensorflow import keras
        if not os.path.exists(MODEL_PATH):
            raise Exception(f"Model not found at {MODEL_PATH}")
        model = keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded")
    return model

# Load once
get_model()

# -------------------------------
# ROUTES (ALL CONNECTED)
# -------------------------------

@app.route("/")
def home():
    return render_template("index.html", user=session.get("user"))

@app.route("/about")
def about():
    return render_template("about.html", user=session.get("user"))

@app.route("/predict")
def predict_page():
    return render_template("predict.html", user=session.get("user"))

@app.route("/methodology")
def methodology():
    return render_template("methodology.html", user=session.get("user"))

# -------------------------------
# REGISTER (FIXED)
# -------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":
        data = request.get_json()

        username = data.get("username")
        email = data.get("email")
        password = hash_password(data.get("password"))

        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()

            c.execute(
                "INSERT INTO users (username,email,password) VALUES (?,?,?)",
                (username, email, password)
            )

            conn.commit()
            conn.close()

            return jsonify({"success": True})

        except sqlite3.IntegrityError:
            return jsonify({
                "success": False,
                "message": "Email already exists"
            })

    # 🔥 IMPORTANT: this fixes "Not Found"
    return render_template("register.html", user=session.get("user"))

# -------------------------------
# LOGIN
# -------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":
        data = request.get_json()

        email = data.get("email")
        password = hash_password(data.get("password"))

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()

        c.execute(
            "SELECT id, username FROM users WHERE email=? AND password=?",
            (email, password)
        )

        user = c.fetchone()
        conn.close()

        if user:
            session["user"] = {
                "id": user[0],
                "username": user[1]
            }
            return jsonify({"success": True})

        return jsonify({
            "success": False,
            "message": "Invalid credentials"
        })

    return render_template("login.html", user=session.get("user"))

# -------------------------------
# LOGOUT (FIXED)
# -------------------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

# -------------------------------
# PREDICT API
# -------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():

    if not session.get("user"):
        return jsonify({
            "success": False,
            "message": "Login required"
        }), 401

    try:
        file = request.files["file"]

        img = Image.open(file).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE))

        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        img_arr = preprocess_input(np.array(img).astype("float32"))
        img_arr = np.expand_dims(img_arr, axis=0)

        preds = get_model().predict(img_arr, verbose=0)[0]

        idx = int(np.argmax(preds))
        label = CLASS_NAMES[idx]
        confidence = float(preds[idx]) * 100

        return jsonify({
            "success": True,
            "label": label,
            "confidence": round(confidence, 2)
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    init_db()
    app.run(debug=True, use_reloader=False)