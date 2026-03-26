import os
import uuid
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
MODEL_PATH    = os.path.join(BASE_DIR, 'models', 'my_model.h5')
SAMPLE_FOLDER = os.path.join(BASE_DIR, 'sample MRI images')
ALLOWED_EXT   = {'jpg', 'jpeg', 'png', 'webp'}
IMG_SIZE      = (128, 128)          # adjust if your model expects something else
CLASS_NAMES   = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024   # 16 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Lazy-load model ───────────────────────────────────────────────────────────
_model = None

def get_model():
    global _model
    if _model is None:
        try:
            import tensorflow as tf
            _model = tf.keras.models.load_model(MODEL_PATH)
            print(f"[INFO] Model loaded from {MODEL_PATH}")
        except Exception as exc:
            print(f"[ERROR] Could not load model: {exc}")
            _model = None
    return _model

# ── Helpers ───────────────────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

def preprocess_image(path: str) -> np.ndarray:
    img = Image.open(path).convert('RGB')
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, H, W, 3)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

@app.route('/predict', methods=['POST'])
def predict():
    # ── 1. Validate request ──────────────────────────────────────────────────
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in request'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Only JPG, PNG and WebP are accepted.'}), 415

    # ── 2. Save to uploads/ ───────────────────────────────────────────────────
    ext       = file.filename.rsplit('.', 1)[1].lower()
    unique    = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(unique))
    file.save(save_path)

    # ── 3. Preprocess ─────────────────────────────────────────────────────────
    try:
        img_array = preprocess_image(save_path)
    except Exception as exc:
        return jsonify({'error': f'Image processing failed: {str(exc)}'}), 422

    # ── 4. Predict ────────────────────────────────────────────────────────────
    model = get_model()
    if model is None:
        # ── DEMO / fallback when model file is absent ────────────────────────
        import random
        idx        = random.randint(0, len(CLASS_NAMES) - 1)
        confidence = round(random.uniform(72, 99), 2)
        return jsonify({
            'prediction': CLASS_NAMES[idx],
            'confidence': f'{confidence}%',
            'note':       'Demo mode – model file not found'
        })

    try:
        preds      = model.predict(img_array)          # (1, num_classes)
        class_idx  = int(np.argmax(preds, axis=1)[0])
        confidence = float(np.max(preds)) * 100
        label      = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else f'Class {class_idx}'
    except Exception as exc:
        return jsonify({'error': f'Prediction failed: {str(exc)}'}), 500

    return jsonify({
        'prediction': label,
        'confidence': f'{confidence:.2f}%'
    })

@app.route('/samples', methods=['GET'])
def list_samples():
    """Return names of available sample MRI images."""
    samples = []
    if os.path.isdir(SAMPLE_FOLDER):
        for name in sorted(os.listdir(SAMPLE_FOLDER)):
            if allowed_file(name):
                samples.append(name)
    return jsonify({'samples': samples})

@app.route('/sample-image/<filename>')
def sample_image(filename):
    return send_from_directory(SAMPLE_FOLDER, secure_filename(filename))

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)
