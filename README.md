# 🧠 NeuroScan — Brain Tumor Detection & Classification

A full-stack web application for MRI-based brain tumor detection using a trained deep learning model.

---

## 📁 Project Structure

```
brain_tumor_detection/
├── app.py                   ← Flask backend (main entry point)
├── requirements.txt         ← Python dependencies
├── models/
│   └── my_model.h5          ← Trained Keras/TF model  ← place here
├── templates/
│   └── index.html           ← Frontend (HTML/CSS/JS)
├── uploads/                 ← Saved user-uploaded images (auto-created)
├── sample MRI images/       ← Demo images shown in the UI
└── venv/                    ← Python virtual environment
```

---

## 🚀 Quick Start

### 1. Place Your Model

Copy your trained model file into the `models/` directory:

```
models/my_model.h5
```

> If the model file is absent, the app runs in **demo mode** with random predictions so you can still test the UI.

---

### 2. Activate the Virtual Environment

```bash
# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (CMD)
venv\Scripts\activate.bat
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Run the App

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

---

## 🔌 API Reference

### `POST /predict`

Upload an MRI image for classification.

**Request:** `multipart/form-data` with field `file` (JPG / PNG / WebP)

**Response:**

```json
{
  "prediction": "Glioma",
  "confidence": "94.72%"
}
```

**Error Response:**

```json
{
  "error": "Invalid file type. Only JPG, PNG and WebP are accepted."
}
```

---

### `GET /samples`

Returns a list of sample MRI image filenames from `sample MRI images/`.

```json
{
  "samples": ["glioma_01.jpg", "no_tumor_02.png"]
}
```

---

### `GET /sample-image/<filename>`

Serves a sample image file.

---

## 🧪 Model Details

| Parameter     | Value                                     |
|---------------|-------------------------------------------|
| Input size    | 224 × 224 × 3  *(edit `IMG_SIZE` in app.py if different)* |
| Classes       | Glioma, Meningioma, No Tumor, Pituitary   |
| Framework     | TensorFlow / Keras `.h5` format           |
| Preprocessing | Resize → RGB → normalize to [0, 1]        |

To change the class order, edit `CLASS_NAMES` in `app.py`:

```python
CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
```

---

## ⚙️ Configuration (app.py)

```python
IMG_SIZE    = (224, 224)                        # match your model's input shape
CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']  # match training labels
MODEL_PATH  = os.path.join(BASE_DIR, 'models', 'my_model.h5')
```

---

## 🎨 Frontend Features

- Drag-and-drop + click-to-browse file upload
- Live image preview with filename badge
- Animated confidence score bar
- Color-coded tumor-type chips
- Sample MRI thumbnail grid (click to auto-load)
- Loading spinner during inference
- Error messages for invalid files or server issues
- Responsive layout (works on mobile)
- Demo-mode notice when model is missing

---

## 🛠 Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: tensorflow` | Run `pip install tensorflow` |
| `OSError: Unable to open file my_model.h5` | Ensure the file is at `models/my_model.h5` |
| CORS error in browser | The app includes `flask-cors` — ensure it's installed |
| Port 5000 in use | Change `app.run(port=5001)` in `app.py` |
| Slow first prediction | Model loads lazily on first request — normal |

---

## ⚠️ Disclaimer

This tool is for **academic and research purposes only**.  
It is **not** a certified medical device and should never replace professional medical diagnosis.

---

## 📄 License

MIT — free for personal and academic use.
