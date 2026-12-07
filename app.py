from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename
from image_utils import prepare_image, ALLOWED_EXTENSIONS
from model_handler import predict

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MAX_BYTES = 8 * 1024 * 1024
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

@app.get("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")

@app.post("/predict")
def predict_image():
    if "image" not in request.files:
        return jsonify(error="Please choose an image first."), 400
    uploaded = request.files["image"]
    if not uploaded.filename:
        return jsonify(error="Please choose an image first."), 400
    filename = secure_filename(uploaded.filename)
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify(error="Unsupported file type. Upload a JPG or PNG image."), 415
    try:
        image_array = prepare_image(uploaded.stream)
        results = predict(image_array, top=5)
        return jsonify(predictions=results, model="MobileNetV2 (ImageNet)")
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the server log and try again."), 500

@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Image is too large. Maximum upload size is 8 MB."), 413

if __name__ == "__main__":
    # Run from this file's folder; debug mode is for local development only.
    app.run(host="127.0.0.1", port=5000, debug=True)
