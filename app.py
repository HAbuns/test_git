from flask import Flask, render_template, request, jsonify
import os
import logging
import platform
import time
from pathlib import Path
import requests
from urllib.parse import urlparse

# Set environment variables
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from loader import load_model
from processor import process_image
from PIL import Image
import torch

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Upload config
UPLOAD_FOLDER = "static/uploads"
Path(UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

# Globals
tokenizer = None
model = None
device = None
device_info = {}

def initialize_model():
    global tokenizer, model, device, device_info
    try:
        logger.info("Initializing model...")
        tokenizer, model, device = load_model()
        device_info["device"] = str(device)
        device_info["torch_dtype"] = str(next(model.parameters()).dtype)
        logger.info(f"Model loaded on {device}")
        return True
    except Exception as e:
        logger.error(f"Model init failed: {e}")
        return False

def cleanup_old_files():
    try:
        now = time.time()
        for f in Path(UPLOAD_FOLDER).glob("*"):
            if f.is_file() and (now - f.stat().st_mtime) > 3600:
                f.unlink()
                logger.info(f"Deleted old file: {f}")
    except Exception as e:
        logger.warning(f"Cleanup failed: {e}")

@app.route("/", methods=["GET", "POST"])
def index():
    global tokenizer, model, device

    if request.method == "GET":
        cleanup_old_files()
        return render_template("index.html", device_info=device_info)

    try:
        if model is None:
            return jsonify({"error": "Model not loaded. Please restart app."}), 500

        # Check if it's file upload or URL
        image_url = request.form.get("image_url", "").strip()
        file = request.files.get("image")

        if not image_url and (not file or file.filename == ""):
            return jsonify({"error": "Please upload an image or provide an image URL."}), 400

        if image_url and file and file.filename:
            return jsonify({"error": "Please choose either file upload or URL, not both."}), 400

        if image_url:
            # Handle URL input
            try:
                # Validate URL
                parsed = urlparse(image_url)
                if not parsed.scheme or not parsed.netloc:
                    return jsonify({"error": "Invalid URL format."}), 400

                # Download image
                headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
                response = requests.get(image_url, headers=headers, timeout=10, stream=True)
                response.raise_for_status()

                # Check content type
                content_type = response.headers.get('content-type', '').lower()
                if not content_type.startswith('image/'):
                    return jsonify({"error": "URL does not point to an image."}), 400

                # Save downloaded image
                timestamp = int(time.time())
                ext = '.jpg'  # Default extension
                if 'png' in content_type: ext = '.png'
                elif 'gif' in content_type: ext = '.gif'
                elif 'webp' in content_type: ext = '.webp'
                
                filename = f"{timestamp}_url_image{ext}"
                save_path = Path(app.config["UPLOAD_FOLDER"]) / filename
                
                with open(save_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                image_path = f"/{save_path}"

            except requests.exceptions.RequestException as e:
                return jsonify({"error": f"Failed to download image: {str(e)}"}), 400
            except Exception as e:
                return jsonify({"error": f"Error processing URL: {str(e)}"}), 400

        else:
            # Handle file upload (existing code)
            ext = Path(file.filename).suffix.lower()
            if ext not in {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff"}:
                return jsonify({"error": "Unsupported file format."}), 400

            timestamp = int(time.time())
            filename = f"{timestamp}_{file.filename}"
            save_path = Path(app.config["UPLOAD_FOLDER"]) / filename
            file.save(save_path)
            image_path = f"/{save_path}"

        # Verify it's a real image
        try:
            with Image.open(save_path) as img:
                img.verify()
        except Exception:
            save_path.unlink(missing_ok=True)
            return jsonify({"error": "Invalid image file."}), 400

        # Preprocess
        pixel_values = process_image(str(save_path), device=device)

        # Prompt
        prompt = "<image>\nMô tả hình ảnh một cách chi tiết trả về dạng markdown."

        # Generation config
        generation_config = {
            "max_new_tokens": 512,
            "do_sample": False,
            "num_beams": 3,
            "repetition_penalty": 3.5,
            "temperature": 0.7,
            "top_p": 0.9,
            "length_penalty": 1.0
        }

        # Run model
        start = time.time()
        with torch.no_grad():
            caption = model.chat(tokenizer, pixel_values, prompt, generation_config)
        elapsed = time.time() - start

        logger.info(f"Caption done in {elapsed:.2f}s")

        return jsonify({
            "success": True,
            "caption": caption,
            "image_path": image_path,
            "processing_time": elapsed,
            "device_info": device_info
        })

    except torch.cuda.OutOfMemoryError:
        return jsonify({"error": "Out of memory. Try smaller image."}), 500

    except Exception as e:
        logger.error(f"Generation error: {e}")
        return jsonify({"error": "Failed to generate caption."}), 500

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "device": device_info.get("device", "unknown"),
        "torch_dtype": device_info.get("torch_dtype", "unknown"),
        "platform": platform.system()
    })

@app.route("/api/device-info")
def api_device_info():
    return jsonify(device_info)

@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large. Max 16MB."}), 413

@app.errorhandler(404)
def not_found(e):
    return render_template("index.html", error="Page not found"), 404

@app.errorhandler(500)
def internal_error(e):
    logger.error(f"500 error: {e}")
    return render_template("index.html", error="Internal server error"), 500

if __name__ == "__main__":
    print("="*60)
    print("🚀 AI Vision OCR Starting")
    print("="*60)
    print(f"Platform: {platform.system()} {platform.release()}")
    print(f"Python: {platform.python_version()}")

    if initialize_model():
        print("✅ Model initialized!")
        print(f"📱 Device: {device_info.get('device')}")
        print(f"🧠 Torch Dtype: {device_info.get('torch_dtype')}")
        print("="*60)
        print("🌐 Running server at http://localhost:5000")
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True, use_reloader=False)
    else:
        print("❌ Failed to initialize model.")
        exit(1)
