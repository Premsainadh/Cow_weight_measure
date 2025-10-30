import os
import io
import math
import requests
from flask import Flask, request, jsonify
from PIL import Image

app = Flask(__name__)

# === Function to Compress Image In-Memory ===
def compress_image_in_memory(image_path, max_size_mb=2):
    max_bytes = max_size_mb * 1024 * 1024
    original_size = os.path.getsize(image_path)

    if original_size <= max_bytes:
        return open(image_path, "rb")

    img = Image.open(image_path)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    quality = 95
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=True)

    while buffer.getbuffer().nbytes > max_bytes and quality > 10:
        quality -= 5
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality, optimize=True)

    buffer.seek(0)
    return buffer


# === Compute Cow Measurements ===
def compute_cow_measurements(pred, scale_factor=None):
    kps = {kp["class"]: (kp["x"], kp["y"]) for kp in pred["keypoints"]}

    def euclidean(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

    # Compute distances
    body_length = euclidean(kps["Shoulder1"], kps["Tail-base"])
    heart_girth_dia = euclidean(kps["Shoulder2"], kps["withers"])

    def ramanujan_girth(D1, D2):
        a = D1 / 2.0
        b = D2 / 2.0
        term = 3*(a + b) - ((3*a + b)*(a + 3*b))**0.5
        return math.pi * term

    heart_girth = ramanujan_girth(heart_girth_dia, 1.08 * heart_girth_dia)

    if scale_factor:
        body_length *= scale_factor
        heart_girth *= scale_factor

    # Offset adjustments
    heart_girth = heart_girth - 47.85
    body_length = body_length + 12.105

    weight = ((body_length) * (heart_girth ** 2)) / 660

    return {
        "heart_girth": heart_girth,
        "body_length": body_length,
        "weight": weight
    }


# === Run Roboflow Inference ===
def run_inference(image, api_key, model_id, scale_factor=None, fixed_size=(512, 512)):
    original_image = Image.open(image).convert("RGB")

    # Rewind the buffer for uploading
    image.seek(0)
    response = requests.post(
        f"https://detect.roboflow.com/{model_id}?api_key={api_key}&format=json",
        files={"file": ("image.jpg", image, "image/jpeg")}
    )
    result = response.json()

    if "predictions" not in result or len(result["predictions"]) == 0:
        return {"error": "No cow detected in image!"}

    pred = result["predictions"][0]

    bbox_x = pred["x"] - pred["width"] / 2
    bbox_y = pred["y"] - pred["height"] / 2
    bbox_w = pred["width"]
    bbox_h = pred["height"]

    bbox_x = max(0, bbox_x)
    bbox_y = max(0, bbox_y)
    bbox_w = min(original_image.width - bbox_x, bbox_w)
    bbox_h = min(original_image.height - bbox_y, bbox_h)

    crop = original_image.crop((bbox_x, bbox_y, bbox_x + bbox_w, bbox_y + bbox_h))
    crop_resized = crop.resize(fixed_size)

    scale_x = fixed_size[0] / bbox_w
    scale_y = fixed_size[1] / bbox_h

    adjusted_kps = []
    for kp in pred["keypoints"]:
        new_x = (kp["x"] - bbox_x) * scale_x
        new_y = (kp["y"] - bbox_y) * scale_y
        adjusted_kps.append({"class": kp["class"], "x": new_x, "y": new_y})

    pred["keypoints"] = adjusted_kps
    measures = compute_cow_measurements(pred, scale_factor)

    return measures


# === Flask API Routes ===
@app.route('/')
def home():
    return jsonify({"message": "Cow Measurement API is running!"})


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded!"}), 400

    # Get the uploaded image
    uploaded_image = request.files['image']

    # === Step 1: Save temporarily and compress ===
    temp_path = "temp_input_image.jpg"
    uploaded_image.save(temp_path)

    # Compress image before inference
    compressed_image_buffer = compress_image_in_memory(temp_path, max_size_mb=2)

    # === Step 2: Fetch environment variables ===
    api_key = os.getenv("ROBOFLOW_API_KEY")
    model_id = os.getenv("MODEL_ID")

    if not api_key or not model_id:
        return jsonify({"error": "API key or Model ID not set in environment!"}), 500

    # === Step 3: Run inference on the compressed image ===
    measures = run_inference(compressed_image_buffer, api_key, model_id, scale_factor=0.071)

    # Cleanup
    os.remove(temp_path)

    return jsonify({"measurements": measures})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)

