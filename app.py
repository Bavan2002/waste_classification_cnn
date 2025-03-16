"""
Flask web application for waste classification.
Upload waste images to get classification and disposal recommendations.
"""

import os
import json
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify
import tensorflow as tf

# Suppress TensorFlow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel("ERROR")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024 # 16MB max file size

# Global variables
model = None
class_names = None

# Waste disposal recommendations
DISPOSAL_INFO = {
 "Cardboard": {
 "bin": "Recycling Bin",
 "icon": "",
 "color": "#8B4513",
 "tips": "Flatten boxes, remove tape and labels, keep dry",
 },
 "Glass": {
 "bin": "Recycling Bin",
 "icon": "",
 "color": "#87CEEB",
 "tips": "Rinse containers, remove caps, separate by color if required",
 },
 "Metal": {
 "bin": "Recycling Bin",
 "icon": "",
 "color": "#C0C0C0",
 "tips": "Rinse cans, crush to save space, check for recycling symbols",
 },
 "Paper": {
 "bin": "Recycling Bin",
 "icon": "",
 "color": "#FFD700",
 "tips": "Remove plastic windows, staples, keep clean and dry",
 },
 "Plastic": {
 "bin": "Recycling Bin",
 "icon": "",
 "color": "#FF6B6B",
 "tips": "Check recycling number, rinse containers, remove caps",
 },
 "Food Organics": {
 "bin": "Compost Bin",
 "icon": "",
 "color": "#228B22",
 "tips": "Suitable for composting, avoid meat and dairy",
 },
 "Vegetation": {
 "bin": "Green Waste Bin",
 "icon": "",
 "color": "#00AA00",
 "tips": "Garden waste, leaves, grass clippings, small branches",
 },
 "Textile Trash": {
 "bin": "Donation/Landfill",
 "icon": "",
 "color": "#9370DB",
 "tips": "Donate if usable, otherwise landfill, check textile recycling programs",
 },
 "Miscellaneous Trash": {
 "bin": "Landfill",
 "icon": "",
 "color": "#696969",
 "tips": "General waste, non-recyclable materials",
 },
}


def load_model_and_classes():
 """Load model and class names at startup."""
 global model, class_names

 if model is None:
 model_path = "models/mobilenet_waste_classifier.h5"

 if not os.path.exists(model_path):
 raise FileNotFoundError(f"Model not found: {model_path}")

 print(f"Loading model from: {model_path}")
 model = tf.keras.models.load_model(model_path)
 print("Model loaded successfully!")

 if class_names is None:
 class_path = "models/class_names.json"

 if os.path.exists(class_path):
 with open(class_path, "r") as f:
 class_names = json.load(f)
 else:
 # Default class names
 class_names = [
 "Cardboard",
 "Food Organics",
 "Glass",
 "Metal",
 "Miscellaneous Trash",
 "Paper",
 "Plastic",
 "Textile Trash",
 "Vegetation",
 ]

 print(f"Classes loaded: {class_names}")


def preprocess_image(image, target_size=(224, 224)):
 """Preprocess image for model input."""
 img = image.convert("RGB").resize(target_size)
 img_array = np.array(img) / 255.0
 img_array = np.expand_dims(img_array, axis=0)
 return img_array


@app.route("/")
def index():
 """Main page."""
 return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
 """Handle prediction requests."""
 try:
 # Validate file
 if "file" not in request.files:
 return jsonify({"error": "No file provided"}), 400

 file = request.files["file"]
 if file.filename == "":
 return jsonify({"error": "No file selected"}), 400

 # Validate extension
 ext = file.filename.rsplit(".", 1)[1].lower() if "." in file.filename else ""
 if ext not in ["jpg", "jpeg", "png", "bmp"]:
 return jsonify({"error": "Invalid file format. Use JPG, PNG, or BMP"}), 400

 # Load model if needed
 load_model_and_classes()

 # Process image
 img = Image.open(file.stream)
 img_array = preprocess_image(img)

 # Get predictions
 predictions = model.predict(img_array, verbose=0)[0]
 predicted_idx = np.argmax(predictions)
 confidence = float(predictions[predicted_idx])
 predicted_class = class_names[predicted_idx]

 # Get disposal info
 disposal = DISPOSAL_INFO.get(
 predicted_class,
 {
 "bin": "Unknown",
 "icon": "❓",
 "color": "#999999",
 "tips": "Please consult local waste management guidelines",
 },
 )

 # Prepare detailed results
 all_predictions = [
 {
 "class": class_names[i],
 "confidence": round(float(predictions[i]) * 100, 2),
 "icon": DISPOSAL_INFO.get(class_names[i], {}).get("icon", "❓"),
 }
 for i in range(len(class_names))
 ]
 all_predictions.sort(key=lambda x: x["confidence"], reverse=True)

 results = {
 "class": predicted_class,
 "confidence": confidence,
 "confidence_percent": round(confidence * 100, 2),
 "disposal_bin": disposal["bin"],
 "icon": disposal["icon"],
 "color": disposal["color"],
 "tips": disposal["tips"],
 "all_predictions": all_predictions,
 }

 return jsonify(results)

 except Exception as e:
 return jsonify({"error": f"Prediction error: {str(e)}"}), 500


@app.route("/info")
def info():
 """Get disposal information for all classes."""
 load_model_and_classes()

 info_list = []
 for class_name in class_names:
 disposal = DISPOSAL_INFO.get(class_name, {})
 info_list.append(
 {
 "class": class_name,
 "bin": disposal.get("bin", "Unknown"),
 "icon": disposal.get("icon", "❓"),
 "color": disposal.get("color", "#999999"),
 "tips": disposal.get("tips", "Consult local guidelines"),
 }
 )

 return jsonify(info_list)


if __name__ == "__main__":
 print("\n" + "=" * 70)
 print(" Waste Classification System")
 print("=" * 70)
 print(f"Server: http://localhost:5000")
 print("=" * 70 + "\n")

 app.run(debug=True, host="0.0.0.0", port=5000)
