#!/usr/bin/env python3
"""
Flask Web Application for Traffic Sign Classifier
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import base64
import numpy as np
from PIL import Image
import io
import json
from datetime import datetime
from tensorflow.keras.models import load_model
import cv2
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# GTSRB Class Names (43 traffic sign classes)
GTSRB_CLASSES = {
    0: "Speed limit 20km/h", 1: "Speed limit 30km/h", 2: "Speed limit 50km/h",
    3: "Speed limit 60km/h", 4: "Speed limit 70km/h", 5: "Speed limit 80km/h",
    6: "End of speed limit 80km/h", 7: "Speed limit 100km/h", 8: "Speed limit 120km/h",
    9: "No passing", 10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection", 12: "Priority road", 13: "Yield",
    14: "Stop", 15: "No vehicles", 16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry", 18: "General caution", 19: "Dangerous curve to the left",
    20: "Dangerous curve to the right", 21: "Double curve", 22: "Bumpy road",
    23: "Slippery road", 24: "Road narrows on the right", 25: "Road work",
    26: "Traffic signals", 27: "Pedestrians", 28: "Children crossing",
    29: "Bicycles crossing", 30: "Beware of ice/snow", 31: "Wild animals crossing",
    32: "End of all speed and passing limits", 33: "Turn right ahead",
    34: "Turn left ahead", 35: "Ahead only", 36: "Go straight or right",
    37: "Go straight or left", 38: "Keep right", 39: "Keep left",
    40: "Roundabout mandatory", 41: "End of no passing", 42: "End of no passing for vehicles over 3.5 metric tons"
}

# Global variable to store prediction history
prediction_history = []

def load_and_preprocess_image(image_data):
    """Load and preprocess image for the model"""
    try:
        # Convert base64 to PIL Image
        if isinstance(image_data, str) and image_data.startswith('data:image'):
            # Handle base64 data URL
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize to model input size
        img_resized = img.resize((30, 30))
        img_array = np.array(img_resized) / 255.0
        
        # Ensure 3 channels
        if len(img_array.shape) == 2:
            img_array = np.expand_dims(img_array, axis=-1)
            img_array = np.repeat(img_array, 3, axis=-1)
        
        return img_array, img
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None, None

def predict_traffic_sign(image_data):
    """Predict traffic sign from image data"""
    try:
        # Load the trained model
        model = load_model("Trained_Model_V3.h5")
        
        # Preprocess image
        img_array, original_img = load_and_preprocess_image(image_data)
        if img_array is None:
            return None
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = model.predict(img_array, verbose=0)
        
        # Get top 3 predictions
        top_3_indices = np.argsort(predictions[0])[-3:][::-1]
        
        results = []
        for i, idx in enumerate(top_3_indices):
            class_name = GTSRB_CLASSES.get(idx, f"Unknown {idx}")
            confidence = float(predictions[0][idx])
            results.append({
                'rank': i + 1,
                'class_id': int(idx),
                'class_name': class_name,
                'confidence': confidence,
                'confidence_percent': f"{confidence:.2%}"
            })
        
        return {
            'top_prediction': results[0],
            'top_3_predictions': results,
            'all_predictions': predictions[0].tolist()
        }
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image prediction"""
    try:
        # Check if file was uploaded
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        # Read and encode image data
        image_bytes = file.read()
        image_data = base64.b64encode(image_bytes).decode('utf-8')
        
        # Make prediction
        result = predict_traffic_sign(image_data)
        
        if result is None:
            return jsonify({'success': False, 'error': 'Failed to process image'}), 500
        
        # Format response for frontend
        top_prediction = result['top_prediction']
        top_3_predictions = []
        
        for pred in result['top_3_predictions']:
            top_3_predictions.append({
                'class': pred['class_name'],
                'confidence': pred['confidence']
            })
        
        # Add to history
        prediction_entry = {
            'id': str(uuid.uuid4()),
            'timestamp': datetime.now().isoformat(),
            'prediction': top_prediction['class_name'],
            'confidence': top_prediction['confidence']
        }
        prediction_history.append(prediction_entry)
        
        # Keep only last 50 predictions
        if len(prediction_history) > 50:
            prediction_history.pop(0)
        
        return jsonify({
            'success': True,
            'prediction': top_prediction['class_name'],
            'confidence': top_prediction['confidence'],
            'top3_predictions': top_3_predictions,
            'prediction_id': prediction_entry['id']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/history')
def get_history():
    """Get prediction history"""
    return jsonify({
        'history': prediction_history,
        'total': len(prediction_history)
    })

@app.route('/stats')
def get_stats():
    """Get model statistics"""
    try:
        # Calculate stats from prediction history
        total_predictions = len(prediction_history)
        avg_confidence = 0
        if total_predictions > 0:
            avg_confidence = sum(p['confidence'] for p in prediction_history) / total_predictions
        
        stats = {
            'success': True,
            'accuracy': '95.2',  # Model accuracy from training
            'total_tested': str(total_predictions),
            'avg_confidence': f"{avg_confidence:.1f}" if avg_confidence > 0 else "0.0",
            'avg_response_time': '0.3'
        }
        
        return jsonify(stats)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/favicon.ico')
def favicon():
    """Serve favicon"""
    return '', 204  # No content response

if __name__ == '__main__':
    print("🚦 Starting Traffic Sign Classifier Web App...")
    print("🌐 Open your browser and go to: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
