# app.py (Updated version with ArcFace embeddings)
from flask import Flask, render_template, request, jsonify, Response
import cv2
import numpy as np
import joblib  # For loading SVR model
import insightface  # For ArcFace embeddings
import base64
import io
from PIL import Image
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for models
model_arcface = None
model_glintr = None
svr_model = None

def load_arcface_model():
    """Load and initialize ArcFace model"""
    model = insightface.app.FaceAnalysis()
    # Use GPU if available (ctx_id=0), otherwise use CPU (ctx_id=-1)
    model.prepare(ctx_id=-1, det_size=(640, 640))
    return model

def load_glintr_model():
    """Load and initialize Glintr model"""
    try:
        model = insightface.app.FaceAnalysis(name='antelopev2/antelopev2', providers=['CPUExecutionProvider'])
    except Exception as e:
        model = insightface.app.FaceAnalysis(name='antelopev2', providers=['CPUExecutionProvider'])
    model.prepare(ctx_id=0, det_size=(224, 224))
    return model

def load_bmi_model():
    """Load BMI prediction model (SVR)"""
    global svr_model
    if svr_model is None:
        try:
            # Adjust path to your SVR model file
            # svr_model = joblib.load('models/best_svr_model.joblib')
            svr_model = joblib.load('models/best_svr_glintr100.joblib')
        except Exception as e:
            print(f"Error loading SVR model: {str(e)}")
            raise
    return svr_model

def get_arcface_embedding(img):
    """Get ArcFace embedding from an image"""
    global model_arcface
    
    # Ensure ArcFace model is loaded
    if model_arcface is None:
        model_arcface = load_arcface_model()
    
    # Make sure image is in RGB format
    if len(img.shape) == 2:  # Grayscale
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:  # RGBA
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    elif img.shape[2] == 3 and img.dtype == np.uint8:
        # Check if image is in BGR format (OpenCV default)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Get face embeddings
    faces = model_arcface.get(img)
    
    if faces:
        return faces[0].embedding  # Take first detected face
    else:
        return None
    
def get_glintr_embedding(img):
    """Get Glintr embedding from an image"""
    global model_glintr
    
    # Ensure ArcFace model is loaded
    if model_glintr is None:
        model_glintr = load_glintr_model()
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = model_glintr.get(img)
    
    if faces:
        return faces[0].embedding  # Take first detected face
    else:
        return None

def get_bmi_status(bmi):
    """Get BMI status based on value"""
    if bmi < 18.5:
        return 'Underweight'
    elif 18.5 <= bmi < 25:
        return 'Normal weight'
    elif 25 <= bmi < 30:
        return 'Overweight'
    else:
        return 'Obese'

# Initialize models at application startup
with app.app_context():
    try:
        model_arcface = load_arcface_model()
        model_glintr = load_glintr_model()
        svr_model = load_bmi_model()
        print("Models initialized successfully")
    except Exception as e:
        print(f"Error initializing models: {str(e)}")

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file:
        # Save the file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        try:
            # Read image with OpenCV
            img = cv2.imread(filepath)
            
            # Get ArcFace embedding
            # embedding = get_arcface_embedding(img)
            embedding = get_glintr_embedding(img)
            
            if embedding is None:
                # Delete the uploaded file
                os.remove(filepath)
                return jsonify({'error': 'No face detected in the image'}), 400
            
            # Reshape embedding for prediction (SVR expects 2D array)
            embedding = np.array(embedding).reshape(1, -1)
            
            # Load SVR model and predict
            model = load_bmi_model()
            bmi_prediction = model.predict(embedding)[0]
            
            # Delete the uploaded file
            os.remove(filepath)
            
            return jsonify({
                'bmi': float(bmi_prediction),
                'status': get_bmi_status(bmi_prediction)
            })
        except Exception as e:
            # Make sure to clean up
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500

@app.route('/webcam_predict', methods=['POST'])
def webcam_predict():
    """Handle webcam image and prediction using ArcFace embeddings"""
    try:
        image_data = request.json['image']
        
        # Decode base64 image
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        # Convert to OpenCV format
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Get ArcFace embedding
        # embedding = get_arcface_embedding(img)
        embedding = get_glintr_embedding(img)
        
        if embedding is None:
            return jsonify({'error': 'No face detected in the image'}), 400
        
        # Reshape embedding for prediction (SVR expects 2D array)
        embedding = np.array(embedding).reshape(1, -1)
        
        # Load SVR model and predict
        model = load_bmi_model()
        bmi_prediction = model.predict(embedding)[0]
        
        return jsonify({
            'bmi': float(bmi_prediction),
            'status': get_bmi_status(bmi_prediction)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)