import os
import json
import threading
import base64
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from dataset import DatasetManager
from trainer import TrainingPipeline, RESULTS_DIR
from evaluator import evaluate_saved_model
from predictor import ImagePredictor

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

UPLOADS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads')
os.makedirs(UPLOADS_DIR, exist_ok=True)

# Global singletons
pipeline = TrainingPipeline()
predictor = ImagePredictor()

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/dataset', methods=['GET'])
def get_dataset():
    """Returns dataset summary, counts, and stratified split counts."""
    try:
        dm = DatasetManager()
        stats = dm.scan_dataset()
        train_data, val_data, test_data, split_info = dm.get_splits()
        return jsonify({
            'success': True,
            'stats': stats,
            'split_info': split_info
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def start_training():
    """Trigger model training asynchronously in a background thread."""
    if pipeline.status == "training":
        return jsonify({'success': False, 'error': 'Training is already in progress.'}), 400

    config = request.json or {}
    
    def train_worker():
        try:
            pipeline.train(config)
            # Re-evaluate saved model automatically on test set after training
            evaluate_saved_model()
            # Reload predictor model
            predictor._load_model()
        except Exception as e:
            print("Background training error:", e)

    thread = threading.Thread(target=train_worker)
    thread.daemon = True
    thread.start()

    return jsonify({'success': True, 'message': 'Model training started.'})

@app.route('/api/train/status', methods=['GET'])
def get_train_status():
    """Returns training progress, status, and live epoch metrics."""
    return jsonify({
        'success': True,
        'data': pipeline.get_status()
    })

@app.route('/api/evaluation', methods=['GET'])
def get_evaluation():
    """Fetch test-set evaluation results, confusion matrix, classification report, and training history."""
    try:
        eval_path = os.path.join(RESULTS_DIR, 'evaluation.json')
        history_path = os.path.join(RESULTS_DIR, 'training_history.json')
        split_path = os.path.join(RESULTS_DIR, 'split_info.json')

        # Load or generate test set evaluation
        if os.path.exists(eval_path):
            with open(eval_path, 'r') as f:
                eval_data = json.load(f)
        else:
            if os.path.exists(os.path.join(RESULTS_DIR, 'best_model.pth')):
                eval_data = evaluate_saved_model()
            else:
                eval_data = None

        # Load training history
        history_data = None
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history_data = json.load(f)

        # Load split info
        split_info = None
        if os.path.exists(split_path):
            with open(split_path, 'r') as f:
                split_info = json.load(f)

        return jsonify({
            'success': True,
            'model_exists': os.path.exists(os.path.join(RESULTS_DIR, 'best_model.pth')),
            'evaluation': eval_data,
            'training_history': history_data,
            'split_info': split_info
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict Bike or Car for an uploaded image file."""
    try:
        if 'image' not in request.files and 'image_base64' not in request.json:
            return jsonify({'success': False, 'error': 'No image file or base64 provided.'}), 400

        filename = "upload.jpg"
        save_path = None

        if 'image' in request.files:
            file = request.files['image']
            filename = file.filename or "upload.jpg"
            save_path = os.path.join(UPLOADS_DIR, filename)
            file.save(save_path)
            res = predictor.predict_image(save_path, filename=filename)
        else:
            b64_str = request.json['image_base64']
            if ',' in b64_str:
                b64_str = b64_str.split(',')[1]
            img_bytes = base64.b64decode(b64_str)
            filename = f"upload_{int(threading.get_ident())}.jpg"
            save_path = os.path.join(UPLOADS_DIR, filename)
            with open(save_path, 'wb') as f:
                f.write(img_bytes)
            res = predictor.predict_image(save_path, filename=filename)

        res['image_url'] = f"/uploads/{os.path.basename(save_path)}"
        return jsonify({'success': True, 'result': res})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/predict/history', methods=['GET'])
def get_prediction_history():
    """Retrieve recent prediction history."""
    try:
        history = predictor.get_history()
        return jsonify({'success': True, 'history': history})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
