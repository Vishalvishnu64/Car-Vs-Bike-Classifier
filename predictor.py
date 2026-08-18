import os
import json
from datetime import datetime
import torch
from PIL import Image
from model import get_data_transforms, build_classifier_model

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved_results')
MODEL_PATH = os.path.join(RESULTS_DIR, 'best_model.pth')
HISTORY_PATH = os.path.join(RESULTS_DIR, 'prediction_history.json')

class ImagePredictor:
    def __init__(self):
        self.model = None
        self.class_names = ['Bike', 'Car']
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = 224
        self._load_model()

    def _load_model(self):
        if not os.path.exists(MODEL_PATH):
            return
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device)
            self.class_names = checkpoint.get('class_names', ['Bike', 'Car'])
            config = checkpoint.get('config', {})
            self.img_size = int(config.get('img_size', 224))

            self.model = build_classifier_model(num_classes=len(self.class_names), pretrained=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print("Warning: Could not load saved model:", e)
            self.model = None

    def predict_image(self, image_input, filename="uploaded_image.jpg"):
        """
        Run inference on an uploaded image.
        Returns prediction, confidence %, and probability for each class.
        """
        if self.model is None:
            self._load_model()
            if self.model is None:
                raise ValueError("Model is not trained yet. Please train the model first.")

        # Open and convert image safely
        try:
            if isinstance(image_input, str):
                pil_img = Image.open(image_input).convert('RGB')
            elif hasattr(image_input, 'read'):
                pil_img = Image.open(image_input).convert('RGB')
            elif isinstance(image_input, Image.Image):
                pil_img = image_input.convert('RGB')
            else:
                raise ValueError("Invalid image format.")
        except Exception as e:
            raise ValueError(f"Could not process image file: {str(e)}")

        # Transform image
        _, eval_tf = get_data_transforms(img_size=self.img_size)
        tensor_img = eval_tf(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor_img)
            probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

        pred_idx = int(probs.argmax())
        pred_label = self.class_names[pred_idx]
        confidence = float(probs[pred_idx]) * 100.0

        probabilities = {}
        for idx, cname in enumerate(self.class_names):
            probabilities[cname] = round(float(probs[idx]) * 100.0, 1)

        result = {
            'prediction': pred_label.upper(),
            'class_name': pred_label,
            'confidence': round(confidence, 1),
            'probabilities': probabilities,
            'filename': filename,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        self._add_to_history(result)
        return result

    def _add_to_history(self, record):
        history = self.get_history()
        # Keep latest 50 predictions
        history.insert(0, record)
        history = history[:50]
        try:
            with open(HISTORY_PATH, 'w') as f:
                json.dump(history, f, indent=2)
        except Exception as e:
            print("Error writing prediction history:", e)

    def get_history(self):
        if os.path.exists(HISTORY_PATH):
            try:
                with open(HISTORY_PATH, 'r') as f:
                    return json.load(f)
            except Exception:
                return []
        return []
