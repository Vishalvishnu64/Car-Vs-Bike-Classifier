# Car vs. Bike Image Classification Web Application

A complete web application for classifying images of cars and bikes using Transfer Learning (PyTorch ResNet-18). Features dynamic dataset splitting, asynchronous model training with live epoch progress monitoring, comprehensive evaluation metrics (confusion matrix, ROC curves, classification report), and interactive single/batch image prediction.

## Features

- **Dynamic Dataset Splitting:** Stratified train/val/test split configuration.
- **Transfer Learning Pipeline:** Fine-tune pretrained ResNet-18 model with custom classification head and dropout.
- **Real-Time Progress Tracking:** Monitor training loss, accuracy, epoch progress, and early stopping.
- **Evaluation Dashboard:** View test accuracy, confusion matrix, precision/recall/F1-score, and saved model history.
- **Interactive Predictor:** Single image drag-and-drop or file upload with class probability visualization.
- **Flask REST API & Modern Frontend:** Responsive UI with dark mode styling and dynamic charts.

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Vishalvishnu64/Car-Vs-Bike-Classifier.git
   cd Car-Vs-Bike-Classifier
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python run.py
   ```

4. Open your browser and navigate to `http://127.0.0.1:5000`.

## Project Structure

```
├── app.py              # Flask server & REST API endpoints
├── run.py              # Application launcher & dependency verification
├── dataset.py          # Dataset loading, scanning, and stratified split manager
├── model.py            # Transfer Learning model architecture (ResNet-18)
├── trainer.py          # Asynchronous training loop, loss & metric tracking
├── evaluator.py        # Test evaluation, confusion matrix & metrics calculation
├── predictor.py        # Single image prediction pipeline
├── requirements.txt    # Python package dependencies
├── saved_results/      # Saved trained model weights and evaluation logs
└── static/             # Frontend UI assets (HTML, CSS, JS)
```
