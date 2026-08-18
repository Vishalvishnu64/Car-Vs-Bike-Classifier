import os
import json
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

from dataset import DatasetManager
from model import get_data_transforms, CustomImageDataset, build_classifier_model

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved_results')
MODEL_PATH = os.path.join(RESULTS_DIR, 'best_model.pth')

def evaluate_saved_model():
    """
    Evaluates the saved model strictly on the unseen test set.
    Dynamically computes Accuracy, Precision, Recall, F1, Confusion Matrix, and Classification Report.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Saved model file 'best_model.pth' not found. Please train the model first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load saved model checkpoint
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint.get('class_names', ['Bike', 'Car'])
    config = checkpoint.get('config', {})
    
    img_size = int(config.get('img_size', 224))
    seed = int(config.get('random_seed', 42))
    train_ratio = float(config.get('train_ratio', 0.7))
    val_ratio = float(config.get('val_ratio', 0.15))
    test_ratio = float(config.get('test_ratio', 0.15))

    model = build_classifier_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Load dataset test split
    dm = DatasetManager()
    dm.scan_dataset()
    _, _, test_data, split_info = dm.get_splits(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=seed
    )

    _, eval_tf = get_data_transforms(img_size=img_size)
    test_ds = CustomImageDataset(test_data, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    y_true = []
    y_pred = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    # Dynamic metrics calculation using scikit-learn
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)

    # 2x2 Confusion Matrix calculation
    # Labels: 0 = Bike, 1 = Car
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_dict = {
        'labels': ['Bike', 'Car'],
        'matrix': cm.tolist(),  # [[Actual Bike Predict Bike, Actual Bike Predict Car], [Actual Car Predict Bike, Actual Car Predict Car]]
        'structure': {
            'actual_bike_pred_bike': int(cm[0][0]),
            'actual_bike_pred_car': int(cm[0][1]),
            'actual_car_pred_bike': int(cm[1][0]),
            'actual_car_pred_car': int(cm[1][1])
        }
    }

    # Classification Report
    clf_report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    evaluation_data = {
        'test_count': len(test_data),
        'metrics': {
            'accuracy': round(float(acc) * 100, 2),
            'precision': round(float(prec_macro) * 100, 2),
            'recall': round(float(rec_macro) * 100, 2),
            'f1_score': round(float(f1_macro) * 100, 2),
            'binary_precision': round(float(prec) * 100, 2),
            'binary_recall': round(float(rec) * 100, 2),
            'binary_f1': round(float(f1) * 100, 2)
        },
        'confusion_matrix': cm_dict,
        'classification_report': clf_report_dict,
        'class_names': class_names
    }

    # Save evaluation report to disk
    with open(os.path.join(RESULTS_DIR, 'evaluation.json'), 'w') as f:
        json.dump(evaluation_data, f, indent=2)

    return evaluation_data

if __name__ == '__main__':
    res = evaluate_saved_model()
    print("Evaluation Results:", json.dumps(res, indent=2))
