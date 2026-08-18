import os
import random
from PIL import Image
from sklearn.model_selection import train_test_split

VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff')

def is_valid_image(filepath):
    """Check if an image file exists, is non-empty, and can be opened/verified by PIL."""
    if not os.path.isfile(filepath) or os.path.getsize(filepath) == 0:
        return False
    if not filepath.lower().endswith(VALID_EXTENSIONS):
        return False
    try:
        with Image.open(filepath) as img:
            img.verify()
        return True
    except Exception:
        return False

class DatasetManager:
    def __init__(self, base_dir=None):
        self.base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))
        self.class_names = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        self.image_paths = []  # List of tuples: (image_path, label_idx)
        self.stats = {}

    def scan_dataset(self):
        """Detect classes and scan for valid images dynamically."""
        possible_classes = ['Bike', 'Car', 'bike', 'car', 'BIKE', 'CAR']
        found_classes = set()

        # Look for subdirectories matching Bike and Car
        for item in os.listdir(self.base_dir):
            full_path = os.path.join(self.base_dir, item)
            if os.path.isdir(full_path):
                norm_name = item.capitalize()  # Bike or Car
                if item in possible_classes or norm_name in ['Bike', 'Car']:
                    found_classes.add((item, norm_name))

        # Sort classes deterministically (e.g., Bike=0, Car=1)
        sorted_classes = sorted(list(found_classes), key=lambda x: x[1])
        
        self.class_names = [c[1] for c in sorted_classes]
        self.class_to_idx = {c[1]: i for i, c in enumerate(sorted_classes)}
        self.idx_to_class = {i: c[1] for i, c in enumerate(sorted_classes)}

        self.image_paths = []
        class_counts = {c[1]: 0 for c in sorted_classes}
        invalid_count = 0

        for folder_name, norm_name in sorted_classes:
            folder_path = os.path.join(self.base_dir, folder_name)
            for fname in os.listdir(folder_path):
                fpath = os.path.join(folder_path, fname)
                if is_valid_image(fpath):
                    self.image_paths.append((fpath, self.class_to_idx[norm_name]))
                    class_counts[norm_name] += 1
                else:
                    invalid_count += 1

        self.stats = {
            'total_images': len(self.image_paths),
            'class_counts': class_counts,
            'invalid_images': invalid_count,
            'classes': self.class_names
        }
        return self.stats

    def get_splits(self, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
        """
        Split the dataset reproducibly into train, validation, and test sets.
        Prevents data leakage by performing stratified split.
        """
        if not self.image_paths:
            self.scan_dataset()

        paths = [item[0] for item in self.image_paths]
        labels = [item[1] for item in self.image_paths]

        # First split into train and temp (val + test)
        temp_ratio = val_ratio + test_ratio
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            paths, labels, test_size=temp_ratio, random_state=random_seed, stratify=labels
        )

        # Second split temp into validation and test
        relative_val_ratio = val_ratio / temp_ratio
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels, test_size=(1.0 - relative_val_ratio), random_state=random_seed, stratify=temp_labels
        )

        # Build split dictionaries
        train_data = list(zip(train_paths, train_labels))
        val_data = list(zip(val_paths, val_labels))
        test_data = list(zip(test_paths, test_labels))

        split_info = {
            'random_seed': random_seed,
            'ratios': {'train': train_ratio, 'val': val_ratio, 'test': test_ratio},
            'train_count': len(train_data),
            'val_count': len(val_data),
            'test_count': len(test_data),
            'train_class_counts': self._count_classes(train_labels),
            'val_class_counts': self._count_classes(val_labels),
            'test_class_counts': self._count_classes(test_labels)
        }

        return train_data, val_data, test_data, split_info

    def _count_classes(self, labels):
        counts = {c: 0 for c in self.class_names}
        for lbl in labels:
            cname = self.idx_to_class[lbl]
            counts[cname] += 1
        return counts

if __name__ == '__main__':
    dm = DatasetManager()
    stats = dm.scan_dataset()
    print("Dataset Stats:", stats)
    train_data, val_data, test_data, info = dm.get_splits()
    print("Split Info:", info)
