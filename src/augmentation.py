import torchvision.transforms as T

def get_train_transforms():
    """Augmentation strategy for training data"""
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),        # 50% chance of horizontal flip
        T.RandomRotation(degrees=15),          # Random rotation of ±15 degrees
        T.ColorJitter(                         # Color jitter
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

def get_test_transforms():
    """Test data only gets normalized, no augmentation"""
    return T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])