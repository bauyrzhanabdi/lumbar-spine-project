from src.config import DEVICE
from src.models.resnet import ResNetBaseline
from src.models.efficientnet import CNNMetaClassifier
from src.models.vit import ViTMetaClassifier

def build_model(model_type, dropout=0.3):
    """
    Factory to build one of the supported models with given dropout.
    """
    if model_type == "resnet18":
        return ResNetBaseline(model_name="resnet18", num_classes=3, dropout=dropout).to(DEVICE)
    elif model_type == "efficientnet_b0":
        return CNNMetaClassifier(
            model_name="efficientnet_b0",
            num_classes=3,
            dropout=dropout
        ).to(DEVICE)
    elif model_type == "convnext_tiny":
        return CNNMetaClassifier(
            model_name="convnext_tiny",
            num_classes=3,
            dropout=dropout
        ).to(DEVICE)
    elif model_type == "vit_base":
        return ViTMetaClassifier(
            model_name="vit_base_patch16_224",
            num_classes=3,
            dropout=dropout,
            pretrained=True
        ).to(DEVICE)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
