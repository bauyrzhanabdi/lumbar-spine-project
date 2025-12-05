import torch
import torch.nn as nn
import timm

class ResNetBaseline(nn.Module):
    """
    Image-only ResNet18 baseline (no condition/level embeddings).
    """
    def __init__(self, model_name="resnet18", num_classes=3, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        hidden_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x, cond_ids=None, level_ids=None):
        feats = self.backbone(x)
        logits = self.head(feats)
        return logits
