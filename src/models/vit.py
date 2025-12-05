import torch
import torch.nn as nn
import timm
from src.config import CONDITIONS, LEVELS

class ViTMetaClassifier(nn.Module):
    """
    ViT backbone + condition & level embeddings.
    """
    def __init__(
        self,
        model_name="vit_base_patch16_224",
        num_classes=3,
        num_conditions=len(CONDITIONS),
        num_levels=len(LEVELS),
        cond_dim=32,
        level_dim=16,
        dropout=0.3,
        pretrained=True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0
        )
        hidden_dim = self.backbone.num_features

        self.cond_emb  = nn.Embedding(num_conditions, cond_dim)
        self.level_emb = nn.Embedding(num_levels, level_dim)

        total_dim = hidden_dim + cond_dim + level_dim

        self.head = nn.Sequential(
            nn.Linear(total_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x, cond_ids, level_ids):
        feats = self.backbone(x)
        cond_vec = self.cond_emb(cond_ids)
        level_vec = self.level_emb(level_ids)
        combined = torch.cat([feats, cond_vec, level_vec], dim=1)
        logits = self.head(combined)
        return logits
