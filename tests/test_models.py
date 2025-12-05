import unittest
import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.factory import build_model
from src.config import CONDITIONS, LEVELS

class TestModels(unittest.TestCase):
    def test_resnet_forward(self):
        model = build_model("resnet18")
        x = torch.randn(2, 3, 224, 224).to(next(model.parameters()).device)
        out = model(x)
        self.assertEqual(out.shape, (2, 3))

    def test_efficientnet_forward(self):
        model = build_model("efficientnet_b0")
        x = torch.randn(2, 3, 224, 224).to(next(model.parameters()).device)
        cond_ids = torch.zeros(2, dtype=torch.long).to(next(model.parameters()).device)
        lvl_ids = torch.zeros(2, dtype=torch.long).to(next(model.parameters()).device)
        out = model(x, cond_ids, lvl_ids)
        self.assertEqual(out.shape, (2, 3))

    def test_vit_forward(self):
        model = build_model("vit_base")
        x = torch.randn(2, 3, 224, 224).to(next(model.parameters()).device)
        cond_ids = torch.zeros(2, dtype=torch.long).to(next(model.parameters()).device)
        lvl_ids = torch.zeros(2, dtype=torch.long).to(next(model.parameters()).device)
        out = model(x, cond_ids, lvl_ids)
        self.assertEqual(out.shape, (2, 3))

    def test_convnext_forward(self):
        model = build_model("convnext_tiny")
        x = torch.randn(2, 3, 224, 224).to(next(model.parameters()).device)
        cond_ids = torch.zeros(2, dtype=torch.long).to(next(model.parameters()).device)
        lvl_ids = torch.zeros(2, dtype=torch.long).to(next(model.parameters()).device)
        out = model(x, cond_ids, lvl_ids)
        self.assertEqual(out.shape, (2, 3))

if __name__ == "__main__":
    unittest.main()
