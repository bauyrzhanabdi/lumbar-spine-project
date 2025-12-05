import unittest
import torch
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset import LumbarPatchDatasetMulti
from src.config import CONDITIONS, LEVELS

class TestDataset(unittest.TestCase):
    def setUp(self):
        # Create dummy dataframe
        self.df = pd.DataFrame({
            'study_id': ['123', '456'],
            'series_id': ['1', '2'],
            'instance_number': [1, 2],
            'condition': [CONDITIONS[0], CONDITIONS[1]],
            'level': [LEVELS[0], LEVELS[1]],
            'severity_int': [0, 2],
            'x': [100, 100],
            'y': [100, 100],
            'dcm_path': ['dummy1.dcm', 'dummy2.dcm']
        })

    @patch('src.data.dataset.load_dicom')
    def test_getitem(self, mock_load_dicom):
        # Mock dicom loading to return random image
        mock_load_dicom.return_value = np.random.rand(512, 512).astype(np.float32)
        
        ds = LumbarPatchDatasetMulti(self.df, augment=False)
        item = ds[0]
        
        # Check return types and shapes
        x, cond, lvl, y, study_id = item
        
        self.assertEqual(x.shape, (3, 224, 224)) # 3 channels after transform
        self.assertIsInstance(cond, torch.Tensor)
        self.assertIsInstance(lvl, torch.Tensor)
        self.assertIsInstance(y, torch.Tensor)
        self.assertEqual(study_id, '123')

if __name__ == "__main__":
    unittest.main()
