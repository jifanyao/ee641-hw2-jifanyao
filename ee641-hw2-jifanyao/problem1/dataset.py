# dataset.py
"""
Dataset loader for font generation task.
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import json
import numpy as np

class FontDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        """
        Initialize the font dataset.

        Args:
            data_dir: Path to data directory that contains fonts/
            split: 'train' or 'val'
        """
        self.data_dir = data_dir
        self.split = split

        
        metadata_path = os.path.join(data_dir, 'fonts', 'metadata.json')
        if not os.path.isfile(metadata_path):
            raise FileNotFoundError(
                f"Cannot find {metadata_path}. Please run: "
                f"python setup_data.py --seed 641  (from repo root)"
            )

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        if split == 'train':
            self.samples = metadata['train_samples']
        else:
            self.samples = metadata['val_samples']

        # A=0, B=1, ..., Z=25
        self.letter_to_id = {chr(65 + i): i for i in range(26)}

        self.root = os.path.join(data_dir, 'fonts', split)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns:
            image: Tensor [1, 28, 28], range in [0,1]
            letter_id: int in [0,25]
        """
        s = self.samples[idx]
        filename = s['filename']
        letter = s['letter']

        image_path = os.path.join(self.root, filename)
        img = Image.open(image_path).convert('L')  # ensure grayscale

        # resize 28x28
        if img.size != (28, 28):
            img = img.resize((28, 28), Image.LANCZOS)

        # [0,255] -> [0,1]
        image_np = np.array(img, dtype=np.float32) / 255.0
        image = torch.from_numpy(image_np).unsqueeze(0)

        letter_id = self.letter_to_id[letter]
        return image, letter_id


