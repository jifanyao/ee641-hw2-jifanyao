"""
Dataset loader for drum pattern generation task (Problem 2).
Matches setup_data.py outputs exactly.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class DrumPatternDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        """
        Initialize drum pattern dataset.

        Args:
            data_dir: Path to drum dataset directory (e.g., data/drums)
            split: 'train' or 'val'
        """
        self.data_dir = data_dir
        self.split = split

        # Load arrays saved by setup_data.py
        # keys: train_patterns, val_patterns, train_styles, val_styles
        npz_path = os.path.join(data_dir, 'patterns.npz')
        data = np.load(npz_path, allow_pickle=True)

        if split == 'train':
            self.patterns = data['train_patterns']  # [N, 16, 9]
            self.styles = data['train_styles']      # [N]
        else:
            self.patterns = data['val_patterns']
            self.styles = data['val_styles']

        # Load metadata (instruments/styles) from JSON
        meta_path = os.path.join(data_dir, 'patterns.json')
        with open(meta_path, 'r') as f:
            data = json.load(f)
        self.instrument_names = data['instruments']
        self.style_names = data['styles']

    def __len__(self):
        return len(self.patterns)

    def __getitem__(self, idx):
        """
        Returns:
            pattern: Float tensor [16, 9] in {0,1}
            style:   Long int label in [0..4]
            density: Float in [0,1]
        """
        pattern = self.patterns[idx].astype(np.float32)   # [16,9]
        style = int(self.styles[idx])
        density = float(np.sum(pattern)) / (16 * 9)

        return torch.from_numpy(pattern), torch.tensor(style, dtype=torch.long), density

    def pattern_to_pianoroll(self, pattern):
        """
        Optional: visualize one pattern as a piano roll figure.
        """

        if torch.is_tensor(pattern):
            pattern = pattern.cpu().numpy()

        fig, ax = plt.subplots(figsize=(10, 6))
        for t in range(16):
            for i in range(9):
                if pattern[t, i] > 0.5:
                    rect = patches.Rectangle((t, i), 1, 1, linewidth=1,
                                            edgecolor='black', facecolor='blue')
                    ax.add_patch(rect)
        ax.set_xlim(0, 16); ax.set_ylim(0, 9)
        ax.set_xticks(range(17)); ax.set_yticks(range(10))
        ax.set_yticklabels([''] + self.instrument_names)
        ax.set_xlabel('Time'); ax.set_ylabel('Instrument')
        ax.grid(True, alpha=0.3); ax.invert_yaxis()
        return fig
