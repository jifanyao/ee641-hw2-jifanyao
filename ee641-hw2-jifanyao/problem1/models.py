"""
GAN models for font generation (unconditional or conditional).
28x28 grayscale letters. Output in [0,1] for stable BCELoss training.
"""

import torch
import torch.nn as nn

def _flatten(x):
    return x.view(x.size(0), -1)

class Generator(nn.Module):
    def __init__(self, z_dim=100, conditional=False, num_classes=26):
        """
        Generator network that produces 28×28 letter images.
        """
        super().__init__()
        self.z_dim = z_dim
        self.conditional = conditional
        self.num_classes = num_classes

        input_dim = z_dim + (num_classes if conditional else 0)

        self.project = nn.Sequential(
            nn.Linear(input_dim, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.ReLU(True),
        )

        # 7x7x128 -> 14x14x64 -> 28x28x1
        self.main = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 7->14
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),    # 14->28
            nn.Tanh(),  # 输出[-1,1]
        )

    def forward(self, z, class_label=None):
        if self.conditional:
            if class_label is None:
                raise ValueError("Conditional=True but class_label is None")
            z = torch.cat([z, class_label], dim=1)

        x = self.project(z)                 # [B, 128*7*7]
        x = x.view(z.size(0), 128, 7, 7)    # [B, 128, 7, 7]
        x = self.main(x)                    # [B, 1, 28, 28]
        return x


class Discriminator(nn.Module):
    def __init__(self, conditional=False, num_classes=26):
        """
        Discriminator network that classifies 28×28 images as real/fake.
        Exposes self.features for feature-matching loss.
        """
        super().__init__()
        self.conditional = conditional
        self.num_classes = num_classes

        # 1x28x28 -> 64x14x14 -> 128x7x7 -> 256x3x3
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),            # 28->14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),

            nn.Conv2d(64, 128, 4, 2, 1),          # 14->7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),

            nn.Conv2d(128, 256, 5, 2, 1),         # 7->( (7-5+2)/2 + 1 )=3
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
        )

        feature_dim = 256 * 3 * 3
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim + (num_classes if conditional else 0), 1),
            nn.Sigmoid()
        )

    def forward(self, img, class_label=None):
        h = self.features(img)              # [B, 256, 3,3]
        f = _flatten(h)                     # [B, 2304]
        if self.conditional:
            if class_label is None:
                raise ValueError("Conditional=True but class_label is None")
            f = torch.cat([f, class_label], dim=1)
        out = self.classifier(f)
        return out

