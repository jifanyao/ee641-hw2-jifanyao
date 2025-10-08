"""
Hierarchical VAE for drum pattern generation.
Two-level latent variables: z_high (style), z_low (variation).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class HierarchicalDrumVAE(nn.Module):
    def __init__(self, z_high_dim=4, z_low_dim=12):
        super().__init__()
        self.z_high_dim = z_high_dim
        self.z_low_dim = z_low_dim

        # ---------- Encoder (x -> z_low) ----------
        # Input x: [B, 16, 9] -> transpose to [B, 9, 16]
        self.encoder_low = nn.Sequential(
            nn.Conv1d(9, 32, kernel_size=3, padding=1),     # [B,32,16]
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),  # [B,64,8]
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1), # [B,128,4]
            nn.ReLU(),
            nn.Flatten()                                     # [B, 128*4] = [B,512]
        )
        self.fc_mu_low = nn.Linear(512, self.z_low_dim)
        self.fc_logvar_low = nn.Linear(512, self.z_low_dim)

        # ---------- Encoder (z_low -> z_high) ----------
        self.encoder_high = nn.Sequential(
            nn.Linear(self.z_low_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.fc_mu_high = nn.Linear(32, self.z_high_dim)
        self.fc_logvar_high = nn.Linear(32, self.z_high_dim)

        # ---------- Decoder (z_high, z_low -> x_logits) ----------
        # Combine both latents then upsample back to length 16 (ConvTranspose1d chain)
        dec_in = self.z_high_dim + self.z_low_dim
        self.dec_fc = nn.Sequential(
            nn.Linear(dec_in, 128), 
            nn.ReLU(),
            nn.Linear(128, 128 * 4),
            nn.ReLU()   # seed feature map [B,128,4]
        )
        self.dec_deconv = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),  # [B,64,8]
            nn.ReLU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),   # [B,32,16]
            nn.ReLU(),
            nn.Conv1d(32, 9, kernel_size=1)                                   # [B,9,16] -> logits
        )

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode_hierarchy(self, x):
        """
        x: [B,16,9] -> returns (mu_low, logvar_low, z_low, mu_high, logvar_high, z_high)
        """
        x_c = x.transpose(1, 2).float()         # [B,9,16]
        h = self.encoder_low(x_c)               # [B,512]
        mu_low = self.fc_mu_low(h)
        logvar_low = self.fc_logvar_low(h)
        z_low = self.reparameterize(mu_low, logvar_low)

        h_high = self.encoder_high(z_low)       # [B,32]
        mu_high = self.fc_mu_high(h_high)
        logvar_high = self.fc_logvar_high(h_high)
        z_high = self.reparameterize(mu_high, logvar_high)
        return mu_low, logvar_low, z_low, mu_high, logvar_high, z_high

    def decode_hierarchy(self, z_high, z_low=None, temperature=1.0):
        """
        Decode to logits [B,16,9]. If z_low is None, sample standard prior N(0,I).
        """
        B = z_high.size(0)
        if z_low is None:
            z_low = torch.randn(B, self.z_low_dim, device=z_high.device)

        z = torch.cat([z_high, z_low], dim=1)   # [B, z_high+z_low]
        h = self.dec_fc(z)                      # [B,128*4]
        h = h.view(B, 128, 4)                   # [B,128,4]
        logits = self.dec_deconv(h)             # [B,9,16]
        logits = logits.transpose(1, 2)         # [B,16,9]
        # temperature scaling for discrete-like outputs
        return logits / max(temperature, 1e-5)

    def forward(self, x, beta=1.0, temperature=1.0):
        """
        Returns:
            recon_logits, mu_low, logvar_low, mu_high, logvar_high
        """
        mu_low, logvar_low, z_low, mu_high, logvar_high, z_high = self.encode_hierarchy(x)
        recon_logits = self.decode_hierarchy(z_high, z_low, temperature=temperature)
        return recon_logits, mu_low, logvar_low, mu_high, logvar_high
