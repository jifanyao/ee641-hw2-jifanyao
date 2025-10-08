# train.py
"""
Main training script for hierarchical VAE experiments (Problem 2).
Generates all required results under results/.
"""

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import json, os
from pathlib import Path
import numpy as np
import random

from dataset import DrumPatternDataset
from hierarchical_vae import HierarchicalDrumVAE
from training_utils import kl_annealing_schedule, temperature_annealing_schedule

# ---------------- ELBO ----------------
def compute_hierarchical_elbo(recon_x, x, mu_low, logvar_low, mu_high, logvar_high, beta=1.0):
    # BCE recon loss on logits
    recon_loss = F.binary_cross_entropy_with_logits(
        recon_x.reshape(-1), x.reshape(-1), reduction='sum'   
    )
    # KL q(z_high)||p(z_high)=N(0,I)
    kl_high = -0.5 * torch.sum(1 + logvar_high - mu_high.pow(2) - logvar_high.exp())
    # KL q(z_low)||p(z_low)
    kl_low  = -0.5 * torch.sum(1 + logvar_low  - mu_low.pow(2)  - logvar_low.exp())
    total = recon_loss + beta * (kl_low + kl_high)
    return total, recon_loss, kl_low, kl_high


def sample_and_save(model, device, out_png):
    model.eval()
    with torch.no_grad():
        B = 20
        zh = torch.randn(B, model.z_high_dim, device=device)
        zl = torch.randn(B, model.z_low_dim, device=device)
        logits = model.decode_hierarchy(zh, zl)
        probs = torch.sigmoid(logits).cpu().numpy()  # [B,16,9]
    import matplotlib.pyplot as plt
    R, C = 5, 4
    fig, axes = plt.subplots(R, C, figsize=(C*1.4, R*1.2))
    for i in range(R*C):
        axes[i//C, i% C].imshow(probs[i].T, aspect='auto', origin='lower', cmap='gray_r')
        axes[i//C, i% C].set_xticks([]); axes[i//C, i% C].set_yticks([])
    plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()

def train_epoch(model, data_loader, optimizer, epoch, device, config):
    model.train()
    metrics = {'total_loss':0, 'recon_loss':0, 'kl_low':0, 'kl_high':0}
    beta = kl_annealing_schedule(epoch, method=config['kl_anneal_method'], T=config['num_epochs'])
    temperature = temperature_annealing_schedule(epoch, T=config['num_epochs'])

    for batch_idx, (patterns, styles, densities) in enumerate(data_loader):
        patterns = patterns.to(device)
        optimizer.zero_grad()

        recon, mu_low, logvar_low, mu_high, logvar_high = model(
            patterns, beta=beta, temperature=temperature
        )
        loss, recon_loss, kl_low, kl_high = compute_hierarchical_elbo(
            recon, patterns, mu_low, logvar_low, mu_high, logvar_high, beta=beta
        )
        loss.backward()
        optimizer.step()

        metrics['total_loss'] += loss.item()
        metrics['recon_loss'] += recon_loss.item()
        metrics['kl_low']     += kl_low.item()
        metrics['kl_high']    += kl_high.item()

        if batch_idx % 20 == 0:
            print(f"Epoch {epoch:03d} [{batch_idx:03d}/{len(data_loader)}] "
                  f"loss={loss.item()/len(patterns):.3f} beta={beta:.2f} temp={temperature:.2f}")

    n_samples = len(data_loader.dataset)
    for k in metrics: metrics[k] /= n_samples
   
    metrics['beta'] = float(beta)
    metrics['temperature'] = float(temperature)
    return metrics

def _pick_two_patterns(val_loader):
    xs, ys = [], []
    for x, s, _ in val_loader:
        xs.append(x); ys.append(s)
        if len(xs) > 4: break
    X = torch.cat(xs, dim=0); Y = torch.cat(ys, dim=0)
    if len(X) >= 2:
        return X[0], X[-1]
    return X[0], X[0]

def main():
    config = {
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        'batch_size': 32,
        'num_epochs': 100,
        'learning_rate': 1e-3,
        'z_high_dim': 4,
        'z_low_dim': 12,
        'kl_anneal_method': 'cyclical',  # 'linear'|'sigmoid'|'cyclical'
        'data_dir': '../data/drums',     
        'checkpoint_dir': 'checkpoints',
        'results_dir': 'results'
    }
    Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['results_dir']).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(config['results_dir'], 'generated_patterns')).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(config['results_dir'], 'latent_analysis')).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(config['results_dir'], 'audio_samples')).mkdir(parents=True, exist_ok=True)

    # Datasets
    train_dataset = DrumPatternDataset(config['data_dir'], split='train')
    val_dataset   = DrumPatternDataset(config['data_dir'], split='val')
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_dataset,   batch_size=config['batch_size'], shuffle=False, num_workers=2)

    # Model & Optim
    model = HierarchicalDrumVAE(config['z_high_dim'], config['z_low_dim']).to(config['device'])
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

    history = {'train':[], 'val':[], 'config':config}
    best_val = float('inf')

    # ---- Training loop ----
    for epoch in range(config['num_epochs']):
        train_metrics = train_epoch(model, train_loader, optimizer, epoch, config['device'], config)
        history['train'].append(train_metrics)

        # Simple validation (every 5 epochs)
        if epoch % 5 == 0:
            model.eval()
            val_metrics = {'total_loss':0,'recon_loss':0,'kl_low':0,'kl_high':0}
            with torch.no_grad():
                for patterns, styles, densities in val_loader:
                    patterns = patterns.to(config['device'])
                    recon, mu_l, lv_l, mu_h, lv_h = model(patterns)
                    loss, recon_loss, kl_low, kl_high = compute_hierarchical_elbo(
                        recon, patterns, mu_l, lv_l, mu_h, lv_h
                    )
                    val_metrics['total_loss'] += loss.item()
                    val_metrics['recon_loss'] += recon_loss.item()
                    val_metrics['kl_low']     += kl_low.item()
                    val_metrics['kl_high']    += kl_high.item()
            n_val = len(val_dataset)
            for k in val_metrics: val_metrics[k] /= n_val
            history['val'].append(val_metrics)
            print(f"[VAL] epoch={epoch:03d} loss={val_metrics['total_loss']:.3f} "
                  f"KLh={val_metrics['kl_high']:.3f} KLl={val_metrics['kl_low']:.3f}")

            # checkpoint
            if val_metrics['total_loss'] < best_val:
                best_val = val_metrics['total_loss']
                torch.save(model.state_dict(), f"{config['results_dir']}/best_model.pth")

        # quick samples
        if epoch % 10 == 0:
            png = f"{config['results_dir']}/generated_patterns/samples_epoch_{epoch}.png"
            sample_and_save(model, config['device'], png)

        # periodic checkpoint
        if (epoch+1) % 20 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'history': history
            }, f"{config['checkpoint_dir']}/checkpoint_epoch_{epoch+1}.pth")

    # ---- Save final artifacts ----
    torch.save(model.state_dict(), f"{config['results_dir']}/best_model.pth")

    history['config']['device'] = str(history['config']['device'])

    with open(f"{config['results_dir']}/training_log.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"✅ Training complete. Results saved to {config['results_dir']}/")

    # ---- Post-training analyses & generation (deliverables 4 & 5) ----
    from analyze_latent import controllable_generation
    controllable_generation(model, genre_labels=list(range(5)), device=config['device'])

    x1, x2 = _pick_two_patterns(val_loader)
    from analyze_latent import interpolate_styles
    interpolate_styles(model, x1, x2, n_steps=12, device=config['device'])

    from analyze_latent import style_transfer_examples
    style_transfer_examples(model, val_loader, device=config['device'])

    from analyze_latent import visualize_latent_hierarchy, measure_disentanglement, latent_dimension_interpret
    visualize_latent_hierarchy(model, val_loader, device=config['device'])
    score = measure_disentanglement(model, val_loader, device=config['device'])
    print(f"[Disentanglement] between/within ratio on z_high = {score:.3f}")
    latent_dimension_interpret(model, val_loader, device=config['device'])

    try:
        from analyze_latent import export_audio_loops
        export_audio_loops(model, device=config['device'])
    except Exception as e:
        print(f"(Optional audio) Skipped audio export: {e}")

if __name__ == '__main__':
    main()

