# training_dynamics.py
"""
GAN training implementation with mode collapse analysis + metrics.
Aligned with evaluate.py.
"""


import torch
import torch.nn as nn
import torch.optim as optim
from collections import defaultdict
import os
from PIL import Image
import numpy as np
from dataset import FontDataset

def _to_uint8(x):
    """[-1,1] or [0,1] tensor -> uint8 numpy [0,255]"""
    x = x.detach().cpu()
    if x.min() < 0:
        x = (x + 1) * 0.5
    x = (x.clamp(0,1) * 255.0).to(torch.uint8)
    return x

def save_image_grid(images, nrow, save_path):
    """
    images: Tensor [B,1,28,28] in [-1,1] or [0,1]
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imgs = _to_uint8(images)  # [B,1,28,28] uint8
    B = imgs.size(0)
    H, W = imgs.size(2), imgs.size(3)
    ncol = (B + nrow - 1) // nrow

    canvas = Image.new('L', (W * nrow, H * ncol), color=255)
    idx = 0
    for r in range(ncol):
        for c in range(nrow):
            if idx >= B:
                break
            tile = Image.fromarray(imgs[idx,0].numpy(), mode='L')
            canvas.paste(tile, (c * W, r * H))
            idx += 1
    canvas.save(save_path)

def _one_hot(y, num_classes=26, device='cpu'):
    y = torch.as_tensor(y, device=device, dtype=torch.long)
    eye = torch.eye(num_classes, device=device)
    return eye[y]

def _classify_by_nearest_mean(generated, device, data_dir='data'):
   
    val_set = FontDataset(os.path.join(data_dir), split='val')
  
    per_class = {i: [] for i in range(26)}
    cap = 50
    for img, lab in val_set:
        if len(per_class[lab]) < cap:
            per_class[lab].append(img)
        if all(len(v) >= cap for v in per_class.values()):
            break
    means = []
    for i in range(26):
        stack = torch.stack(per_class[i]) if len(per_class[i])>0 else torch.zeros(1,1,28,28)
        means.append(stack.mean(dim=0))
    means = torch.stack(means, dim=0).to(device)        # [26,1,28,28]
    G = generated.to(device)                             # [N,1,28,28]
    
    Gf = G.view(G.size(0), -1)                           # [N,784]
    Mf = means.view(26, -1)                              # [26,784]
    # dist^2 = |x|^2 + |m|^2 - 2 x·m
    x2 = (Gf**2).sum(dim=1, keepdim=True)               # [N,1]
    m2 = (Mf**2).sum(dim=1).unsqueeze(0)                # [1,26]
    cross = Gf @ Mf.t()                                  # [N,26]
    d2 = x2 + m2 - 2*cross
    pred = d2.argmin(dim=1)                              # [N]
    return pred.detach().cpu().tolist()

@torch.no_grad()
def analyze_mode_coverage(generator, device, n_samples=1000, data_dir='data'):
    
    generator.eval()
    z = torch.randn(n_samples, generator.z_dim, device=device)
    if getattr(generator, 'conditional', False):
  
        labels = torch.randint(0,26,(n_samples,), device=device)
        oh = _one_hot(labels, 26, device)
        fake = generator(z, oh)
    else:
        fake = generator(z)

    fake_01 = (fake + 1) * 0.5
    preds = _classify_by_nearest_mean(fake_01, device=device, data_dir=data_dir)
    uniq = len(set(preds))
    return float(uniq) / 26.0, preds

def _save_epoch_visualizations(generator, epoch, device, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    B = 64
    z = torch.randn(B, generator.z_dim, device=device)
    if getattr(generator, 'conditional', False):
        
        labels = torch.arange(26, device=device).repeat_interleave( (B + 25)//26 )[:B]
        oh = _one_hot(labels, 26, device)
        samples = generator(z, oh)
    else:
        samples = generator(z)
    save_image_grid(samples, nrow=8,
                    save_path=os.path.join(out_dir, f"letters_epoch_{epoch:03d}.png"))

def visualize_mode_collapse(history, save_path):
   
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    W, H = 512, 256
    canvas = Image.new('L', (W, H), color=255)
    draw = np.array(canvas, dtype=np.uint8)

    covs = history.get('coverage_curve_epochs', [])
    vals = history.get('coverage_curve_vals', [])
    if len(covs) > 1:
        e_min, e_max = covs[0], covs[-1]
        for i in range(1, len(covs)):
            x0 = int((covs[i-1]-e_min)/(e_max-e_min+1e-8) * (W-1))
            x1 = int((covs[i]-e_min  )/(e_max-e_min+1e-8) * (W-1))
            y0 = int((1 - vals[i-1]) * (H-1))
            y1 = int((1 - vals[i])   * (H-1))
       
            n = max(abs(x1-x0), abs(y1-y0)) + 1
            xs = np.linspace(x0, x1, n).astype(int)
            ys = np.linspace(y0, y1, n).astype(int)
            draw[ys, xs] = 0

    Image.fromarray(draw, mode='L').save(save_path)

def train_gan(generator, discriminator, data_loader, num_epochs=100, device='cuda',
              results_dir="results", data_dir='data', save_epochs=(10,30,50,100)):
    
    g_opt = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_opt = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    generator.train()
    discriminator.train()

    history = defaultdict(list)
    best_cov = -1.0
    os.makedirs(results_dir, exist_ok=True)
    vis_dir = os.path.join(results_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    step = 0
    for epoch in range(1, num_epochs+1):
        for real_images, labels in data_loader:
            step += 1
            B = real_images.size(0)
            real_images = real_images.to(device)

            # 将真实图像缩放到[-1,1] 以匹配 G 的输出
            real_images = real_images * 2.0 - 1.0

            real_y = torch.ones(B, 1, device=device)
            fake_y = torch.zeros(B, 1, device=device)

            # ===== Train D =====
            d_opt.zero_grad()
            # on real
            d_real = discriminator(real_images)
            d_real_loss = bce(d_real, real_y)

            # on fake
            z = torch.randn(B, generator.z_dim, device=device)
            if getattr(generator, 'conditional', False):
                oh = _one_hot(labels, 26, device)
                fake = generator(z, oh)
                d_fake = discriminator(fake.detach(), oh)
            else:
                fake = generator(z)
                d_fake = discriminator(fake.detach())

            d_fake_loss = bce(d_fake, fake_y)
            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            d_opt.step()

            # ===== Train G =====
            g_opt.zero_grad()
            z = torch.randn(B, generator.z_dim, device=device)
            if getattr(generator, 'conditional', False):
                oh = _one_hot(labels, 26, device)
                gen = generator(z, oh)
                pred = discriminator(gen, oh)
            else:
                gen = generator(z)
                pred = discriminator(gen)
            g_loss = bce(pred, real_y)
            g_loss.backward()
            g_opt.step()

            # log
            if step % 10 == 0:
                history['d_loss'].append(float(d_loss.item()))
                history['g_loss'].append(float(g_loss.item()))
                history['step'].append(step)

     
        cov, _preds = analyze_mode_coverage(generator, device, n_samples=1000, data_dir=data_dir)
        history['coverage_curve_epochs'].append(epoch)
        history['coverage_curve_vals'].append(cov)
        print(f"[{epoch:03d}] D={d_loss.item():.3f} G={g_loss.item():.3f} coverage={cov*26:.2f}")

        
        if epoch in set(save_epochs):
            _save_epoch_visualizations(generator, epoch, device, vis_dir)

       
        if cov > best_cov:
            best_cov = cov
            torch.save({
                'generator_state_dict': generator.state_dict(),
                'coverage': cov,
                'epoch': epoch,
            }, os.path.join(results_dir, 'best_generator.pth'))

    visualize_mode_collapse(
        {'coverage_curve_epochs': history['coverage_curve_epochs'],
         'coverage_curve_vals' : history['coverage_curve_vals']},
        save_path=os.path.join(results_dir, 'mode_collapse_analysis.png')
    )

  
    _, last_preds = analyze_mode_coverage(generator, device, n_samples=1000, data_dir=data_dir)
    hist = [0]*26
    for p in last_preds:
        hist[p] += 1
    history['final_mode_hist'] = hist
    return history


