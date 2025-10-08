# fixes.py
"""

This version is fully compatible with models.py and training_dynamics.py.
It trains a GAN with the feature-matching technique and saves all required outputs.
"""



import torch
import torch.nn as nn
import torch.optim as optim
from collections import defaultdict
import os
from training_dynamics import _one_hot, save_image_grid, analyze_mode_coverage

def _feature_mean(discriminator, x):
   
    h = discriminator.features(x)
    return h.mean(dim=(0,2,3))  # [C]

def train_gan_with_fix(generator, discriminator, data_loader,
                       num_epochs=100, fix_type='feature_matching',
                       device='cuda', results_dir="results_fixed",
                       data_dir='data', save_epochs=(10,30,50,100)):
    
    assert fix_type == 'feature_matching', "This implementation provides feature matching."

    g_opt = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_opt = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    bce = nn.BCELoss()
    l2 = nn.MSELoss()

    os.makedirs(results_dir, exist_ok=True)
    vis_dir = os.path.join(results_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    history = defaultdict(list)
    best_cov = -1.0

    step = 0
    for epoch in range(1, num_epochs+1):
        for real_images, labels in data_loader:
            step += 1
            B = real_images.size(0)
            real_images = (real_images.to(device) * 2.0) - 1.0
            real_y = torch.ones(B, 1, device=device)
            fake_y = torch.zeros(B, 1, device=device)

            # ===== Train D (与 vanilla 相同) =====
            d_opt.zero_grad()
            d_real = discriminator(real_images)
            d_real_loss = bce(d_real, real_y)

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

            # ===== Train G with Feature Matching =====
            g_opt.zero_grad()
            z = torch.randn(B, generator.z_dim, device=device)
            if getattr(generator, 'conditional', False):
                oh = _one_hot(labels, 26, device)
                gen = generator(z, oh)
               
                adv = bce(discriminator(gen, oh), real_y)
              
                real_fm = _feature_mean(discriminator, real_images).detach()
                fake_fm = _feature_mean(discriminator, gen)
            else:
                gen = generator(z)
                adv = bce(discriminator(gen), real_y)
                real_fm = _feature_mean(discriminator, real_images).detach()
                fake_fm = _feature_mean(discriminator, gen)

            fm_loss = l2(fake_fm, real_fm)
            g_loss = adv + 10.0 * fm_loss  # 特征匹配加权
            g_loss.backward()
            g_opt.step()

            if step % 10 == 0:
                history['d_loss'].append(float(d_loss.item()))
                history['g_loss'].append(float(g_loss.item()))
                history['step'].append(step)

        
        cov, _ = analyze_mode_coverage(generator, device, n_samples=1000, data_dir=data_dir)
        history['coverage_curve_epochs'].append(epoch)
        history['coverage_curve_vals'].append(cov)
        print(f"[FM {epoch:03d}] D={d_loss.item():.3f} G={g_loss.item():.3f} coverage={cov*26:.2f}")

        if epoch in set(save_epochs):
            
            z_vis = torch.randn(64, generator.z_dim, device=device)
            if getattr(generator,'conditional',False):
                labels_vis = torch.arange(26, device=device).repeat_interleave(3)[:64]
                oh_vis = _one_hot(labels_vis, 26, device)
                samples = generator(z_vis, oh_vis)
            else:
                samples = generator(z_vis)
            save_image_grid(samples, nrow=8, save_path=os.path.join(vis_dir, f"letters_epoch_{epoch:03d}.png"))

        if cov > best_cov:
            best_cov = cov
            torch.save({
                'generator_state_dict': generator.state_dict(),
                'coverage': cov,
                'epoch': epoch,
            }, os.path.join(results_dir, 'best_generator.pth'))

    
    from training_dynamics import visualize_mode_collapse
    visualize_mode_collapse(
        {'coverage_curve_epochs': history['coverage_curve_epochs'],
         'coverage_curve_vals' : history['coverage_curve_vals']},
        save_path=os.path.join(results_dir, 'mode_collapse_analysis.png')
    )
    return history

