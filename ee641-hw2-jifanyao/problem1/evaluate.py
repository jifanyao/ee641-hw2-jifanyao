# evaluate.py
"""
Evaluation and analysis for EE641 HW2 Problem 1.
Generates images & proxies and comparison between vanilla and fixed models.
"""


import os
import json
import torch
import numpy as np
from PIL import Image
from models import Generator
from training_dynamics import save_image_grid, _one_hot
from training_dynamics import analyze_mode_coverage

def _load_G(results_dir, device, z_dim=100, conditional=False):
    ckpt = torch.load(os.path.join(results_dir, 'best_generator.pth'), map_location=device)
    G = Generator(z_dim=z_dim, conditional=conditional).to(device)
    G.load_state_dict(ckpt['generator_state_dict'])
    G.eval()
    return G

@torch.no_grad()
def interpolation_experiment(generator, device, save_path, steps=10):
    
    z0 = torch.randn(1, generator.z_dim, device=device)
    z1 = torch.randn(1, generator.z_dim, device=device)
    zs = []
    for t in np.linspace(0,1,steps):
        zt = (1-t)*z0 + t*z1
        zs.append(zt)
    Z = torch.cat(zs, dim=0)
    if getattr(generator,'conditional',False):
       
        labels = torch.zeros(steps, dtype=torch.long, device=device)
        oh = _one_hot(labels, 26, device)
        imgs = generator(Z, oh)
    else:
        imgs = generator(Z)
    save_image_grid(imgs, nrow=steps, save_path=save_path)

def mode_histogram_image(counts, save_path):
    
    W, H = 520, 200
    bar_w = W // 26
    img = Image.new('L', (W, H), color=255)
    arr = np.array(img, dtype=np.uint8)
    mx = max(1, max(counts))
    for i,c in enumerate(counts):
        h = int((c / mx) * (H-5))
        x0 = i*bar_w
        arr[H-h:H, x0:x0+bar_w-2] = 0
    Image.fromarray(arr).save(save_path)

def comparison_vanilla_vs_fixed(vanilla_dir, fixed_dir, device, out_path):
    
    Gv = _load_G(vanilla_dir, device)
    Gf = _load_G(fixed_dir, device)
    zv = torch.randn(64, Gv.z_dim, device=device)
    zf = torch.randn(64, Gf.z_dim, device=device)
    Iv = Gv(zv)
    If = Gf(zf)

    
    tmp_v = os.path.join(os.path.dirname(out_path), "tmp_v.png")
    tmp_f = os.path.join(os.path.dirname(out_path), "tmp_f.png")
    save_image_grid(Iv, nrow=8, save_path=tmp_v)
    save_image_grid(If, nrow=8, save_path=tmp_f)

    A = Image.open(tmp_v).convert('L')
    B = Image.open(tmp_f).convert('L')
    W = max(A.width, B.width)
    H = A.height + B.height
    C = Image.new('L', (W, H), color=255)
    C.paste(A, (0,0))
    C.paste(B, (0,A.height))
    os.remove(tmp_v); os.remove(tmp_f)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    C.save(out_path)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--vanilla', type=str, default='results')
    ap.add_argument('--fixed', type=str, default='results_fixed')
    ap.add_argument('--data-dir', type=str, default='data')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vis_dir = os.path.join(args.vanilla, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)


    Gv = _load_G(args.vanilla, device)
    interpolation_experiment(Gv, device,
        save_path=os.path.join(vis_dir, 'interpolation.png'), steps=12)

   
    log_path = os.path.join(args.vanilla, 'training_log.json')
    if os.path.isfile(log_path):
        with open(log_path, 'r') as f:
            hist = json.load(f)
        counts = hist.get('final_mode_hist', [0]*26)
        mode_histogram_image(counts,
            save_path=os.path.join(vis_dir, 'mode_coverage_histogram.png'))

    fixed_ckpt = os.path.join(args.fixed, 'best_generator.pth')
    if os.path.isfile(fixed_ckpt):
        comparison_vanilla_vs_fixed(
            args.vanilla, args.fixed, device,
            out_path=os.path.join(vis_dir, 'comparison_vanilla_vs_fixed.png')
        )

    cov, _ = analyze_mode_coverage(Gv, device, n_samples=1000, data_dir=args.data_dir)
    print(f"Vanilla coverage (re-eval): {cov*26:.2f}")

if __name__ == '__main__':
    main()

