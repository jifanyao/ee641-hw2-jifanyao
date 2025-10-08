# analyze_latent.py
"""
Latent space analysis tools for hierarchical VAE (Problem 2).
"""

import os, json
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

@torch.no_grad()
def _encode_all(model, data_loader, device):
    zs_low, zs_high, labels, xs = [], [], [], []
    for patterns, styles, _ in data_loader:
        x = patterns.to(device)
        mu_l, logvar_l, z_l, mu_h, logvar_h, z_h = model.encode_hierarchy(x)
        zs_low.append(z_l.detach().cpu().numpy())
        zs_high.append(z_h.detach().cpu().numpy())
        labels.append(styles.numpy())
        xs.append(patterns.numpy())
    return (np.concatenate(zs_low), np.concatenate(zs_high),
            np.concatenate(labels), np.concatenate(xs))

def _ensure_dirs():
    os.makedirs("results/latent_analysis", exist_ok=True)
    os.makedirs("results/generated_patterns", exist_ok=True)
    os.makedirs("results/audio_samples", exist_ok=True)

@torch.no_grad()
def visualize_latent_hierarchy(model, data_loader, device='cuda'):
    _ensure_dirs()
    model.eval()
    z_low, z_high, labels, _ = _encode_all(model, data_loader, device)
    # t-SNE on z_high
    tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto', init='random')
    z2 = tsne.fit_transform(z_high)
    plt.figure(figsize=(6,5))
    scatter = plt.scatter(z2[:,0], z2[:,1], c=labels, cmap='tab10', s=10)
    plt.colorbar(scatter, ticks=np.unique(labels))
    plt.title("t-SNE of z_high (colored by style)")
    plt.tight_layout()
    plt.savefig("results/latent_analysis/tsne_z_high.png", dpi=150)
    plt.close()

    # Show z_low spread per style (variance bars)
    styles = np.unique(labels)
    variances = []
    for s in styles:
        variances.append(np.var(z_low[labels==s], axis=0).mean())
    plt.figure(figsize=(5,4))
    plt.bar([str(int(s)) for s in styles], variances)
    plt.title("Average variance of z_low within each style")
    plt.xlabel("Style id"); plt.ylabel("Var(z_low)")
    plt.tight_layout()
    plt.savefig("results/latent_analysis/z_low_variance_per_style.png", dpi=150)
    plt.close()

@torch.no_grad()
def interpolate_styles(model, pattern1, pattern2, n_steps=10, device='cuda'):
    _ensure_dirs()
    model.eval()
    x1 = pattern1.to(device).unsqueeze(0)  # [1,16,9]
    x2 = pattern2.to(device).unsqueeze(0)

    mu_l1, logvar_l1, z_l1, mu_h1, logvar_h1, z_h1 = model.encode_hierarchy(x1)
    mu_l2, logvar_l2, z_l2, mu_h2, logvar_h2, z_h2 = model.encode_hierarchy(x2)

    imgs_high, imgs_low = [], []
    # interpolate z_high (style)
    for t in np.linspace(0, 1, n_steps):
        zh = (1-t)*z_h1 + t*z_h2
        xl = z_l1  # keep low-level fixed
        logits = model.decode_hierarchy(zh, xl)
        imgs_high.append(torch.sigmoid(logits)[0].detach().cpu().numpy())
    # interpolate z_low (variation)
    for t in np.linspace(0, 1, n_steps):
        zl = (1-t)*z_l1 + t*z_l2
        zh = z_h1
        logits = model.decode_hierarchy(zh, zl)
        imgs_low.append(torch.sigmoid(logits)[0].detach().cpu().numpy())

    # Save strips
    def _save_strip(grid, path):
        arr = np.array(grid)  # [S,16,9]
        fig, axes = plt.subplots(1, len(grid), figsize=(1.2*len(grid), 3))
        if len(grid) == 1: axes = [axes]
        for i, ax in enumerate(axes):
            ax.imshow(arr[i].T, aspect='auto', origin='lower', cmap='gray_r')
            ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

    _save_strip(imgs_high, "results/generated_patterns/interp_style_high.png")
    _save_strip(imgs_low,  "results/generated_patterns/interp_variation_low.png")

@torch.no_grad()
def measure_disentanglement(model, data_loader, device='cuda'):
    _ensure_dirs()
    model.eval()
    z_low, z_high, labels, _ = _encode_all(model, data_loader, device)
    styles = np.unique(labels)

    # Between/within style variance for z_high (should be large/small)
    z_high_mean = z_high.mean(axis=0)
    between = 0.0; within = 0.0
    for s in styles:
        zs = z_high[labels==s]
        mu = zs.mean(axis=0)
        between += len(zs) * np.sum((mu - z_high_mean)**2)
        within  += np.sum((zs - mu)**2)

    score = between / (within + 1e-8)  # higher is better disentanglement by style
    with open("results/latent_analysis/disentanglement.json", "w") as f:
        json.dump({"between_within_ratio_z_high": float(score)}, f, indent=2)
    return score

@torch.no_grad()
def controllable_generation(model, genre_labels, device='cuda'):
    """
    For each genre id in genre_labels, use a simple style anchor in z_high
    and sample 10 variations in z_low. Saves a styles x 10 grid.
    """
    _ensure_dirs()
    model.eval()
    grids = []
    for gid in genre_labels:
        zh = torch.zeros(1, model.z_high_dim, device=device)
        zh[0, int(gid) % model.z_high_dim] = 2.0  # emphasized unit
        rows = []
        for _ in range(10):
            zl = torch.randn(1, model.z_low_dim, device=device)
            logits = model.decode_hierarchy(zh, zl)
            prob = torch.sigmoid(logits)[0].detach().cpu().numpy()
            rows.append(prob)
        grids.append(rows)

    R = len(grids); C = 10
    fig, axes = plt.subplots(R, C, figsize=(C*1.2, R*1.2))
    for r in range(R):
        for c in range(C):
            axes[r, c].imshow(grids[r][c].T, aspect='auto', origin='lower', cmap='gray_r')
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    plt.tight_layout(); plt.savefig("results/generated_patterns/controllable_grid.png", dpi=150); plt.close()

@torch.no_grad()
def style_transfer_examples(model, data_loader, device='cuda', n_pairs=6):
    """
    保持 z_low（节奏结构），替换 z_high（风格），展示风格迁移。
    生成对齐拼图 + 粗略成功率统计（保留节奏的汉明相似度）。
    """
    _ensure_dirs()
    model.eval()
    # 抽几对样本
    xs, ys = [], []
    for x, s, _ in data_loader:
        xs.append(x); ys.append(s)
        if len(xs) > 4: break
    X = torch.cat(xs, dim=0).to(device)  # [N,16,9]
    Y = torch.cat(ys, dim=0).to(device)

    pairs = []
    for i in range(min(n_pairs, len(X)-1)):
        a, b = i, len(X)-1-i
        if a==b: continue
        pairs.append((a,b))

    def _to_prob(logits): return torch.sigmoid(logits)[0].detach().cpu().numpy()

    rows = []
    sim_scores = []
    for (i,j) in pairs:
        mu_l1, lv_l1, z_l1, mu_h1, lv_h1, z_h1 = model.encode_hierarchy(X[i:i+1])
        mu_l2, lv_l2, z_l2, mu_h2, lv_h2, z_h2 = model.encode_hierarchy(X[j:j+1])

        # 保持 z_low = z_l1，替换 z_high = z_h2
        logits = model.decode_hierarchy(z_h2, z_l1)
        gen = _to_prob(logits)   # [16,9]
        src = X[i].detach().cpu().numpy()
        rows.append((src, gen))

        # 节奏相似度：逐时刻是否有击打（任一乐器）的一致率
        src_on = (src.sum(axis=1) > 0).astype(np.int32)     # [16]
        gen_on = (gen.sum(axis=1) > 0.5).astype(np.int32)   # [16]
        sim = (src_on == gen_on).mean()
        sim_scores.append(float(sim))

    # 保存拼图
    H = len(rows)
    fig, axes = plt.subplots(H, 2, figsize=(4, 1.4*H))
    for r,(src,gen) in enumerate(rows):
        axes[r,0].imshow(src.T, aspect='auto', origin='lower', cmap='gray_r'); axes[r,0].set_xticks([]); axes[r,0].set_yticks([])
        axes[r,1].imshow(gen.T, aspect='auto', origin='lower', cmap='gray_r'); axes[r,1].set_xticks([]); axes[r,1].set_yticks([])
    plt.tight_layout(); plt.savefig("results/generated_patterns/style_transfer_examples.png", dpi=150); plt.close()

    # 写入成功率简报
    with open("results/generated_patterns/style_transfer_metrics.json", "w") as f:
        json.dump({"rhythm_preservation_similarity": float(np.mean(sim_scores))}, f, indent=2)

@torch.no_grad()
def latent_dimension_interpret(model, data_loader, device='cuda',
                               sweep_vals_high=(-3,-1,0,1,3),
                               sweep_vals_low =(-3,-1,0,1,3)):
    """
    对 z_high 与 z_low 的每一维做扫描，保存成条带图；并输出维度解释 JSON（基于统计变化）。
    """
    _ensure_dirs()
    model.eval()
    # 取一个基准样本
    for x, s, _ in data_loader:
        x0 = x[0:1].to(device)
        break
    mu_l, lv_l, z_l, mu_h, lv_h, z_h = model.encode_hierarchy(x0)

    interp = {"z_high":{}, "z_low":{}}

    def _strip_for_dim(base_zh, base_zl, dim, vals, which="high"):
        imgs = []
        diffs = []
        for v in vals:
            if which == "high":
                zh = base_zh.clone(); zh[0,dim] = v
                logits = model.decode_hierarchy(zh, base_zl)
            else:
                zl = base_zl.clone(); zl[0,dim] = v
                logits = model.decode_hierarchy(base_zh, zl)
            prob = torch.sigmoid(logits)[0].detach().cpu().numpy()  # ✅ detach
            imgs.append(prob)
            diffs.append(float(prob.sum()))  # 粗略用稠密度作为变化指标
        return imgs, diffs

    # 扫描 z_high
    for d in range(model.z_high_dim):
        imgs, diffs = _strip_for_dim(z_h, z_l, d, sweep_vals_high, "high")
        fig, axes = plt.subplots(1, len(imgs), figsize=(1.2*len(imgs), 2.6))
        for i, ax in enumerate(axes):
            ax.imshow(imgs[i].T, aspect='auto', origin='lower', cmap='gray_r')
            ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout(); plt.savefig(f"results/latent_analysis/interpret_z_high_{d}.png", dpi=140); plt.close()
        interp["z_high"][str(d)] = {"sweep_vals": list(sweep_vals_high), "density_sum": diffs}

    # 扫描 z_low
    for d in range(model.z_low_dim):
        imgs, diffs = _strip_for_dim(z_h, z_l, d, sweep_vals_low, "low")
        fig, axes = plt.subplots(1, len(imgs), figsize=(1.2*len(imgs), 2.6))
        for i, ax in enumerate(axes):
            ax.imshow(imgs[i].T, aspect='auto', origin='lower', cmap='gray_r')
            ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout(); plt.savefig(f"results/latent_analysis/interpret_z_low_{d}.png", dpi=140); plt.close()
        interp["z_low"][str(d)] = {"sweep_vals": list(sweep_vals_low), "density_sum": diffs}

    with open("results/latent_analysis/dimension_interpretation.json", "w") as f:
        json.dump(interp, f, indent=2)

# ---------------- Optional: 导出音频（若安装 soundfile 或使用 scipy 写 wav） ----------------
def _synthesize(pattern, sr=22050):
    """
    把 16x9 二值矩阵渲染成简单的 percussive 音频（合成 clicks）。
    """
    import numpy as np
    T, I = pattern.shape
    sec_per_step = 0.125
    length = int(T * sec_per_step * sr)
    y = np.zeros(length, dtype=np.float32)

    freqs = [80, 180, 800, 4000, 220, 260, 6000, 5000, 2000]
    for t in range(T):
        for i in range(I):
            if pattern[t,i] > 0.5:
                f = freqs[i % len(freqs)]
                n = int(0.08 * sr)
                tt = np.arange(n) / sr
                click = (np.sin(2*np.pi*f*tt) * np.exp(-30*tt)).astype(np.float32)
                start = int(t * sec_per_step * sr)
                end = min(length, start + n)
                y[start:end] += click[:end-start]
    return y / (np.max(np.abs(y)) + 1e-6)

def export_audio_loops(model, device='cuda'):
    _ensure_dirs()
    try:
        import soundfile as sf  # 如果没有，会抛错，主函数里已 try/except
    except Exception:
        sf = None

    for gid in range(5):
        zh = torch.zeros(1, model.z_high_dim, device=device)
        zh[0, gid % model.z_high_dim] = 2.0
        zl = torch.randn(1, model.z_low_dim, device=device)
        logits = model.decode_hierarchy(zh, zl)
        prob = torch.sigmoid(logits)[0].detach().cpu().numpy()
        audio = _synthesize(prob)
        path = f"results/audio_samples/loop_style_{gid}.wav"
        if sf:
            sf.write(path, audio, 22050)
        else:
            import scipy.io.wavfile as wav
            wav.write(path, 22050, (audio*32767).astype(np.int16))

