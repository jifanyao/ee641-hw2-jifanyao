# train.py
"""
Main training script for EE641 HW2 Problem 1 (vanilla GAN).
Produces all required outputs for Problem 1.
"""


import torch
from torch.utils.data import DataLoader
import json
import os
from pathlib import Path
import argparse

from dataset import FontDataset
from models import Generator, Discriminator
from training_dynamics import train_gan
from fixes import train_gan_with_fix

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=str, default='data', help='root data dir containing fonts/')
    ap.add_argument('--results-dir', type=str, default='results', help='output dir')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--z-dim', type=int, default=100)
    ap.add_argument('--experiment', type=str, default='vanilla', choices=['vanilla','fixed'])
    ap.add_argument('--fix-type', type=str, default='feature_matching', choices=['feature_matching'])
    ap.add_argument('--conditional', action='store_true', help='use conditional GAN')
    return ap.parse_args()

def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(args.results_dir,'visualizations')).mkdir(parents=True, exist_ok=True)

    # dataset
    train_dataset = FontDataset(args.data_dir, split='train')
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2
    )

    # models
    G = Generator(z_dim=args.z_dim, conditional=args.conditional).to(device)
    D = Discriminator(conditional=args.conditional).to(device)

    # train
    if args.experiment == 'vanilla':
        print("Training vanilla GAN (expect mode collapse)...")
        hist = train_gan(
            G, D, train_loader, num_epochs=args.epochs, device=device,
            results_dir=args.results_dir, data_dir=args.data_dir
        )
    else:
        print(f"Training GAN with {args.fix_type} fix...")
   
        
        print(f"Training GAN with {args.fix_type} fix...")
        hist = train_gan_with_fix(
        G, D, train_loader, num_epochs=args.epochs, fix_type=args.fix_type,
        device=device, results_dir=args.results_dir, data_dir=args.data_dir
    )


    # save log
    with open(os.path.join(args.results_dir, 'training_log.json'), 'w') as f:
        json.dump(hist, f, indent=2)

    print(f"Training complete. Results saved to {args.results_dir}/")

if __name__ == '__main__':
    main()

