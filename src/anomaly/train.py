"""
Module 3: Anomaly Detection - Training Script

Train the VAE on historical traffic data to learn "normal" patterns.
The trained model can then detect anomalies based on reconstruction error.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import joblib
from datetime import datetime
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anomaly.vae_model import VAE, vae_loss
from anomaly.dataset import AnomalyDataset, load_data_for_training


def train_vae(
    data_dir: str,
    output_dir: str,
    epochs: int = 100,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    latent_dim: int = 8,
    hidden_dims: list = None,
    beta: float = 1.0,
    threshold_percentile: float = 95.0,
    verbose: bool = True,
) -> dict:
    """
    Train the VAE model on historical traffic data.

    Args:
        data_dir: Directory containing vehicle_count_augmented_data.csv
        output_dir: Directory to save model and artifacts
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate for Adam optimizer
        latent_dim: Dimension of latent space
        hidden_dims: Hidden layer dimensions
        beta: Weight for KL divergence (beta-VAE)
        threshold_percentile: Percentile for anomaly threshold
        verbose: Print progress

    Returns:
        Dictionary with training results
    """
    if hidden_dims is None:
        hidden_dims = [32, 16]

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"Using device: {device}")

    # Load data
    if verbose:
        print("Loading data...")
    train_loader, val_loader, scaler = load_data_for_training(
        data_dir, batch_size=batch_size
    )
    if verbose:
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")

    # Initialize model
    input_dim = 4  # car_count, truck_count, pedestrian_count, hour
    model = VAE(input_dim=input_dim, hidden_dims=hidden_dims, latent_dim=latent_dim).to(
        device
    )

    if verbose:
        print(f"\nModel architecture:")
        print(f"  Input dim: {input_dim}")
        print(f"  Hidden dims: {hidden_dims}")
        print(f"  Latent dim: {latent_dim}")
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Total parameters: {total_params:,}")

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    # Training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_recon": [],
        "val_recon": [],
        "train_kl": [],
        "val_kl": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0

    # Training loop
    if verbose:
        print("\nStarting training...")

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss_total = 0.0
        train_recon_total = 0.0
        train_kl_total = 0.0

        train_iter = (
            tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            if verbose
            else train_loader
        )

        for batch in train_iter:
            batch = batch.to(device)

            optimizer.zero_grad()
            x_recon, mu, log_var = model(batch)
            loss, recon_loss, kl_loss = vae_loss(x_recon, batch, mu, log_var, beta)

            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()
            train_recon_total += recon_loss.item()
            train_kl_total += kl_loss.item()

        avg_train_loss = train_loss_total / len(train_loader)
        avg_train_recon = train_recon_total / len(train_loader)
        avg_train_kl = train_kl_total / len(train_loader)

        # Validation phase
        model.eval()
        val_loss_total = 0.0
        val_recon_total = 0.0
        val_kl_total = 0.0

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                x_recon, mu, log_var = model(batch)
                loss, recon_loss, kl_loss = vae_loss(x_recon, batch, mu, log_var, beta)

                val_loss_total += loss.item()
                val_recon_total += recon_loss.item()
                val_kl_total += kl_loss.item()

        avg_val_loss = val_loss_total / len(val_loader)
        avg_val_recon = val_recon_total / len(val_loader)
        avg_val_kl = val_kl_total / len(val_loader)

        # Update scheduler
        scheduler.step(avg_val_loss)

        # Save history
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["train_recon"].append(avg_train_recon)
        history["val_recon"].append(avg_val_recon)
        history["train_kl"].append(avg_train_kl)
        history["val_kl"].append(avg_val_kl)

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": avg_val_loss,
                    "config": {
                        "input_dim": input_dim,
                        "hidden_dims": hidden_dims,
                        "latent_dim": latent_dim,
                        "beta": beta,
                    },
                },
                os.path.join(output_dir, "vae_best.pth"),
            )

        if verbose and (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, "
                f"Best={best_val_loss:.4f} (epoch {best_epoch})"
            )

    # Compute anomaly threshold using validation data
    if verbose:
        print("\nComputing anomaly threshold...")

    model.eval()
    all_errors = []

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            errors = model.reconstruction_error(batch)
            all_errors.extend(errors.cpu().numpy())

    all_errors = np.array(all_errors)
    threshold = np.percentile(all_errors, threshold_percentile)

    if verbose:
        print(f"Reconstruction error statistics:")
        print(f"  Mean: {all_errors.mean():.6f}")
        print(f"  Std: {all_errors.std():.6f}")
        print(f"  Min: {all_errors.min():.6f}")
        print(f"  Max: {all_errors.max():.6f}")
        print(f"  {threshold_percentile}th percentile (threshold): {threshold:.6f}")

    # Save artifacts
    if verbose:
        print("\nSaving artifacts...")

    # Save scaler
    scaler_path = os.path.join(output_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)

    # Save threshold and config
    config = {
        "threshold": float(threshold),
        "threshold_percentile": threshold_percentile,
        "input_dim": input_dim,
        "hidden_dims": hidden_dims,
        "latent_dim": latent_dim,
        "beta": beta,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "error_mean": float(all_errors.mean()),
        "error_std": float(all_errors.std()),
        "trained_at": datetime.now().isoformat(),
    }

    import json

    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # Save training history
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(output_dir, "training_history.csv"), index=False)

    if verbose:
        print(f"\nTraining complete!")
        print(f"Artifacts saved to: {output_dir}")
        print(f"  - vae_best.pth (model checkpoint)")
        print(f"  - scaler.pkl (feature scaler)")
        print(f"  - config.json (model config & threshold)")
        print(f"  - training_history.csv (loss history)")

    return {
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "threshold": threshold,
        "history": history,
        "config": config,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train VAE for traffic anomaly detection"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vision"
        ),
        help="Directory containing vehicle_count_augmented_data.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
        help="Directory to save model and artifacts",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Learning rate"
    )
    parser.add_argument(
        "--latent-dim", type=int, default=8, help="Latent space dimension"
    )
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="+",
        default=[32, 16],
        help="Hidden layer dimensions",
    )
    parser.add_argument(
        "--beta", type=float, default=1.0, help="KL divergence weight (beta-VAE)"
    )
    parser.add_argument(
        "--threshold-percentile",
        type=float,
        default=95.0,
        help="Percentile for anomaly threshold",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress output")

    args = parser.parse_args()

    train_vae(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        latent_dim=args.latent_dim,
        hidden_dims=args.hidden_dims,
        beta=args.beta,
        threshold_percentile=args.threshold_percentile,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()


# python train.py --epochs 50 --batch-size 512
