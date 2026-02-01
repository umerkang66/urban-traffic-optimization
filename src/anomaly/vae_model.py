"""
Module 3: Anomaly Detection - VAE Model Architecture

Variational Autoencoder for detecting traffic anomalies.
Learns "normal" traffic patterns and flags deviations as anomalies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """
    Encoder network that maps input to latent space parameters (mu, log_var).
    """

    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int):
        """
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            latent_dim: Dimension of latent space
        """
        super(Encoder, self).__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Build encoder layers
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.2))
            in_dim = h_dim

        self.encoder = nn.Sequential(*layers)

        # Latent space parameters
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_log_var = nn.Linear(hidden_dims[-1], latent_dim)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass through encoder.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            mu: Mean of latent distribution
            log_var: Log variance of latent distribution
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        return mu, log_var


class Decoder(nn.Module):
    """
    Decoder network that reconstructs input from latent space.
    """

    def __init__(self, latent_dim: int, hidden_dims: list, output_dim: int):
        """
        Args:
            latent_dim: Dimension of latent space
            hidden_dims: List of hidden layer dimensions (reversed from encoder)
            output_dim: Number of output features (same as input)
        """
        super(Decoder, self).__init__()

        self.latent_dim = latent_dim
        self.output_dim = output_dim

        # Build decoder layers
        layers = []
        in_dim = latent_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.2))
            in_dim = h_dim

        self.decoder = nn.Sequential(*layers)
        self.fc_out = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through decoder.

        Args:
            z: Latent vector of shape (batch_size, latent_dim)

        Returns:
            Reconstructed output of shape (batch_size, output_dim)
        """
        h = self.decoder(z)
        return self.fc_out(h)


class VAE(nn.Module):
    """
    Variational Autoencoder for traffic anomaly detection.

    The VAE learns the distribution of "normal" traffic patterns.
    Anomalies are detected by measuring reconstruction error -
    patterns that deviate significantly from normal have high error.
    """

    def __init__(
        self,
        input_dim: int = 4,  # car_count, truck_count, pedestrian_count, hour
        hidden_dims: list = None,
        latent_dim: int = 8,
    ):
        """
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            latent_dim: Dimension of latent space
        """
        super(VAE, self).__init__()

        if hidden_dims is None:
            hidden_dims = [32, 16]

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims

        # Encoder and decoder
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dims[::-1], input_dim)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + sigma * epsilon

        This allows backpropagation through the sampling operation.

        Args:
            mu: Mean of latent distribution
            log_var: Log variance of latent distribution

        Returns:
            Sampled latent vector
        """
        std = torch.exp(0.5 * log_var)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass through VAE.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            x_recon: Reconstructed input
            mu: Mean of latent distribution
            log_var: Log variance of latent distribution
        """
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decoder(z)
        return x_recon, mu, log_var

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to latent space (returns mean).

        Args:
            x: Input tensor

        Returns:
            Latent representation (mu)
        """
        mu, _ = self.encoder(x)
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to output space.

        Args:
            z: Latent tensor

        Returns:
            Reconstructed output
        """
        return self.decoder(z)

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute reconstruction error for anomaly detection.

        Higher error indicates more anomalous patterns.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Per-sample reconstruction error (MSE)
        """
        x_recon, _, _ = self.forward(x)
        # Per-sample MSE
        error = F.mse_loss(x_recon, x, reduction="none")
        return error.mean(dim=1)


def vae_loss(
    x_recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float = 1.0,
) -> tuple:
    """
    VAE loss function: Reconstruction Loss + KL Divergence

    Args:
        x_recon: Reconstructed input
        x: Original input
        mu: Mean of latent distribution
        log_var: Log variance of latent distribution
        beta: Weight for KL divergence term (beta-VAE)

    Returns:
        total_loss: Combined loss
        recon_loss: Reconstruction loss component
        kl_loss: KL divergence component
    """
    # Reconstruction loss (MSE)
    recon_loss = F.mse_loss(x_recon, x, reduction="mean")

    # KL divergence: -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

    # Total loss
    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss


if __name__ == "__main__":
    # Test the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create model
    model = VAE(input_dim=4, hidden_dims=[32, 16], latent_dim=8).to(device)
    print(f"Model architecture:\n{model}")

    # Test forward pass
    batch_size = 32
    x = torch.randn(batch_size, 4).to(device)
    x_recon, mu, log_var = model(x)

    print(f"\nInput shape: {x.shape}")
    print(f"Reconstructed shape: {x_recon.shape}")
    print(f"Latent mu shape: {mu.shape}")
    print(f"Latent log_var shape: {log_var.shape}")

    # Test loss
    loss, recon, kl = vae_loss(x_recon, x, mu, log_var)
    print(f"\nTotal loss: {loss.item():.4f}")
    print(f"Reconstruction loss: {recon.item():.4f}")
    print(f"KL divergence: {kl.item():.4f}")

    # Test reconstruction error
    errors = model.reconstruction_error(x)
    print(f"\nReconstruction errors shape: {errors.shape}")
    print(f"Mean error: {errors.mean().item():.4f}")
