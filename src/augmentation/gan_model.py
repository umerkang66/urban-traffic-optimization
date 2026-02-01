"""
GAN Model for Traffic Data Augmentation

This module implements a Generative Adversarial Network (GAN) to learn
the distribution of traffic data and generate synthetic samples.
"""

import torch
import torch.nn as nn
import numpy as np


class Generator(nn.Module):
    """
    Generator network that creates synthetic traffic data from random noise.
    """

    def __init__(self, noise_dim: int, output_dim: int, hidden_dim: int = 128):
        super(Generator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, output_dim),
        )

        # Output activations will be applied separately for different columns

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.model(z)


class Discriminator(nn.Module):
    """
    Discriminator network that distinguishes between real and fake traffic data.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class TrafficGAN:
    """
    GAN for generating synthetic traffic data.

    This GAN learns the distribution of traffic features (num_cars, num_trucks,
    num_pedestrians) and can generate new realistic samples.
    """

    def __init__(
        self,
        noise_dim: int = 32,
        hidden_dim: int = 128,
        lr: float = 0.0002,
        device: str = None,
    ):
        self.noise_dim = noise_dim
        self.hidden_dim = hidden_dim
        self.lr = lr

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Feature columns: num_cars, num_trucks, num_pedestrians (3 features)
        self.feature_dim = 3

        # Initialize networks
        self.generator = Generator(noise_dim, self.feature_dim, hidden_dim).to(
            self.device
        )
        self.discriminator = Discriminator(self.feature_dim, hidden_dim).to(self.device)

        # Optimizers
        self.g_optimizer = torch.optim.Adam(
            self.generator.parameters(), lr=lr, betas=(0.5, 0.999)
        )
        self.d_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), lr=lr, betas=(0.5, 0.999)
        )

        # Loss function
        self.criterion = nn.BCELoss()

        # Store training statistics
        self.feature_stats = None
        self.g_losses = []
        self.d_losses = []

    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        """Normalize data to [0, 1] range for GAN training."""
        self.feature_stats = {
            "min": data.min(axis=0),
            "max": data.max(axis=0),
        }
        # Avoid division by zero
        range_vals = self.feature_stats["max"] - self.feature_stats["min"]
        range_vals[range_vals == 0] = 1

        normalized = (data - self.feature_stats["min"]) / range_vals
        return normalized

    def _denormalize_data(self, data: np.ndarray) -> np.ndarray:
        """Convert normalized data back to original scale."""
        range_vals = self.feature_stats["max"] - self.feature_stats["min"]
        return data * range_vals + self.feature_stats["min"]

    def train(
        self,
        data: np.ndarray,
        epochs: int = 1000,
        batch_size: int = 64,
        verbose: bool = True,
    ):
        """
        Train the GAN on traffic data.

        Args:
            data: numpy array of shape (n_samples, 3) with [num_cars, num_trucks, num_pedestrians]
            epochs: number of training epochs
            batch_size: batch size for training
            verbose: whether to print progress
        """
        # Normalize data
        normalized_data = self._normalize_data(data)
        dataset = torch.FloatTensor(normalized_data).to(self.device)

        n_samples = len(dataset)

        for epoch in range(epochs):
            # Shuffle data
            perm = torch.randperm(n_samples)
            dataset = dataset[perm]

            g_loss_epoch = 0
            d_loss_epoch = 0
            n_batches = 0

            for i in range(0, n_samples, batch_size):
                batch = dataset[i : i + batch_size]
                current_batch_size = len(batch)

                if (
                    current_batch_size < 2
                ):  # Skip very small batches (BatchNorm needs >1)
                    continue

                # Labels
                real_labels = torch.ones(current_batch_size, 1).to(self.device)
                fake_labels = torch.zeros(current_batch_size, 1).to(self.device)

                # ---------------------
                # Train Discriminator
                # ---------------------
                self.d_optimizer.zero_grad()

                # Real data
                d_real = self.discriminator(batch)
                d_real_loss = self.criterion(d_real, real_labels)

                # Fake data
                noise = torch.randn(current_batch_size, self.noise_dim).to(self.device)
                fake_data = self.generator(noise)
                d_fake = self.discriminator(fake_data.detach())
                d_fake_loss = self.criterion(d_fake, fake_labels)

                d_loss = d_real_loss + d_fake_loss
                d_loss.backward()
                self.d_optimizer.step()

                # ---------------------
                # Train Generator
                # ---------------------
                self.g_optimizer.zero_grad()

                noise = torch.randn(current_batch_size, self.noise_dim).to(self.device)
                fake_data = self.generator(noise)
                d_fake = self.discriminator(fake_data)
                g_loss = self.criterion(d_fake, real_labels)

                g_loss.backward()
                self.g_optimizer.step()

                g_loss_epoch += g_loss.item()
                d_loss_epoch += d_loss.item()
                n_batches += 1

            if n_batches > 0:
                self.g_losses.append(g_loss_epoch / n_batches)
                self.d_losses.append(d_loss_epoch / n_batches)

            if verbose:
                print(
                    f"Epoch {epoch+1}/{epochs} done - "
                    f"D_loss: {self.d_losses[-1]:.4f}, G_loss: {self.g_losses[-1]:.4f}"
                )

    def generate(self, n_samples: int) -> np.ndarray:
        """
        Generate synthetic traffic data.

        Args:
            n_samples: number of samples to generate

        Returns:
            numpy array of shape (n_samples, 3) with [num_cars, num_trucks, num_pedestrians]
        """
        self.generator.eval()

        with torch.no_grad():
            noise = torch.randn(n_samples, self.noise_dim).to(self.device)
            fake_data = self.generator(noise)

            # Apply sigmoid to ensure [0, 1] range, then denormalize
            fake_data = torch.sigmoid(fake_data)
            fake_data = fake_data.cpu().numpy()

        # Denormalize and ensure non-negative integers
        generated = self._denormalize_data(fake_data)
        generated = np.round(generated).astype(int)
        generated = np.maximum(generated, 0)  # Ensure non-negative

        self.generator.train()
        return generated

    def save(self, path: str):
        """Save the trained GAN model."""
        torch.save(
            {
                "generator_state": self.generator.state_dict(),
                "discriminator_state": self.discriminator.state_dict(),
                "feature_stats": self.feature_stats,
                "noise_dim": self.noise_dim,
                "hidden_dim": self.hidden_dim,
            },
            path,
        )

    def load(self, path: str):
        """Load a trained GAN model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint["generator_state"])
        self.discriminator.load_state_dict(checkpoint["discriminator_state"])
        self.feature_stats = checkpoint["feature_stats"]
        self.noise_dim = checkpoint["noise_dim"]
        self.hidden_dim = checkpoint["hidden_dim"]
