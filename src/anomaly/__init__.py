"""
Module 3: Anomaly Detection (Safety Module)

Detects traffic anomalies (accidents, breakdowns, blockages) using a
Variational Autoencoder (VAE) that learns normal traffic patterns.

Components:
- VAE: Variational Autoencoder model for learning traffic patterns
- AnomalyDataset: Dataset loader for traffic data
- train_vae: Training function for the VAE
- AnomalyDetector: Inference class for detecting anomalies
- detect_all_anomalies: Comprehensive detection in both historical and predicted data

Input:
- From Module 1: vehicle_count_augmented_data.csv (historical, past 24h)
- From Module 2: traffic_predictions.csv (predicted, next 24h)

Output:
- anomaly_alerts.csv with columns:
  - timestamp
  - intersection_id
  - anomaly_type (accident/breakdown/blockage/surge)
  - confidence_score (0-1)
  - severity (low/medium/high)
  - source (historical/predicted)

Usage:
    # Training
    from anomaly import train_vae
    train_vae(data_dir='path/to/data', output_dir='path/to/models')

    # Detection
    from anomaly import AnomalyDetector, detect_all_anomalies
    detector = AnomalyDetector(model_dir='path/to/models')
    anomalies = detector.detect(data_path='path/to/data.csv')

    # Or detect all at once
    detect_all_anomalies(
        model_dir='path/to/models',
        historical_path='path/to/historical.csv',
        predicted_path='path/to/predictions.csv',
        output_path='path/to/anomaly_alerts.csv'
    )
"""

from .vae_model import VAE, Encoder, Decoder, vae_loss
from .dataset import AnomalyDataset, CombinedAnomalyDataset, load_data_for_training
from .train import train_vae
from .detect import AnomalyDetector, detect_all_anomalies

__all__ = [
    # Model
    "VAE",
    "Encoder",
    "Decoder",
    "vae_loss",
    # Dataset
    "AnomalyDataset",
    "CombinedAnomalyDataset",
    "load_data_for_training",
    # Training
    "train_vae",
    # Detection
    "AnomalyDetector",
    "detect_all_anomalies",
]
