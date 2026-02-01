"""
Module 3: Anomaly Detection - Dataset Loader

Custom Dataset class for loading traffic data for VAE training and inference.
Handles both historical data (vehicle_count_augmented_data.csv) and
predicted data (traffic_predictions.csv).
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Optional, Union
import joblib


class AnomalyDataset(Dataset):
    """
    Dataset for traffic anomaly detection.

    Loads and preprocesses traffic data for VAE training/inference.
    Features: car_count, truck_count, pedestrian_count, hour
    """

    def __init__(
        self,
        data_path: str,
        data_type: str = "historical",  # "historical" or "predicted"
        scaler: Optional[MinMaxScaler] = None,
        fit_scaler: bool = True,
    ):
        """
        Args:
            data_path: Path to CSV file
            data_type: Type of data - "historical" or "predicted"
            scaler: Pre-fitted scaler (for inference)
            fit_scaler: Whether to fit scaler on this data
        """
        self.data_path = data_path
        self.data_type = data_type
        self.scaler = scaler if scaler is not None else MinMaxScaler()

        # Load and preprocess data
        self.df = self._load_data()
        self.features, self.timestamps, self.intersection_ids = self._preprocess()

        # Scale features
        if fit_scaler:
            self.features_scaled = self.scaler.fit_transform(self.features)
        else:
            self.features_scaled = self.scaler.transform(self.features)

        self.features_scaled = self.features_scaled.astype(np.float32)

    def _load_data(self) -> pd.DataFrame:
        """Load CSV data based on type."""
        df = pd.read_csv(self.data_path)

        if self.data_type == "historical":
            # Handle column name variations (num_cars vs car_count)
            column_mappings = {
                "num_cars": "car_count",
                "num_trucks": "truck_count",
                "num_pedestrians": "pedestrian_count",
            }
            for old_col, new_col in column_mappings.items():
                if old_col in df.columns and new_col not in df.columns:
                    df = df.rename(columns={old_col: new_col})

            required_cols = [
                "timestamp",
                "intersection_id",
                "car_count",
                "truck_count",
                "pedestrian_count",
            ]
            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(f"Missing required column: {col}")

        elif self.data_type == "predicted":
            # Expected columns: timestamp, hour_ahead, intersection_id, predicted_vehicle_count, congestion_level
            required_cols = ["timestamp", "intersection_id", "predicted_vehicle_count"]
            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(f"Missing required column: {col}")

        return df

    def _preprocess(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Preprocess data into features for VAE.

        Returns:
            features: numpy array of shape (n_samples, 4)
            timestamps: numpy array of timestamps
            intersection_ids: numpy array of intersection IDs
        """
        df = self.df.copy()

        # Parse timestamps
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        # Extract hour as temporal feature
        df["hour"] = df["timestamp"].dt.hour

        if self.data_type == "historical":
            # Features: car_count, truck_count, pedestrian_count, hour
            features = df[
                ["car_count", "truck_count", "pedestrian_count", "hour"]
            ].values

        elif self.data_type == "predicted":
            # For predicted data, we only have total vehicle count
            # Estimate breakdown based on typical ratios (80% cars, 15% trucks, 5% pedestrians)
            total_count = df["predicted_vehicle_count"].values
            car_count = total_count * 0.80
            truck_count = total_count * 0.15
            pedestrian_count = total_count * 0.05
            hour = df["hour"].values

            features = np.column_stack([car_count, truck_count, pedestrian_count, hour])

        timestamps = df["timestamp"].values
        intersection_ids = df["intersection_id"].values

        return features.astype(np.float32), timestamps, intersection_ids

    def __len__(self) -> int:
        return len(self.features_scaled)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.FloatTensor(self.features_scaled[idx])

    def get_scaler(self) -> MinMaxScaler:
        """Return the fitted scaler."""
        return self.scaler

    def get_metadata(self, idx: int) -> dict:
        """Get metadata for a specific sample."""
        return {
            "timestamp": self.timestamps[idx],
            "intersection_id": self.intersection_ids[idx],
            "original_features": self.features[idx],
        }

    def get_all_metadata(self) -> pd.DataFrame:
        """Get metadata for all samples as DataFrame."""
        return pd.DataFrame(
            {
                "timestamp": self.timestamps,
                "intersection_id": self.intersection_ids,
                "car_count": self.features[:, 0],
                "truck_count": self.features[:, 1],
                "pedestrian_count": self.features[:, 2],
                "hour": self.features[:, 3],
            }
        )


class CombinedAnomalyDataset:
    """
    Combines historical and predicted datasets for comprehensive anomaly detection.
    """

    def __init__(
        self,
        historical_path: str,
        predicted_path: str,
        scaler_path: Optional[str] = None,
    ):
        """
        Args:
            historical_path: Path to vehicle_count_augmented_data.csv
            predicted_path: Path to traffic_predictions.csv
            scaler_path: Path to pre-fitted scaler (optional)
        """
        self.historical_path = historical_path
        self.predicted_path = predicted_path

        # Load or create scaler
        if scaler_path and os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            fit_historical = False
        else:
            self.scaler = MinMaxScaler()
            fit_historical = True

        # Load historical data (fit scaler)
        self.historical_dataset = AnomalyDataset(
            historical_path,
            data_type="historical",
            scaler=self.scaler,
            fit_scaler=fit_historical,
        )

        # Load predicted data (use fitted scaler)
        self.predicted_dataset = AnomalyDataset(
            predicted_path,
            data_type="predicted",
            scaler=self.historical_dataset.get_scaler(),
            fit_scaler=False,
        )

    def get_historical_loader(
        self, batch_size: int = 256, shuffle: bool = True
    ) -> DataLoader:
        """Get DataLoader for historical data."""
        return DataLoader(
            self.historical_dataset, batch_size=batch_size, shuffle=shuffle
        )

    def get_predicted_loader(
        self, batch_size: int = 256, shuffle: bool = False
    ) -> DataLoader:
        """Get DataLoader for predicted data."""
        return DataLoader(
            self.predicted_dataset, batch_size=batch_size, shuffle=shuffle
        )

    def get_scaler(self) -> MinMaxScaler:
        """Return the fitted scaler."""
        return self.historical_dataset.get_scaler()

    def save_scaler(self, path: str):
        """Save the scaler for later use."""
        joblib.dump(self.get_scaler(), path)


def load_data_for_training(
    data_dir: str, batch_size: int = 256, train_split: float = 0.8
) -> Tuple[DataLoader, DataLoader, MinMaxScaler]:
    """
    Load historical data for VAE training.

    Args:
        data_dir: Directory containing vehicle_count_augmented_data.csv
        batch_size: Batch size for DataLoader
        train_split: Fraction of data for training

    Returns:
        train_loader: DataLoader for training
        val_loader: DataLoader for validation
        scaler: Fitted MinMaxScaler
    """
    # Find the data file
    data_path = os.path.join(data_dir, "vehicle_count_augmented_data.csv")
    if not os.path.exists(data_path):
        # Try parent directories
        alt_path = os.path.join(
            os.path.dirname(data_dir), "vision", "vehicle_count_augmented_data.csv"
        )
        if os.path.exists(alt_path):
            data_path = alt_path
        else:
            raise FileNotFoundError(
                f"Could not find vehicle_count_augmented_data.csv in {data_dir}"
            )

    # Load full dataset
    dataset = AnomalyDataset(data_path, data_type="historical", fit_scaler=True)

    # Split into train/val
    n_samples = len(dataset)
    n_train = int(n_samples * train_split)
    n_val = n_samples - n_train

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, dataset.get_scaler()


if __name__ == "__main__":
    # Test dataset loading
    import sys

    # Test with sample data path
    test_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    historical_path = os.path.join(
        test_dir, "vision", "vehicle_count_augmented_data.csv"
    )
    predicted_path = os.path.join(test_dir, "prediction", "traffic_predictions.csv")

    print(f"Looking for historical data at: {historical_path}")
    print(f"Looking for predicted data at: {predicted_path}")

    if os.path.exists(historical_path):
        print("\n--- Testing Historical Dataset ---")
        dataset = AnomalyDataset(historical_path, data_type="historical")
        print(f"Dataset size: {len(dataset)}")
        print(f"Sample shape: {dataset[0].shape}")
        print(f"Sample values: {dataset[0]}")

        metadata = dataset.get_metadata(0)
        print(f"Sample metadata: {metadata}")
    else:
        print(f"Historical data not found at {historical_path}")

    if os.path.exists(predicted_path):
        print("\n--- Testing Predicted Dataset ---")
        dataset = AnomalyDataset(predicted_path, data_type="predicted")
        print(f"Dataset size: {len(dataset)}")
        print(f"Sample shape: {dataset[0].shape}")
        print(f"Sample values: {dataset[0]}")
    else:
        print(f"Predicted data not found at {predicted_path}")
