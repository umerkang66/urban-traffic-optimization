"""
Traffic Data Augmentation using GAN

This module provides functionality to augment traffic data by:
1. Training a GAN on the original data distribution
2. Generating synthetic data points
3. Extending the time range with realistic traffic patterns
"""

import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime, timedelta
from typing import Tuple, Optional

from .gan_model import TrafficGAN


def load_traffic_data(filepath: str) -> pd.DataFrame:
    """Load and parse traffic data."""
    df = pd.read_csv(filepath)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def get_density_from_counts(
    num_cars: int, num_trucks: int, num_pedestrians: int
) -> str:
    """
    Determine traffic density based on vehicle counts.
    Mimics the logic used in the original data.
    """
    total_vehicles = num_cars + num_trucks
    total_entities = total_vehicles + num_pedestrians

    if total_vehicles >= 15 or total_entities >= 18:
        return "High"
    elif total_vehicles >= 5 or total_entities >= 7:
        return "Medium"
    else:
        return "Low"


def analyze_temporal_patterns(df: pd.DataFrame) -> dict:
    """
    Analyze temporal patterns in the data for realistic augmentation.
    """
    # Group by hour to understand traffic patterns (if data spans multiple hours)
    df["hour"] = df["timestamp"].dt.hour

    patterns = {
        "intersections": df["intersection_id"].unique().tolist(),
        "avg_cars": df["num_cars"].mean(),
        "std_cars": df["num_cars"].std(),
        "avg_trucks": df["num_trucks"].mean(),
        "std_trucks": df["num_trucks"].std(),
        "avg_pedestrians": df["num_pedestrians"].mean(),
        "std_pedestrians": df["num_pedestrians"].std(),
        "density_distribution": df["traffic_density"]
        .value_counts(normalize=True)
        .to_dict(),
    }

    return patterns


def generate_timestamps(
    start_time: datetime, end_time: datetime, n_intersections: int
) -> list:
    """
    Generate timestamps for the augmented data.
    Creates timestamps in batches (simulating snapshot of all intersections).
    """
    timestamps = []
    current_time = start_time

    # Each batch takes ~17 minutes to scan all intersections
    # Generate multiple batches to extend the time range
    time_per_intersection = timedelta(milliseconds=50)  # ~50ms per intersection

    while current_time < end_time:
        batch_timestamps = []
        for i in range(n_intersections):
            batch_timestamps.append(current_time + (time_per_intersection * i))

        timestamps.extend(batch_timestamps)
        # Move to next batch (5 minute intervals for time series)
        current_time += timedelta(minutes=5)

    return timestamps


def augment_traffic_data(
    input_path: str,
    output_path: str,
    target_duration_hours: float = 24.0,
    epochs: int = 1000,
    batch_size: int = 64,
    model_save_path: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Augment traffic data using GAN to extend the time range.

    Args:
        input_path: path to original vehicle_count_data.csv
        output_path: path to save augmented data
        target_duration_hours: target duration in hours (default: 24 hours)
        epochs: GAN training epochs
        batch_size: GAN training batch size
        model_save_path: optional path to save trained GAN model
        verbose: print progress

    Returns:
        DataFrame with augmented data
    """
    if verbose:
        print("=" * 50)
        print("Traffic Data Augmentation using GAN")
        print("=" * 50)

    # Load original data
    if verbose:
        print(f"\n[1/5] Loading original data from {input_path}")
    df_original = load_traffic_data(input_path)

    original_start = df_original["timestamp"].min()
    original_end = df_original["timestamp"].max()
    original_duration = (original_end - original_start).total_seconds() / 60

    if verbose:
        print(f"  - Original time range: {original_start} to {original_end}")
        print(f"  - Original duration: {original_duration:.1f} minutes")
        print(f"  - Original records: {len(df_original)}")

    # Analyze patterns
    if verbose:
        print("\n[2/5] Analyzing traffic patterns...")
    patterns = analyze_temporal_patterns(df_original)
    intersections = patterns["intersections"]
    n_intersections = len(intersections)

    if verbose:
        print(f"  - Unique intersections: {n_intersections}")
        print(f"  - Avg cars per intersection: {patterns['avg_cars']:.2f}")
        print(f"  - Density distribution: {patterns['density_distribution']}")

    # Prepare data for GAN
    feature_cols = ["num_cars", "num_trucks", "num_pedestrians"]
    training_data = df_original[feature_cols].values

    # Train GAN
    if verbose:
        print(f"\n[3/5] Training GAN ({epochs} epochs)...")

    gan = TrafficGAN(noise_dim=32, hidden_dim=128)
    gan.train(training_data, epochs=epochs, batch_size=batch_size, verbose=verbose)

    if model_save_path:
        gan.save(model_save_path)
        if verbose:
            print(f"  - Model saved to {model_save_path}")

    # Calculate how many new records we need
    # Target: extend from 17 minutes to target_duration_hours
    target_minutes = target_duration_hours * 60
    batches_needed = int(np.ceil(target_minutes / 5))  # 5-minute intervals
    total_records_needed = batches_needed * n_intersections

    # We'll keep original data and add new synthetic data
    synthetic_records_needed = total_records_needed - len(df_original)

    if verbose:
        print(f"\n[4/5] Generating synthetic data...")
        print(
            f"  - Target duration: {target_duration_hours} hours ({target_minutes} minutes)"
        )
        print(f"  - Batches needed: {batches_needed}")
        print(f"  - Total records needed: {total_records_needed}")
        print(f"  - Synthetic records to generate: {synthetic_records_needed}")

    # Generate synthetic features
    synthetic_features = gan.generate(synthetic_records_needed)

    # Generate timestamps starting after original data
    new_start_time = original_end + timedelta(minutes=5)
    new_end_time = original_start + timedelta(hours=target_duration_hours)

    # Create synthetic records
    synthetic_data = []
    current_time = new_start_time
    record_idx = 0

    while record_idx < synthetic_records_needed:
        # Create a batch for all intersections at current time
        batch_intersections = np.random.choice(
            intersections,
            size=min(n_intersections, synthetic_records_needed - record_idx),
            replace=False,
        )

        for i, intersection_id in enumerate(batch_intersections):
            if record_idx >= synthetic_records_needed:
                break

            num_cars = int(synthetic_features[record_idx, 0])
            num_trucks = int(synthetic_features[record_idx, 1])
            num_pedestrians = int(synthetic_features[record_idx, 2])

            # Apply time-of-day variation
            hour = current_time.hour
            # Rush hours (7-9 AM, 5-7 PM) have higher traffic
            if 7 <= hour <= 9 or 17 <= hour <= 19:
                traffic_multiplier = 1.3
            # Night hours (11 PM - 5 AM) have lower traffic
            elif hour >= 23 or hour <= 5:
                traffic_multiplier = 0.5
            else:
                traffic_multiplier = 1.0

            num_cars = int(num_cars * traffic_multiplier)
            num_trucks = int(num_trucks * traffic_multiplier)

            density = get_density_from_counts(num_cars, num_trucks, num_pedestrians)

            timestamp = current_time + timedelta(milliseconds=50 * i)

            synthetic_data.append(
                {
                    "timestamp": timestamp.isoformat(),
                    "intersection_id": intersection_id,
                    "num_cars": num_cars,
                    "num_trucks": num_trucks,
                    "num_pedestrians": num_pedestrians,
                    "traffic_density": density,
                }
            )

            record_idx += 1

        # Move to next time batch (5 minute intervals)
        current_time += timedelta(minutes=5)

    # Create DataFrame for synthetic data
    df_synthetic = pd.DataFrame(synthetic_data)

    # Combine original and synthetic data
    df_original["timestamp"] = df_original["timestamp"].dt.strftime(
        "%Y-%m-%dT%H:%M:%S.%f"
    )
    df_augmented = pd.concat([df_original, df_synthetic], ignore_index=True)

    # Sort by timestamp
    df_augmented["timestamp"] = pd.to_datetime(df_augmented["timestamp"])
    df_augmented = df_augmented.sort_values("timestamp").reset_index(drop=True)

    # Convert back to ISO format for saving
    df_augmented["timestamp"] = df_augmented["timestamp"].apply(lambda x: x.isoformat())

    # Save augmented data
    if verbose:
        print(f"\n[5/5] Saving augmented data to {output_path}")

    df_augmented.to_csv(output_path, index=False)

    # Summary
    augmented_start = pd.to_datetime(df_augmented["timestamp"].iloc[0])
    augmented_end = pd.to_datetime(df_augmented["timestamp"].iloc[-1])
    augmented_duration = (augmented_end - augmented_start).total_seconds() / 3600

    if verbose:
        print("\n" + "=" * 50)
        print("Augmentation Complete!")
        print("=" * 50)
        print(f"  - Augmented time range: {augmented_start} to {augmented_end}")
        print(f"  - Augmented duration: {augmented_duration:.2f} hours")
        print(f"  - Total records: {len(df_augmented)}")
        print(f"  - Original records: {len(df_original)}")
        print(f"  - Synthetic records: {len(df_synthetic)}")

    return df_augmented


def main():
    """Main entry point for command-line usage."""
    # Get the directory where this script is located
    augmentation_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.dirname(augmentation_dir)
    project_dir = os.path.dirname(src_dir)

    # Default paths
    default_input = os.path.join(src_dir, "vision", "vehicle_count_data.csv")
    default_output = os.path.join(src_dir, "vision", "vehicle_count_augmented_data.csv")
    default_model = os.path.join(augmentation_dir, "traffic_gan.pth")

    parser = argparse.ArgumentParser(description="Augment traffic data using GAN")
    parser.add_argument(
        "--input_path",
        type=str,
        default=default_input,
        help="Path to original vehicle_count_data.csv",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=default_output,
        help="Path to save augmented data",
    )
    parser.add_argument(
        "--duration_hours",
        type=float,
        default=24.0,
        help="Target duration in hours (default: 24)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="GAN training epochs (default: 1000)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Training batch size (default: 64)",
    )
    parser.add_argument(
        "--save_model",
        type=str,
        default=default_model,
        help="Path to save trained GAN model",
    )

    args = parser.parse_args()

    augment_traffic_data(
        input_path=args.input_path,
        output_path=args.output_path,
        target_duration_hours=args.duration_hours,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_save_path=args.save_model,
        verbose=True,
    )


if __name__ == "__main__":
    main()
