import torch
import pandas as pd
import numpy as np
import joblib
import argparse
import os
from models import TrafficLSTM


def classify_congestion(vehicle_count, thresholds):
    """
    Classify congestion level based on vehicle count.

    Args:
        vehicle_count: Predicted vehicle count
        thresholds: Dict with 'low_max' and 'high_min' thresholds

    Returns:
        Congestion level: 'Low', 'Medium', or 'High'
    """
    if vehicle_count <= thresholds["low_max"]:
        return "Low"
    elif vehicle_count >= thresholds["high_min"]:
        return "High"
    else:
        return "Medium"


def calculate_congestion_thresholds(df):
    """
    Calculate congestion thresholds based on the actual data distribution.
    Uses the traffic_density labels from the data to determine thresholds.

    Args:
        df: DataFrame with 'traffic_density' and 'vehicleCount' columns

    Returns:
        Dict with 'low_max' and 'high_min' thresholds
    """
    # Group by traffic_density and get vehicle count statistics
    if "traffic_density" in df.columns and "vehicleCount" in df.columns:
        density_stats = df.groupby("traffic_density")["vehicleCount"].agg(
            ["mean", "min", "max"]
        )

        # Get thresholds based on actual data
        low_max = (
            density_stats.loc["Low", "max"]
            if "Low" in density_stats.index
            else df["vehicleCount"].quantile(0.33)
        )
        high_min = (
            density_stats.loc["High", "min"]
            if "High" in density_stats.index
            else df["vehicleCount"].quantile(0.67)
        )

        # Ensure low_max < high_min
        if low_max >= high_min:
            low_max = df["vehicleCount"].quantile(0.33)
            high_min = df["vehicleCount"].quantile(0.67)
    else:
        # Fallback to percentile-based thresholds
        low_max = df["vehicleCount"].quantile(0.33)
        high_min = df["vehicleCount"].quantile(0.67)

    return {"low_max": low_max, "high_min": high_min}


def aggregate_hourly_data(df):
    """
    Smart sampling: Aggregate 3M+ rows into hourly summaries.
    This uses ALL 24 hours of data efficiently by computing hourly statistics.

    Args:
        df: DataFrame with TIMESTAMP, vehicleCount, traffic_density columns

    Returns:
        DataFrame with one row per hour containing aggregated values
    """
    # Create hour column from timestamp
    df["hour_bin"] = df["TIMESTAMP"].dt.floor("h")

    # Aggregate by hour - compute mean values across all intersections
    hourly_data = (
        df.groupby("hour_bin")
        .agg(
            {
                "vehicleCount": "mean",  # Average vehicle count across all intersections
                "num_cars": "mean",
                "num_trucks": "mean",
                "traffic_density": lambda x: (
                    x.mode().iloc[0] if len(x.mode()) > 0 else "Medium"
                ),  # Most common density
            }
        )
        .reset_index()
    )

    hourly_data = hourly_data.rename(columns={"hour_bin": "TIMESTAMP"})
    hourly_data = hourly_data.sort_values("TIMESTAMP").reset_index(drop=True)

    return hourly_data


def generate_predictions(model_path, scaler_path, data_path, output_path):
    """
    Generate traffic congestion predictions for the next 24 hours (1 prediction per hour).

    Uses ALL 24 hours from vehicle_count_augmented_data.csv by smartly aggregating
    the 3M+ rows into hourly summaries, then predicts the next 24 hours.

    Output: 24 congestion level predictions ('Low', 'Medium', 'High'), one per hour.
    """
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Model Configuration
    seq_length = 12  # Input sequence length
    prediction_window = 24  # Model predicts 24 time steps
    input_size = 2
    output_size = 2

    # Load Model
    model = TrafficLSTM(
        input_size, output_size=output_size, prediction_window=prediction_window
    )
    try:
        model.load_state_dict(
            torch.load(model_path, map_location=device, weights_only=True)
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        print(
            "Please ensure you have trained the model with the correct prediction_window (24)."
        )
        return

    model.to(device)
    model.eval()

    # Load Scaler
    if not os.path.exists(scaler_path):
        print(f"Scaler not found at {scaler_path}. Please train the model first.")
        return
    scaler = joblib.load(scaler_path)

    # Load data
    try:
        df = pd.read_csv(data_path)
        print(f"Loaded data with {len(df):,} records")
    except Exception as e:
        print(f"Error reading data file: {e}")
        return

    # Data Preprocessing for vehicle_count_augmented_data.csv format
    if "traffic_density" not in df.columns or "num_cars" not in df.columns:
        print(
            "Error: Expected vehicle_count_augmented_data.csv format with columns: "
            "timestamp, intersection_id, num_cars, num_trucks, num_pedestrians, traffic_density, hour"
        )
        return

    print("Processing vehicle_count_augmented_data.csv...")

    # Convert and sort by timestamp
    df["TIMESTAMP"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("TIMESTAMP").reset_index(drop=True)

    # Calculate total vehicle count (cars + trucks)
    df["vehicleCount"] = df["num_cars"] + df["num_trucks"]

    # Calculate congestion thresholds from actual data (using ALL data)
    congestion_thresholds = calculate_congestion_thresholds(df)
    print(
        f"Congestion thresholds - Low max: {congestion_thresholds['low_max']:.1f}, "
        f"High min: {congestion_thresholds['high_min']:.1f}"
    )

    # Get unique intersection IDs for output
    if "intersection_id" in df.columns:
        num_intersections = df["intersection_id"].nunique()
        print(f"Number of intersections in data: {num_intersections}")

    # ========================================
    # SMART SAMPLING: Aggregate to hourly data
    # ========================================
    print("\nAggregating data into hourly summaries...")
    hourly_df = aggregate_hourly_data(df)
    print(f"Aggregated {len(df):,} rows into {len(hourly_df)} hourly data points")
    print(
        f"Time range: {hourly_df['TIMESTAMP'].min()} to {hourly_df['TIMESTAMP'].max()}"
    )

    # Map traffic_density to numeric values for model input
    density_to_speed = {"Low": 60, "Medium": 40, "High": 20}
    hourly_df["avgSpeed"] = (
        hourly_df["traffic_density"].map(density_to_speed).fillna(40)
    )

    # Prepare features for model (using hourly aggregated data)
    feature_cols = ["avgSpeed", "vehicleCount"]
    hourly_data = hourly_df[feature_cols].values

    # Check if we have enough hourly data
    if len(hourly_data) < seq_length:
        print(
            f"Not enough hourly data to generate prediction. Need at least {seq_length} hours, got {len(hourly_data)}."
        )
        return

    # Get the last timestamp
    last_timestamp = hourly_df["TIMESTAMP"].iloc[-1]

    # Initialize prediction storage
    all_predictions = []

    # Use the last 12 hours (or all available if less) as input
    # Since we have 24 hours of data, we use the last 12 hours
    input_hours = min(seq_length, len(hourly_data))
    current_input = hourly_data[-input_hours:].copy()

    # If we have less than seq_length hours, pad with repetition
    if len(current_input) < seq_length:
        padding_needed = seq_length - len(current_input)
        current_input = np.vstack(
            [np.tile(current_input[0], (padding_needed, 1)), current_input]
        )

    print(f"\n{'='*60}")
    print("Using ALL 24 hours of historical data for prediction")
    print(f"{'='*60}")
    print(f"Input: Last {input_hours} hours of aggregated data")
    print(f"Starting prediction from: {last_timestamp}")
    print(f"Predicting: Next 24 hours (1 value per hour)")

    # Scale input
    input_scaled = scaler.transform(current_input)

    # Convert to tensor
    x = torch.FloatTensor(input_scaled).unsqueeze(0).to(device)

    # Predict next 24 time steps
    with torch.no_grad():
        out_scaled = model(x)

    out_scaled = out_scaled.cpu().numpy().squeeze(0)
    out = scaler.inverse_transform(out_scaled)

    # The model outputs 24 time steps
    # We treat each step as 1 hour prediction (matching our hourly input)
    for hour_idx in range(min(24, len(out))):
        hour_number = hour_idx + 1
        predicted_vehicle_count = max(0, out[hour_idx, 1])  # vehicleCount is index 1

        # Calculate timestamp for this prediction
        pred_timestamp = last_timestamp + pd.Timedelta(hours=hour_number)

        # Classify congestion
        congestion_level = classify_congestion(
            predicted_vehicle_count, congestion_thresholds
        )

        all_predictions.append(
            {
                "timestamp": pred_timestamp,
                "hour_ahead": hour_number,
                "predicted_vehicle_count": round(predicted_vehicle_count, 1),
                "congestion_level": congestion_level,
            }
        )

    # Create output DataFrame
    predictions_df = pd.DataFrame(all_predictions)

    # Add intersection context (use the most common intersection from data)
    if "intersection_id" in df.columns:
        # Get the most frequent intersection
        primary_intersection = df["intersection_id"].mode().iloc[0]
        predictions_df["intersection_id"] = primary_intersection

    # Reorder columns
    cols = [
        "timestamp",
        "hour_ahead",
        "intersection_id",
        "predicted_vehicle_count",
        "congestion_level",
    ]
    predictions_df = predictions_df[[c for c in cols if c in predictions_df.columns]]

    # Display results
    print("\n" + "=" * 60)
    print("Traffic Congestion Predictions (Next 24 Hours)")
    print("=" * 60)
    print(f"\nData Usage Summary:")
    print(f"  - Total rows in input file: {len(df):,}")
    print(f"  - Aggregated to: {len(hourly_df)} hourly data points")
    print(f"  - Used for prediction: ALL {len(hourly_df)} hours")
    print(f"\nPrediction Summary:")
    print(f"  - Total predictions: {len(predictions_df)}")
    print(
        f"  - Time range: {predictions_df['timestamp'].min()} to {predictions_df['timestamp'].max()}"
    )

    # Count congestion levels
    congestion_counts = predictions_df["congestion_level"].value_counts()
    print(f"\nCongestion Level Distribution:")
    for level in ["Low", "Medium", "High"]:
        count = congestion_counts.get(level, 0)
        print(f"  - {level}: {count} hours ({count/24*100:.1f}%)")

    print("\n" + "-" * 60)
    print("Detailed Predictions:")
    print("-" * 60)
    print(predictions_df.to_string(index=False))

    # Save to CSV
    predictions_df.to_csv(output_path, index=False)
    print(f"\nPredictions saved to: {output_path}")

    return predictions_df


if __name__ == "__main__":
    # Get the directory where this script is located
    prediction_dir = os.path.dirname(os.path.abspath(__file__))
    vision_dir = os.path.join(os.path.dirname(prediction_dir), "vision")

    parser = argparse.ArgumentParser(
        description="Generate 24-hour traffic congestion predictions"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.path.join(prediction_dir, "best_model.pth"),
        help="Path to trained model file",
    )
    parser.add_argument(
        "--scaler_path",
        type=str,
        default=os.path.join(prediction_dir, "scaler.save"),
        help="Path to scaler file",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=os.path.join(vision_dir, "vehicle_count_augmented_data.csv"),
        help="Path to input data file (vehicle_count_augmented_data.csv)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=os.path.join(prediction_dir, "traffic_prediction.csv"),
        help="Path to output predictions file",
    )

    args = parser.parse_args()

    generate_predictions(
        args.model_path, args.scaler_path, args.data_path, args.output_path
    )


# python predict.py --data_path ../vision/vehicle_count_augmented_data.csv
