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


def generate_predictions(model_path, scaler_path, data_path, output_path):
    """
    Generate traffic congestion predictions for the next 24 hours (1 prediction per hour).

    Uses vehicle_count_augmented_data.csv and predicts congestion levels ('Low', 'Medium', 'High')
    based on predicted vehicle counts.
    """
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Model Configuration
    seq_length = 12  # Input sequence length (12 time steps = 1 hour at 5-min intervals)
    prediction_window = 24  # Model predicts 24 time steps (2 hours at 5-min intervals)
    input_size = 2
    output_size = 2

    # For 24-hour prediction, we need to make multiple predictions
    # Each model call predicts 2 hours, so we need 12 calls for 24 hours
    num_prediction_rounds = 12  # 12 rounds × 2 hours = 24 hours
    steps_per_hour = 12  # 12 × 5-min intervals = 1 hour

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
        print(f"Loaded data with {len(df)} records")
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

    # Map traffic_density to numeric values for model input
    # The model was trained on CityPulse data which has avgSpeed
    # We use the traffic_density to create a proxy speed value for model compatibility
    density_to_speed = {"Low": 60, "Medium": 40, "High": 20}
    df["avgSpeed"] = df["traffic_density"].map(density_to_speed).fillna(40)

    # Calculate congestion thresholds from actual data
    congestion_thresholds = calculate_congestion_thresholds(df)
    print(
        f"Congestion thresholds - Low max: {congestion_thresholds['low_max']:.1f}, "
        f"High min: {congestion_thresholds['high_min']:.1f}"
    )

    # Prepare features for model
    feature_cols = ["avgSpeed", "vehicleCount"]
    data = df[feature_cols].values

    # Check if we have enough data
    if len(data) < seq_length:
        print(
            f"Not enough data to generate prediction. Need at least {seq_length} points, got {len(data)}."
        )
        return

    # Get the last timestamp and intersection info
    last_timestamp = df["TIMESTAMP"].iloc[-1]

    # Get unique intersection IDs for output
    if "intersection_id" in df.columns:
        intersection_ids = df["intersection_id"].unique()
    else:
        intersection_ids = ["unknown"]

    # Initialize prediction storage
    all_predictions = []

    # Start with the last seq_length data points
    current_input = data[-seq_length:].copy()

    print(f"\nGenerating predictions for next 24 hours...")
    print(f"Starting from: {last_timestamp}")

    # Generate predictions iteratively
    for round_idx in range(num_prediction_rounds):
        # Scale input
        input_scaled = scaler.transform(current_input)

        # Convert to tensor
        x = torch.FloatTensor(input_scaled).unsqueeze(0).to(device)

        # Predict next 24 steps (2 hours)
        with torch.no_grad():
            out_scaled = model(x)

        out_scaled = out_scaled.cpu().numpy().squeeze(0)
        out = scaler.inverse_transform(out_scaled)

        # Extract hourly predictions (every 12th step represents 1 hour)
        # For each 2-hour prediction window, we get 2 hourly predictions
        for hour_offset in range(2):
            step_idx = hour_offset * steps_per_hour + (
                steps_per_hour - 1
            )  # End of hour
            if step_idx < len(out):
                hour_number = round_idx * 2 + hour_offset + 1
                if hour_number <= 24:
                    predicted_vehicle_count = max(
                        0, out[step_idx, 1]
                    )  # vehicleCount is index 1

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
                            "predicted_vehicle_count": round(
                                predicted_vehicle_count, 1
                            ),
                            "congestion_level": congestion_level,
                        }
                    )

        # Update input sequence for next round
        # Use the last prediction as input for the next round
        if round_idx < num_prediction_rounds - 1:
            # Shift window: remove first prediction_window steps, add new predictions
            current_input = np.vstack([current_input[prediction_window:], out])[
                -seq_length:
            ]

    # Create output DataFrame
    predictions_df = pd.DataFrame(all_predictions)

    # Add intersection context (use the most common intersection from recent data)
    if len(intersection_ids) > 0:
        # Get the most frequent intersection in recent data
        recent_intersections = df["intersection_id"].tail(100).mode()
        primary_intersection = (
            recent_intersections.iloc[0]
            if len(recent_intersections) > 0
            else intersection_ids[0]
        )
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


# python src/prediction/predict.py --data_path src/vision/vehicle_count_augmented_data.csv
