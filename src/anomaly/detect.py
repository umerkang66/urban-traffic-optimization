"""
Module 3: Anomaly Detection - Detection Script

Detect anomalies in traffic data using the trained VAE model.
Classifies anomalies into types (accident, breakdown, blockage, surge)
and assigns severity levels.

Output:
    - anomaly_alerts_historical.csv (past 24h anomalies)
    - anomaly_alerts_predicted.csv (next 24h predicted anomalies)
For downstream modules (Route Optimization, Traffic Lights)
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
import torch
import joblib
from datetime import datetime
from typing import Optional, Tuple
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anomaly.vae_model import VAE
from anomaly.dataset import AnomalyDataset


class AnomalyDetector:
    """
    Anomaly detector using trained VAE model.

    Classifies anomalies based on traffic patterns:
    - accident: Sudden drop in traffic flow (vehicles stuck)
    - breakdown: Localized congestion spike at single point
    - blockage: Unusually low flow in typically busy area
    - surge: Unexpected traffic spike (event, emergency)
    """

    def __init__(self, model_dir: str, device: Optional[str] = None):
        """
        Args:
            model_dir: Directory containing trained model artifacts
            device: Device to use ('cuda' or 'cpu')
        """
        self.model_dir = model_dir
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Load config
        config_path = os.path.join(model_dir, "config.json")
        with open(config_path, "r") as f:
            self.config = json.load(f)

        self.threshold = self.config["threshold"]
        self.error_mean = self.config["error_mean"]
        self.error_std = self.config["error_std"]

        # Load model
        self.model = VAE(
            input_dim=self.config["input_dim"],
            hidden_dims=self.config["hidden_dims"],
            latent_dim=self.config["latent_dim"],
        ).to(self.device)

        checkpoint = torch.load(
            os.path.join(model_dir, "vae_best.pth"), map_location=self.device
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # Load scaler
        self.scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))

    def _classify_anomaly(
        self, original_features: np.ndarray, reconstruction_error: float, hour: int
    ) -> Tuple[str, float, str]:
        """
        Classify anomaly type based on traffic patterns.

        Args:
            original_features: [car_count, truck_count, pedestrian_count, hour]
            reconstruction_error: VAE reconstruction error
            hour: Hour of day

        Returns:
            anomaly_type: Type of anomaly
            confidence: Confidence score (0-1)
            severity: Severity level (low/medium/high)
        """
        car_count = original_features[0]
        truck_count = original_features[1]
        pedestrian_count = original_features[2]
        total_vehicles = car_count + truck_count

        # Calculate how many standard deviations above threshold
        z_score = (reconstruction_error - self.error_mean) / self.error_std

        # Confidence based on how far above threshold
        confidence = min(
            1.0, (reconstruction_error - self.threshold) / self.threshold + 0.5
        )

        # Determine severity based on z-score
        if z_score > 4:
            severity = "high"
        elif z_score > 2.5:
            severity = "medium"
        else:
            severity = "low"

        # Classify anomaly type based on traffic patterns
        # Rush hours: 7-9 AM and 5-7 PM
        is_rush_hour = (7 <= hour <= 9) or (17 <= hour <= 19)

        # Night hours: 11 PM - 5 AM
        is_night = (hour >= 23) or (hour <= 5)

        # Classify based on vehicle counts and patterns
        if total_vehicles < 2 and not is_night:
            # Very low traffic during non-night hours
            anomaly_type = "blockage"
        elif total_vehicles > 30 and is_night:
            # Very high traffic during night
            anomaly_type = "surge"
        elif truck_count > car_count * 0.5 and total_vehicles > 15:
            # Unusual truck ratio with high volume - possible accident
            anomaly_type = "accident"
        elif car_count > 25 and not is_rush_hour:
            # High car count outside rush hour
            anomaly_type = "surge"
        elif total_vehicles > 20 and pedestrian_count < 1:
            # High vehicle count but no pedestrians - possible breakdown/incident
            anomaly_type = "breakdown"
        elif z_score > 3:
            # Very high deviation - likely accident
            anomaly_type = "accident"
        else:
            # Default to breakdown for moderate anomalies
            anomaly_type = "breakdown"

        return anomaly_type, round(confidence, 3), severity

    def detect(
        self,
        data_path: str,
        data_type: str = "historical",
        output_path: Optional[str] = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Detect anomalies in traffic data.

        Args:
            data_path: Path to CSV data file
            data_type: "historical" or "predicted"
            output_path: Path to save anomaly_alerts.csv
            verbose: Print progress

        Returns:
            DataFrame with detected anomalies
        """
        if verbose:
            print(f"Loading {data_type} data from: {data_path}")

        # Load dataset
        dataset = AnomalyDataset(
            data_path, data_type=data_type, scaler=self.scaler, fit_scaler=False
        )

        if verbose:
            print(f"Total samples: {len(dataset)}")

        # Get metadata
        metadata = dataset.get_all_metadata()

        # Compute reconstruction errors
        if verbose:
            print("Computing reconstruction errors...")

        all_errors = []
        batch_size = 1024

        with torch.no_grad():
            for i in tqdm(range(0, len(dataset), batch_size), disable=not verbose):
                batch_indices = range(i, min(i + batch_size, len(dataset)))
                batch = torch.stack([dataset[j] for j in batch_indices]).to(self.device)
                errors = self.model.reconstruction_error(batch)
                all_errors.extend(errors.cpu().numpy())

        all_errors = np.array(all_errors)
        metadata["reconstruction_error"] = all_errors

        # Identify anomalies (above threshold)
        anomaly_mask = all_errors > self.threshold
        n_anomalies = anomaly_mask.sum()

        if verbose:
            print(
                f"Detected {n_anomalies} anomalies ({n_anomalies/len(dataset)*100:.2f}%)"
            )

        if n_anomalies == 0:
            if verbose:
                print("No anomalies detected.")
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "intersection_id",
                    "anomaly_type",
                    "confidence_score",
                    "severity",
                    "source",
                    "car_count",
                    "truck_count",
                    "pedestrian_count",
                    "reconstruction_error",
                ]
            )

        # Extract anomaly records
        anomaly_df = metadata[anomaly_mask].copy()

        # Classify each anomaly
        if verbose:
            print("Classifying anomalies...")

        anomaly_types = []
        confidences = []
        severities = []

        for idx, row in tqdm(
            anomaly_df.iterrows(), total=len(anomaly_df), disable=not verbose
        ):
            original_features = np.array(
                [
                    row["car_count"],
                    row["truck_count"],
                    row["pedestrian_count"],
                    row["hour"],
                ]
            )

            atype, conf, sev = self._classify_anomaly(
                original_features, row["reconstruction_error"], int(row["hour"])
            )

            anomaly_types.append(atype)
            confidences.append(conf)
            severities.append(sev)

        anomaly_df["anomaly_type"] = anomaly_types
        anomaly_df["confidence_score"] = confidences
        anomaly_df["severity"] = severities
        anomaly_df["source"] = data_type

        # Select and order columns for output
        output_columns = [
            "timestamp",
            "intersection_id",
            "anomaly_type",
            "confidence_score",
            "severity",
            "source",
            "car_count",
            "truck_count",
            "pedestrian_count",
            "reconstruction_error",
        ]
        anomaly_df = anomaly_df[output_columns]

        # Sort by severity and confidence
        severity_order = {"high": 0, "medium": 1, "low": 2}
        anomaly_df["severity_rank"] = anomaly_df["severity"].map(severity_order)
        anomaly_df = anomaly_df.sort_values(
            ["severity_rank", "confidence_score"], ascending=[True, False]
        ).drop("severity_rank", axis=1)

        # Summary statistics
        if verbose:
            print("\nAnomaly Summary:")
            print(f"  Total anomalies: {len(anomaly_df)}")
            print(f"\n  By type:")
            for atype, count in anomaly_df["anomaly_type"].value_counts().items():
                print(f"    {atype}: {count}")
            print(f"\n  By severity:")
            for sev, count in anomaly_df["severity"].value_counts().items():
                print(f"    {sev}: {count}")

        # Save output
        if output_path:
            anomaly_df.to_csv(output_path, index=False)
            if verbose:
                print(f"\nSaved anomaly alerts to: {output_path}")

        return anomaly_df


def detect_all_anomalies(
    model_dir: str,
    historical_path: str,
    predicted_path: str,
    output_dir: str,
    verbose: bool = True,
) -> dict:
    """
    Detect anomalies in both historical and predicted data.

    Args:
        model_dir: Directory containing trained VAE model
        historical_path: Path to vehicle_count_augmented_data.csv
        predicted_path: Path to traffic_predictions.csv
        output_dir: Directory to save anomaly alert files
        verbose: Print progress

    Returns:
        Dictionary with 'historical' and 'predicted' DataFrames
    """
    detector = AnomalyDetector(model_dir)
    results = {"historical": None, "predicted": None}

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Detect in historical data (past 24 hours)
    if os.path.exists(historical_path):
        if verbose:
            print("=" * 50)
            print("DETECTING ANOMALIES IN HISTORICAL DATA (Past 24h)")
            print("=" * 50)

        historical_output = os.path.join(output_dir, "anomaly_alerts_historical.csv")
        historical_anomalies = detector.detect(
            historical_path,
            data_type="historical",
            output_path=historical_output,
            verbose=verbose,
        )
        results["historical"] = historical_anomalies
    else:
        if verbose:
            print(f"Historical data not found: {historical_path}")

    # Detect in predicted data (next 24 hours)
    if os.path.exists(predicted_path):
        if verbose:
            print("\n" + "=" * 50)
            print("DETECTING ANOMALIES IN PREDICTED DATA (Next 24h)")
            print("=" * 50)

        predicted_output = os.path.join(output_dir, "anomaly_alerts_predicted.csv")
        predicted_anomalies = detector.detect(
            predicted_path,
            data_type="predicted",
            output_path=predicted_output,
            verbose=verbose,
        )
        results["predicted"] = predicted_anomalies
    else:
        if verbose:
            print(f"Predicted data not found: {predicted_path}")

    # Print summary
    if verbose:
        print("\n" + "=" * 50)
        print("ANOMALY DETECTION SUMMARY")
        print("=" * 50)
        total = 0
        if results["historical"] is not None:
            hist_count = len(results["historical"])
            total += hist_count
            print(f"Historical anomalies (past 24h): {hist_count}")
            print(
                f"  Saved to: {os.path.join(output_dir, 'anomaly_alerts_historical.csv')}"
            )
        if results["predicted"] is not None:
            pred_count = len(results["predicted"])
            total += pred_count
            print(f"Predicted anomalies (next 24h): {pred_count}")
            print(
                f"  Saved to: {os.path.join(output_dir, 'anomaly_alerts_predicted.csv')}"
            )
        print(f"\nTotal anomalies: {total}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Detect traffic anomalies using trained VAE"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
        help="Directory containing trained model",
    )
    parser.add_argument(
        "--historical-path",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "vision",
            "vehicle_count_augmented_data.csv",
        ),
        help="Path to historical data (vehicle_count_augmented_data.csv)",
    )
    parser.add_argument(
        "--predicted-path",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "prediction",
            "traffic_prediction.csv",
        ),
        help="Path to predicted data (traffic_prediction.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.dirname(os.path.abspath(__file__)),
        help="Directory to save anomaly alert files",
    )
    parser.add_argument(
        "--historical-only", action="store_true", help="Only process historical data"
    )
    parser.add_argument(
        "--predicted-only", action="store_true", help="Only process predicted data"
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress output")

    args = parser.parse_args()

    if args.historical_only:
        detector = AnomalyDetector(args.model_dir)
        output_path = os.path.join(args.output_dir, "anomaly_alerts_historical.csv")
        detector.detect(
            args.historical_path,
            data_type="historical",
            output_path=output_path,
            verbose=not args.quiet,
        )
    elif args.predicted_only:
        detector = AnomalyDetector(args.model_dir)
        output_path = os.path.join(args.output_dir, "anomaly_alerts_predicted.csv")
        detector.detect(
            args.predicted_path,
            data_type="predicted",
            output_path=output_path,
            verbose=not args.quiet,
        )
    else:
        detect_all_anomalies(
            model_dir=args.model_dir,
            historical_path=args.historical_path,
            predicted_path=args.predicted_path,
            output_dir=args.output_dir,
            verbose=not args.quiet,
        )


if __name__ == "__main__":
    main()

# python ./detect.py
# python ./detect.py --historical-only
# python -m anomaly.detect
