import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import os
import argparse
from data_loader import TrafficDataset
from models import TrafficLSTM
import joblib


def get_prediction_dir():
    return os.path.dirname(os.path.abspath(__file__))


def train_model(data_dir, epochs=20, batch_size=32, learning_rate=0.001):
    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    seq_length = 12  # 60 minutes history (assuming 5 min intervals)
    prediction_window = 24  # Predict next 120 minutes (2 hours)
    input_size = 2  # avgSpeed, vehicleCount
    output_size = 2

    # Load Data
    print("Loading data...")
    dataset = TrafficDataset(
        data_dir, seq_length=seq_length, prediction_window=prediction_window
    )

    # Temporal Split (using last 20% for validation is better for time series,
    # but for simplicity random_split in this quick prototype, or manual index split)
    # Let's do a manual split to respect time order
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    # NOTE: Subset doesn't preserve order if we just used random_split.
    # But Dataset.X is ordered by time if the files were read effectively.
    # We will slice manually.

    train_dataset = torch.utils.data.Subset(dataset, range(0, train_size))
    val_dataset = torch.utils.data.Subset(dataset, range(train_size, len(dataset)))

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False
    )  # Shuffle False for time series (often preferred, but for pure mapping learning shuffle is ok. Let's keep False for 'stateful' feel, though model is stateless)
    # Actually, if the samples are independent windows, shuffling is fine and good for SGD.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Model Init
    model = TrafficLSTM(
        input_size=input_size,
        output_size=output_size,
        prediction_window=prediction_window,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training Loop
    print("Starting training...")
    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        print(
            f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                model.state_dict(), os.path.join(get_prediction_dir(), "best_model.pth")
            )
            print("Saved best model.")

    # Save the scaler for inference
    import joblib

    joblib.dump(dataset.get_scaler(), os.path.join(get_prediction_dir(), "scaler.save"))
    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default=r"../../archive/citypulse",
        help="Path to citypulse data",
    )
    args = parser.parse_args()

    # Adjust path if running from src/prediction
    if not os.path.exists(args.data_dir):
        # Try absolute path based on workspace
        args.data_dir = r"d:\Workspace\datascience-projects\urban-traffic-optimization\archive\citypulse"

    train_model(args.data_dir, epochs=10)


# python src/prediction/train.py --data_dir archive/citypulse
