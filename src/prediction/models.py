import torch
import torch.nn as nn


class TrafficLSTM(nn.Module):
    def __init__(
        self,
        input_size=2,
        hidden_size=64,
        num_layers=2,
        output_size=2,
        prediction_window=24,
    ):
        super(TrafficLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.prediction_window = prediction_window

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

        # We want to output 'prediction_window' steps of 'output_size' features
        # Flattening the output of the last time step to map to the window
        self.fc = nn.Linear(hidden_size, prediction_window * output_size)

    def forward(self, x):
        # x shape: (batch_size, seq_length, input_size)

        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagate LSTM
        out, _ = self.lstm(
            x, (h0, c0)
        )  # out: tensor of shape (batch_size, seq_length, hidden_size)

        # Decode the hidden state of the last time step
        out = out[:, -1, :]  # Take the last time step
        out = self.fc(out)  # Shape: (batch_size, prediction_window * output_size)

        # Reshape to (batch_size, prediction_window, output_size)
        out = out.reshape(x.size(0), self.prediction_window, -1)
        return out
