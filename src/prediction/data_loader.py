import os
import glob
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import numpy as np

class TrafficDataset(Dataset):
    def __init__(self, data_dir, seq_length=12, prediction_window=6, max_files=100):
        """
        Args:
            data_dir (str): Path to the directory containing CityPulse CSV files.
            seq_length (int): Number of past time steps to use as input (default 12 steps = 60 mins if 5 min interval).
            prediction_window (int): Number of future steps to predict.
            max_files (int): Maximum number of files to load to strictly bound memory usage.
        """
        self.seq_length = seq_length
        self.prediction_window = prediction_window
        self.data_dir = data_dir
        self.feature_cols = ['avgSpeed', 'vehicleCount']
        self.scaler = MinMaxScaler()
        
        # 1. Get all file paths
        all_files = glob.glob(os.path.join(self.data_dir, "*.csv"))
        if not all_files:
            raise RuntimeError("No valid CSV files found in the specified directory.")
            
        print(f"Found {len(all_files)} files. Using first {max_files} files to enable memory-safe training.")
        all_files = all_files[:max_files]
        
        # 2. Fit Scaler (using a sample to save memory/time if specific, here we use up to 100 files)
        print("Fitting scaler...")
        sample_files = all_files[:100]
        sample_data = []
        for f in sample_files:
            df = self._load_single_file(f)
            if df is not None:
                sample_data.append(df[self.feature_cols].values)
        
        if sample_data:
            full_sample = np.vstack(sample_data)
            self.scaler.fit(full_sample)
        else:
            raise RuntimeError("Could not load any data to fit scaler.")
            
        # 3. Create Sequences
        print("Creating sequences from all files...")
        xs_list, ys_list = [], []
        
        # Use all files for training
        for f in all_files:
            df = self._load_single_file(f)
            if df is None:
                continue
            
            # Scale data
            data = self.scaler.transform(df[self.feature_cols].values)
            
            # Create sequences for this specific file/sensor
            x, y = self._create_sequences(data)
            if len(x) > 0:
                xs_list.append(x)
                ys_list.append(y)
        
        if not xs_list:
             raise RuntimeError("No valid sequences created.")

        self.X = np.concatenate(xs_list)
        self.y = np.concatenate(ys_list)
        
        print(f"Dataset loaded. Total sequences: {len(self.X)}")

    def _load_single_file(self, filename):
        try:
            df = pd.read_csv(filename)
            # Keep relevant columns
            if 'TIMESTAMP' in df.columns and 'avgSpeed' in df.columns and 'vehicleCount' in df.columns:
                    df = df[['TIMESTAMP', 'avgSpeed', 'vehicleCount']]
                    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])
                    df = df.sort_values('TIMESTAMP')
                    return df
        except Exception as e:
            print(f"Error loading {filename}: {e}")
        return None

    def _create_sequences(self, data):
        xs, ys = [], []
        # Create sequences
        # Iterate up to data length minus sequence length minus prediction window
        # We need at least seq_length + prediction_window points to create one sample
        if len(data) <= self.seq_length + self.prediction_window:
            return np.array(xs), np.array(ys)

        for i in range(len(data) - self.seq_length - self.prediction_window):
            x = data[i:(i + self.seq_length)]
            # Predict the sequence of next 'prediction_window' steps
            y = data[(i + self.seq_length):(i + self.seq_length + self.prediction_window)]
            xs.append(x)
            ys.append(y)
            
        return np.array(xs), np.array(ys)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.X[idx]), torch.FloatTensor(self.y[idx])

    def get_scaler(self):
        return self.scaler
