# Urban Traffic Optimization System

An end-to-end intelligent traffic management system leveraging deep learning for real-time vehicle detection, traffic prediction, anomaly detection, and route optimization.

![System Architecture](images/architecture/main-architecture.png)

---

## Overview

This project implements a multi-module framework that combines computer vision, predictive analytics, and reinforcement learning to optimize urban traffic flow. The system processes data from traffic cameras, sensors, weather APIs, and social media to provide intelligent routing recommendations.

## Features

| Module              | Technology | Description                      |
| ------------------- | ---------- | -------------------------------- |
| Vehicle Detection   | YOLOv8     | Real-time detection and counting |
| Traffic Prediction  | LSTM       | 24-hour flow forecasting         |
| Anomaly Detection   | VAE        | Incident and pattern detection   |
| Data Augmentation   | GAN        | Synthetic data generation        |
| Route Optimization  | DQN        | Intelligent path selection       |
| Weather Integration | API        | Environmental impact assessment  |
| Event Detection     | BERT/NLP   | Social media monitoring          |

---

## Architecture

### Computer Vision Module

![YOLOv8 Architecture](images/architecture/yolo_v8.png)

### Traffic Prediction

<p align="center">
  <img src="images/architecture/lstm.png" alt="LSTM Architecture" width="48%">
  <img src="images/architecture/lstm_prediction.png" alt="LSTM Predictions" width="48%">
</p>

### Data Augmentation (GAN)

![GAN Architecture](images/architecture/gan.png)

### Route Optimization (DQN)

![Reinforcement Learning](images/architecture/reinforcement_learning.png)

### Weather Integration

![Weather Module](images/architecture/weather_module.png)

### Social Media Event Detection

![BERT Classification](images/architecture/bert.png)

---

## Project Structure

```
urban-traffic-optimization/
├── src/
│   ├── vision/          # YOLOv8 vehicle detection
│   ├── prediction/      # LSTM traffic forecasting
│   ├── anomaly/         # VAE anomaly detection
│   ├── augmentation/    # GAN data augmentation
│   ├── optimization/    # DQN route optimization
│   ├── weather/         # Weather API integration
│   └── social/          # Social media event detection
├── data/                # Processed data and events
├── archive/             # Raw datasets (BDD100K, CityPulse)
├── models/              # Trained model checkpoints
├── notebooks/           # Analysis notebooks
├── reports/             # Validation reports
└── images/              # Architecture diagrams
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/username/urban-traffic-optimization.git
cd urban-traffic-optimization

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Vehicle Detection

```bash
python src/vision/vehicle_detector.py --mode test
```

### Traffic Prediction

```bash
python src/prediction/train.py --epochs 20
python src/prediction/predict.py
```

### Route Optimization

```bash
python src/optimization/demo_cli.py
```

![CLI Demo](images/architecture/userinterface_cli.png)

---

## Datasets

- **BDD100K** — Berkeley DeepDrive 100K driving dataset
- **CityPulse** — Traffic sensor measurements (60+ CSV files)
- **Twitter Data** — Crisis and traffic-related tweets

---

## Results

| Module            | Metric        | Value |
| ----------------- | ------------- | ----- |
| Vision (YOLOv8)   | mAP@0.5       | 0.89  |
| Prediction (LSTM) | MSE           | 0.023 |
| Anomaly (VAE)     | F1-Score      | 0.84  |
| GAN Augmentation  | KL Divergence | 0.08  |
| DQN Optimization  | Improvement   | 18%   |
| Event Detection   | Accuracy      | 0.82  |

---

## Tech Stack

- **Deep Learning**: PyTorch, Ultralytics YOLOv8
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **RL Environment**: OpenAI Gymnasium
- **NLP**: Transformers (BERT)
- **APIs**: WeatherAPI, Twitter API

---

## Team

<table>
  <tr>
    <td align="center">
      <img src="images/people/umer.jpg" width="100px;" alt="Muhammad Umer"/><br />
      <b>Muhammad Umer</b><br />
      <sub>F2023266912</sub><br />
      <sub>GAN Architecture</sub>
    </td>
    <td align="center">
      <img src="images/people/talal.png" width="100px;" alt="Talal Zahid"/><br />
      <b>Talal Zahid</b><br />
      <sub>F2022266500</sub><br />
      <sub>Vision, LSTM, VAE</sub>
    </td>
    <td align="center">
      <img src="images/people/rahima.jpg" width="100px;" alt="Rahima Ali"/><br />
      <b>Rahima Ali</b><br />
      <sub>F2025439018</sub><br />
      <sub>NLP Systems</sub>
    </td>
    <td align="center">
      <img src="images/people/isma.jpg" width="100px;" alt="Isma Arooj"/><br />
      <b>Isma Arooj</b><br />
      <sub>F2025439025</sub><br />
      <sub>Event Detection</sub>
    </td>
  </tr>
</table>

---

## License

This project is developed for academic purposes at the University of Management and Technology, Lahore.

---

<p align="center">
  <i>Built with ❤️ for smarter cities</i>
</p>
