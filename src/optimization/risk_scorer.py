"""
Risk Scorer for Smart Route Advisor
====================================
Aggregates risk signals from all modules (Weather, Anomaly, Social, LSTM)
to compute per-road-segment risk scores for route optimization.
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# Project root for imports
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class RiskFactors:
    """Risk factors for a road segment."""

    segment_id: str

    # Individual risk components (0.0 to 1.0)
    anomaly_risk: float = 0.0
    social_event_risk: float = 0.0
    weather_risk: float = 0.0
    congestion_risk: float = 0.0

    # Details for explainability
    anomaly_type: Optional[str] = None
    anomaly_confidence: float = 0.0
    event_type: Optional[str] = None
    event_description: Optional[str] = None
    weather_condition: Optional[str] = None
    congestion_level: Optional[str] = None
    predicted_delay_min: float = 0.0

    # Computed values
    _total_risk: float = field(default=0.0, init=False)
    _time_multiplier: float = field(default=1.0, init=False)

    def __post_init__(self):
        self._compute_total_risk()

    def _compute_total_risk(self):
        """Compute weighted total risk score."""
        # Weights for each risk factor
        weights = {
            "anomaly": 0.35,  # Accidents/incidents are critical
            "social_event": 0.25,  # Protests/events cause major disruption
            "weather": 0.15,  # Weather affects driving conditions
            "congestion": 0.25,  # Predicted congestion from LSTM
        }

        self._total_risk = (
            weights["anomaly"] * self.anomaly_risk
            + weights["social_event"] * self.social_event_risk
            + weights["weather"] * self.weather_risk
            + weights["congestion"] * self.congestion_risk
        )

        # Time multiplier based on risk (higher risk = longer travel time)
        # Maps risk 0-1 to multiplier 1.0-3.0
        self._time_multiplier = 1.0 + (self._total_risk * 2.0)

    @property
    def total_risk(self) -> float:
        return self._total_risk

    @property
    def time_multiplier(self) -> float:
        return self._time_multiplier

    @property
    def risk_level(self) -> str:
        """Categorize risk level for display."""
        if self._total_risk < 0.2:
            return "LOW"
        elif self._total_risk < 0.5:
            return "MEDIUM"
        elif self._total_risk < 0.75:
            return "HIGH"
        else:
            return "CRITICAL"

    def get_risk_summary(self) -> Dict:
        """Get summary for explainability."""
        factors = []
        if self.anomaly_risk > 0.1:
            factors.append(
                {
                    "type": "anomaly",
                    "risk": self.anomaly_risk,
                    "detail": (
                        f"{self.anomaly_type} detected"
                        if self.anomaly_type
                        else "Anomaly detected"
                    ),
                    "confidence": self.anomaly_confidence,
                }
            )
        if self.social_event_risk > 0.1:
            factors.append(
                {
                    "type": "social_event",
                    "risk": self.social_event_risk,
                    "detail": self.event_description or f"{self.event_type} reported",
                    "confidence": 0.8,
                }
            )
        if self.weather_risk > 0.1:
            factors.append(
                {
                    "type": "weather",
                    "risk": self.weather_risk,
                    "detail": (
                        f"Weather: {self.weather_condition}"
                        if self.weather_condition
                        else "Adverse weather"
                    ),
                    "confidence": 0.9,
                }
            )
        if self.congestion_risk > 0.1:
            factors.append(
                {
                    "type": "congestion",
                    "risk": self.congestion_risk,
                    "detail": f"Predicted {self.congestion_level} congestion (+{self.predicted_delay_min:.0f} min)",
                    "confidence": 0.85,
                }
            )

        return {
            "segment_id": self.segment_id,
            "total_risk": round(self._total_risk, 3),
            "risk_level": self.risk_level,
            "time_multiplier": round(self._time_multiplier, 2),
            "factors": factors,
        }


class RiskScorer:
    """
    Aggregates risk signals from all modules to score road segments.
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = Path(data_dir) if data_dir else PROJECT_ROOT / "data"
        self.src_dir = PROJECT_ROOT / "src"

        # Cached data from modules
        self._anomaly_data: Optional[pd.DataFrame] = None
        self._social_events: Optional[List[Dict]] = None
        self._lstm_predictions: Optional[pd.DataFrame] = None
        self._weather_impact: Optional[Dict] = None

        # Mapping from locations to road segments (simplified)
        self._location_to_segments = self._build_location_mapping()

    def _build_location_mapping(self) -> Dict[str, List[str]]:
        """Map location names/coordinates to road segment IDs."""
        # This maps intersection names and areas to affected road segments
        return {
            # Intersection-based mapping
            "UMT": ["SEG_01", "SEG_04", "SEG_13", "SEG_27"],
            "Johar Town": ["SEG_01", "SEG_04", "SEG_13"],
            "Faisal Town": ["SEG_01", "SEG_02", "SEG_16"],
            "Model Town": ["SEG_02", "SEG_03", "SEG_19", "SEG_29"],
            "Liberty": ["SEG_06", "SEG_07", "SEG_28"],
            "Mall Road": ["SEG_08", "SEG_09", "SEG_28"],
            "Data Darbar": ["SEG_10", "SEG_12", "SEG_23", "SEG_30"],
            "Railway Station": ["SEG_09", "SEG_10", "SEG_11"],
            "Anarkali": ["SEG_11", "SEG_12"],
            "Canal Road": ["SEG_13", "SEG_14", "SEG_18"],
            "DHA": ["SEG_15", "SEG_27"],
            "Gulberg": ["SEG_05", "SEG_06", "SEG_24", "SEG_25"],
            "Jail Road": ["SEG_07", "SEG_08", "SEG_24", "SEG_29"],
            "Garden Town": ["SEG_16", "SEG_17", "SEG_25"],
            "Cavalry": ["SEG_04", "SEG_05", "SEG_26"],
            "Packages Mall": ["SEG_03", "SEG_20"],
            "Thokar": ["SEG_14", "SEG_15"],
            "Walton": ["SEG_17", "SEG_18", "SEG_26"],
            "Shahdara": ["SEG_22", "SEG_30"],
            "GT Road": ["SEG_21", "SEG_22", "SEG_23"],
            "Ring Road": ["SEG_19", "SEG_20"],
            # Generic terms
            "Main Boulevard": ["SEG_05", "SEG_06"],
            "Ferozepur Road": ["SEG_02", "SEG_03"],
        }

    def _find_segments_for_location(self, location: str) -> List[str]:
        """Find road segments affected by a location mention."""
        if not location:
            return []

        location_lower = location.lower()
        affected_segments = set()

        for key, segments in self._location_to_segments.items():
            if key.lower() in location_lower or location_lower in key.lower():
                affected_segments.update(segments)

        return list(affected_segments)

    def load_anomaly_data(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """Load anomaly alerts from VAE classifier."""
        if filepath is None:
            # Try predicted anomalies first, then historical
            predicted_path = self.src_dir / "anomaly" / "anomaly_alerts_predicted.csv"
            historical_path = self.src_dir / "anomaly" / "anomaly_alerts_historical.csv"

            if predicted_path.exists():
                filepath = predicted_path
            elif historical_path.exists():
                filepath = historical_path
            else:
                self._anomaly_data = pd.DataFrame()
                return self._anomaly_data

        try:
            self._anomaly_data = pd.read_csv(filepath)
            if "timestamp" in self._anomaly_data.columns:
                self._anomaly_data["timestamp"] = pd.to_datetime(
                    self._anomaly_data["timestamp"]
                )
        except Exception as e:
            print(f"Warning: Could not load anomaly data: {e}")
            self._anomaly_data = pd.DataFrame()

        return self._anomaly_data

    def load_social_events(self, filepath: Optional[str] = None) -> List[Dict]:
        """Load social media events from BERT classifier."""
        if filepath is None:
            filepath = self.data_dir / "events.json"

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                self._social_events = json.load(f)
        except Exception as e:
            print(f"Warning: Could not load social events: {e}")
            self._social_events = []

        return self._social_events

    def load_lstm_predictions(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """Load traffic predictions from LSTM model."""
        if filepath is None:
            filepath = self.src_dir / "prediction" / "traffic_prediction.csv"

        try:
            self._lstm_predictions = pd.read_csv(filepath)
            if "timestamp" in self._lstm_predictions.columns:
                self._lstm_predictions["timestamp"] = pd.to_datetime(
                    self._lstm_predictions["timestamp"]
                )
        except Exception as e:
            print(f"Warning: Could not load LSTM predictions: {e}")
            self._lstm_predictions = pd.DataFrame()

        return self._lstm_predictions

    def set_weather_impact(self, weather_data: Dict):
        """Set weather impact data (from WeatherService.get_impact())."""
        self._weather_impact = weather_data

    def load_all_data(self):
        """Load data from all modules."""
        self.load_anomaly_data()
        self.load_social_events()
        self.load_lstm_predictions()

    def _get_anomaly_risk(
        self, segment_id: str, current_time: datetime
    ) -> Tuple[float, Optional[str], float]:
        """Get anomaly risk for a segment."""
        if self._anomaly_data is None or self._anomaly_data.empty:
            return 0.0, None, 0.0

        # Find anomalies affecting this segment
        risk = 0.0
        anomaly_type = None
        confidence = 0.0

        for _, row in self._anomaly_data.iterrows():
            location = row.get("location", "")
            affected_segments = self._find_segments_for_location(location)

            if (
                segment_id in affected_segments
                or segment_id.replace("_R", "") in affected_segments
            ):
                # Check if anomaly is recent (within 2 hours)
                if "timestamp" in row:
                    time_diff = abs(
                        (current_time - row["timestamp"]).total_seconds() / 3600
                    )
                    if time_diff > 2:
                        continue

                # Map anomaly type to risk
                atype = row.get("anomaly_type", "unknown")
                severity = row.get("severity", "medium")
                conf = row.get("confidence_score", 0.7)

                type_risk = {
                    "accident": 0.95,
                    "breakdown": 0.6,
                    "blockage": 0.85,
                    "surge": 0.4,
                }.get(atype, 0.5)

                severity_mult = {"low": 0.6, "medium": 0.8, "high": 1.0}.get(
                    severity, 0.8
                )

                segment_risk = type_risk * severity_mult * conf
                if segment_risk > risk:
                    risk = segment_risk
                    anomaly_type = atype
                    confidence = conf

        return risk, anomaly_type, confidence

    def _get_social_event_risk(
        self, segment_id: str, current_time: datetime
    ) -> Tuple[float, Optional[str], Optional[str]]:
        """Get social event risk for a segment."""
        if not self._social_events:
            return 0.0, None, None

        risk = 0.0
        event_type = None
        description = None

        for event in self._social_events:
            # Check location match
            location = event.get("location", "")
            affected_roads = event.get("affected_roads", [])

            affected_segments = self._find_segments_for_location(location)
            for road in affected_roads:
                affected_segments.extend(self._find_segments_for_location(road))

            if (
                segment_id in affected_segments
                or segment_id.replace("_R", "") in affected_segments
            ):
                # Check if event is current
                event_time = event.get("timestamp", "")
                if event_time:
                    try:
                        evt = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
                        if (
                            current_time - evt
                        ).total_seconds() > 6 * 3600:  # 6 hours old
                            continue
                    except:
                        pass

                # Map event type to risk
                etype = event.get("event_type", "unknown")
                severity = event.get("severity", "medium")

                type_risk = {
                    "accident": 0.9,
                    "road_closure": 0.95,
                    "protest": 0.85,
                    "weather": 0.5,
                    "congestion": 0.6,
                    "construction": 0.7,
                }.get(etype, 0.4)

                severity_mult = {
                    "high": 1.0,
                    "medium": 0.7,
                    "low": 0.4,
                    "unknown": 0.5,
                }.get(severity, 0.5)

                event_risk = type_risk * severity_mult * event.get("confidence", 0.8)
                if event_risk > risk:
                    risk = event_risk
                    event_type = etype
                    description = event.get("source_text", "")[:100]

        return risk, event_type, description

    def _get_weather_risk(self, segment_id: str) -> Tuple[float, Optional[str]]:
        """Get weather risk (applies to all segments uniformly)."""
        if not self._weather_impact:
            return 0.0, None

        # Extract risk from weather impact
        impact_score = self._weather_impact.get("impact_score", 0.0)
        condition = self._weather_impact.get("condition", "Clear")

        # Map impact score to risk
        risk = min(impact_score, 1.0)

        return risk, condition

    def _get_congestion_risk(
        self, segment_id: str, target_time: datetime
    ) -> Tuple[float, Optional[str], float]:
        """Get congestion risk from LSTM predictions."""
        if self._lstm_predictions is None or self._lstm_predictions.empty:
            return 0.0, None, 0.0

        risk = 0.0
        level = None
        delay = 0.0

        # Find prediction closest to target time
        target_hour = target_time.hour

        for _, row in self._lstm_predictions.iterrows():
            location = row.get("location", "")
            affected_segments = self._find_segments_for_location(location)

            if (
                segment_id in affected_segments
                or segment_id.replace("_R", "") in affected_segments
            ):
                # Check time match
                hour_ahead = row.get("hour_ahead", 0)
                pred_level = row.get("congestion_level", "Low")

                # Map congestion level to risk
                level_risk = {"Low": 0.1, "Medium": 0.5, "High": 0.85}.get(
                    pred_level, 0.3
                )

                if level_risk > risk:
                    risk = level_risk
                    level = pred_level
                    # Estimate delay based on congestion
                    delay = {"Low": 2, "Medium": 8, "High": 20}.get(pred_level, 5)

        return risk, level, delay

    def score_segment(
        self, segment_id: str, current_time: Optional[datetime] = None
    ) -> RiskFactors:
        """
        Compute comprehensive risk score for a road segment.

        Args:
            segment_id: ID of the road segment
            current_time: Time for risk evaluation (default: now)

        Returns:
            RiskFactors dataclass with all risk components
        """
        if current_time is None:
            current_time = datetime.now()

        # Get risk from each module
        anomaly_risk, anomaly_type, anomaly_conf = self._get_anomaly_risk(
            segment_id, current_time
        )
        social_risk, event_type, event_desc = self._get_social_event_risk(
            segment_id, current_time
        )
        weather_risk, weather_cond = self._get_weather_risk(segment_id)
        congestion_risk, cong_level, delay = self._get_congestion_risk(
            segment_id, current_time
        )

        return RiskFactors(
            segment_id=segment_id,
            anomaly_risk=anomaly_risk,
            social_event_risk=social_risk,
            weather_risk=weather_risk,
            congestion_risk=congestion_risk,
            anomaly_type=anomaly_type,
            anomaly_confidence=anomaly_conf,
            event_type=event_type,
            event_description=event_desc,
            weather_condition=weather_cond,
            congestion_level=cong_level,
            predicted_delay_min=delay,
        )

    def score_all_segments(
        self, segment_ids: List[str], current_time: Optional[datetime] = None
    ) -> Dict[str, RiskFactors]:
        """Score multiple segments at once."""
        return {
            seg_id: self.score_segment(seg_id, current_time) for seg_id in segment_ids
        }

    def score_path(
        self, segment_ids: List[str], current_time: Optional[datetime] = None
    ) -> Dict:
        """
        Score an entire path (sequence of segments).

        Returns aggregated risk metrics for the path.
        """
        risks = self.score_all_segments(segment_ids, current_time)

        if not risks:
            return {"total_risk": 0, "max_risk": 0, "hazards": []}

        total_risk = sum(r.total_risk for r in risks.values())
        max_risk = max(r.total_risk for r in risks.values())
        avg_risk = total_risk / len(risks)

        # Collect significant hazards
        hazards = []
        for seg_id, risk in risks.items():
            if risk.total_risk > 0.3:
                hazards.append(risk.get_risk_summary())

        # Sort hazards by risk
        hazards.sort(key=lambda x: x["total_risk"], reverse=True)

        return {
            "total_risk": round(total_risk, 3),
            "average_risk": round(avg_risk, 3),
            "max_risk": round(max_risk, 3),
            "risk_level": (
                "HIGH" if max_risk > 0.6 else "MEDIUM" if max_risk > 0.3 else "LOW"
            ),
            "num_hazards": len(hazards),
            "hazards": hazards,
            "segment_risks": {k: v.total_risk for k, v in risks.items()},
        }

    def get_rl_state_vector(
        self, segment_ids: List[str], current_time: Optional[datetime] = None
    ) -> np.ndarray:
        """
        Generate state vector for RL agent from risk scores.

        Returns fixed-size numpy array suitable for neural network input.
        """
        if current_time is None:
            current_time = datetime.now()

        risks = self.score_all_segments(segment_ids, current_time)

        # Build feature vector per segment (8 features each)
        features = []
        for seg_id in segment_ids:
            if seg_id in risks:
                r = risks[seg_id]
                features.extend(
                    [
                        r.anomaly_risk,
                        r.social_event_risk,
                        r.weather_risk,
                        r.congestion_risk,
                        r.total_risk,
                        r.time_multiplier / 3.0,  # Normalize
                        r.anomaly_confidence,
                        r.predicted_delay_min / 30.0,  # Normalize
                    ]
                )
            else:
                features.extend([0.0] * 8)

        # Add temporal features
        hour_sin = np.sin(2 * np.pi * current_time.hour / 24)
        hour_cos = np.cos(2 * np.pi * current_time.hour / 24)
        is_weekend = 1.0 if current_time.weekday() >= 5 else 0.0
        is_rush_hour = 1.0 if current_time.hour in [7, 8, 9, 17, 18, 19] else 0.0

        features.extend([hour_sin, hour_cos, is_weekend, is_rush_hour])

        return np.array(features, dtype=np.float32)


# Factory function
def create_risk_scorer(data_dir: Optional[str] = None) -> RiskScorer:
    """Create and initialize a RiskScorer with default data."""
    scorer = RiskScorer(data_dir)
    scorer.load_all_data()
    return scorer


if __name__ == "__main__":
    # Test the risk scorer
    scorer = create_risk_scorer()

    print("Risk Scorer initialized")
    print(
        f"Anomaly data loaded: {len(scorer._anomaly_data) if scorer._anomaly_data is not None else 0} records"
    )
    print(
        f"Social events loaded: {len(scorer._social_events) if scorer._social_events else 0} events"
    )
    print(
        f"LSTM predictions loaded: {len(scorer._lstm_predictions) if scorer._lstm_predictions is not None else 0} records"
    )

    # Test scoring a segment
    test_segments = ["SEG_01", "SEG_05", "SEG_10"]
    for seg in test_segments:
        risk = scorer.score_segment(seg)
        print(f"\n{seg}: {risk.risk_level} (total: {risk.total_risk:.3f})")
        if risk.total_risk > 0.1:
            print(f"  Factors: {risk.get_risk_summary()['factors']}")
