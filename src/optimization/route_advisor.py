"""
Route Advisor - Main API for Smart Route Recommendations
=========================================================
High-level interface that combines all components to provide
intelligent route recommendations with explanations.
"""

import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from .road_network import RoadNetwork, create_lahore_network
from .risk_scorer import RiskScorer, create_risk_scorer, RiskFactors
from .dqn_agent import RouteSelectionAgent
from .reward import RewardCalculator


@dataclass
class RouteRecommendation:
    """Structured route recommendation result."""

    route_id: int
    path_nodes: List[str]
    path_names: List[str]
    coordinates: List[Tuple[float, float]]

    estimated_time_min: float
    distance_km: float
    risk_level: str
    risk_score: float
    confidence: float

    hazards_avoided: List[Dict] = field(default_factory=list)
    segments: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "route_id": self.route_id,
            "path": self.path_names,
            "coordinates": self.coordinates,
            "estimated_time_min": round(self.estimated_time_min, 1),
            "distance_km": round(self.distance_km, 2),
            "risk_level": self.risk_level,
            "risk_score": round(self.risk_score, 3),
            "confidence": round(self.confidence, 3),
            "hazards_avoided": self.hazards_avoided,
            "num_segments": len(self.segments),
        }


@dataclass
class RouteAdvisorResponse:
    """Complete response from the Route Advisor."""

    query: Dict
    recommendation: RouteRecommendation
    alternatives: List[RouteRecommendation]
    weather_impact: Dict
    active_alerts: List[Dict]
    explanation: str

    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "recommendation": self.recommendation.to_dict(),
            "alternatives": [alt.to_dict() for alt in self.alternatives],
            "weather_impact": self.weather_impact,
            "active_alerts": self.active_alerts,
            "explanation": self.explanation,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class RouteAdvisor:
    """
    Smart Route Advisor - Main Interface

    Provides intelligent route recommendations by integrating:
    - Road network graph (Dijkstra shortest paths)
    - Risk scoring (Anomaly, Social, Weather, LSTM)
    - DQN agent (learned route selection)
    - Explainable decisions
    """

    def __init__(
        self, model_path: Optional[str] = None, use_rl: bool = True, k_routes: int = 5
    ):
        """
        Initialize the Route Advisor.

        Args:
            model_path: Path to trained DQN model (optional)
            use_rl: Whether to use RL agent (False = use heuristic)
            k_routes: Number of candidate routes to consider
        """
        self.k_routes = k_routes
        self.use_rl = use_rl

        # Initialize components
        print("Initializing Route Advisor...")
        self.road_network = create_lahore_network()
        print(
            f"  Road Network: {len(self.road_network.intersections)} intersections, {len(self.road_network.segments)} segments"
        )

        self.risk_scorer = create_risk_scorer()
        print(f"  Risk Scorer: Loaded data from modules")

        self.reward_calculator = RewardCalculator()

        # State/action dimensions
        self.features_per_route = 11
        self.temporal_features = 4
        self.state_size = (k_routes * self.features_per_route) + self.temporal_features

        # Initialize RL agent
        self.agent: Optional[RouteSelectionAgent] = None
        if use_rl:
            self.agent = RouteSelectionAgent(
                state_size=self.state_size,
                action_size=k_routes,
                epsilon_start=0.0,  # No exploration during inference
                epsilon_end=0.0,
            )

            if model_path and Path(model_path).exists():
                self.agent.load(model_path)
                print(f"  DQN Agent: Loaded from {model_path}")
            else:
                print(f"  DQN Agent: Initialized (untrained)")

        # Weather data cache
        self._weather_cache: Dict = {}

        print("Route Advisor ready!")

    def set_weather_data(self, weather_impact: Dict):
        """
        Set current weather impact data.

        Expected format from WeatherService.get_impact().to_rl_features()
        or simplified dict with 'impact_score' and 'condition'.
        """
        self._weather_cache = weather_impact
        self.risk_scorer.set_weather_impact(weather_impact)

    def get_recommendation(
        self,
        origin: Tuple[float, float],
        destination: Tuple[float, float],
        departure_time: Optional[datetime] = None,
        preferences: Optional[Dict] = None,
    ) -> RouteAdvisorResponse:
        """
        Get route recommendation from origin to destination.

        Args:
            origin: (latitude, longitude) of starting point
            destination: (latitude, longitude) of ending point
            departure_time: When to depart (default: now)
            preferences: User preferences (not implemented yet)

        Returns:
            RouteAdvisorResponse with recommendation and alternatives
        """
        if departure_time is None:
            departure_time = datetime.now()

        # Find nearest nodes to GPS coordinates
        origin_node = self.road_network.find_nearest_node(origin[0], origin[1])
        dest_node = self.road_network.find_nearest_node(destination[0], destination[1])

        origin_name = self.road_network.intersections[origin_node].name
        dest_name = self.road_network.intersections[dest_node].name

        # Get candidate routes
        candidate_routes = self.road_network.get_k_shortest_paths(
            origin_node, dest_node, k=self.k_routes
        )

        if not candidate_routes:
            return self._no_route_response(origin, destination, departure_time)

        # Score each route
        route_scores = []
        route_risks = []

        for path, base_time in candidate_routes:
            # Get segment IDs
            segment_ids = self._get_segment_ids(path)

            # Update edge weights in network
            for seg_id in segment_ids:
                risk = self.risk_scorer.score_segment(seg_id, departure_time)
                self.road_network.update_edge_risk(
                    seg_id, risk.total_risk, risk.time_multiplier
                )

            # Get path risk summary
            path_risk = self.risk_scorer.score_path(segment_ids, departure_time)
            route_risks.append(path_risk)

            # Build route details
            details = self.road_network.get_path_details(path)

            # Handle empty or incomplete details
            if not details:
                details = {
                    "total_time_min": base_time,
                    "total_distance_km": 0.0,
                    "num_intersections": len(path),
                }

            route_scores.append(
                {
                    "path": path,
                    "base_time": base_time,
                    "adjusted_time": details.get("total_time_min", base_time),
                    "distance": details.get("total_distance_km", 0.0),
                    "risk": path_risk,
                    "details": details,
                }
            )

        # Select best route using RL agent or heuristic
        if self.use_rl and self.agent:
            best_idx, confidence = self._select_with_rl(
                route_scores, route_risks, departure_time
            )
        else:
            best_idx, confidence = self._select_heuristic(route_scores)

        # Build recommendation
        best_route = route_scores[best_idx]
        recommendation = self._build_recommendation(
            route_idx=best_idx, route_data=best_route, confidence=confidence
        )

        # Build alternatives
        alternatives = []
        for i, route_data in enumerate(route_scores):
            if i != best_idx:
                alt = self._build_recommendation(
                    route_idx=i,
                    route_data=route_data,
                    confidence=0.5,  # Lower confidence for alternatives
                )
                alternatives.append(alt)

        # Sort alternatives by risk
        alternatives.sort(key=lambda x: x.risk_score)

        # Collect avoided hazards
        avoided_hazards = self._collect_avoided_hazards(
            best_idx, route_scores, route_risks
        )
        recommendation.hazards_avoided = avoided_hazards

        # Generate explanation
        explanation = self._generate_explanation(
            recommendation, alternatives, avoided_hazards, departure_time
        )

        # Get active alerts
        active_alerts = self._get_active_alerts(departure_time)

        return RouteAdvisorResponse(
            query={
                "origin": {"lat": origin[0], "lon": origin[1], "name": origin_name},
                "destination": {
                    "lat": destination[0],
                    "lon": destination[1],
                    "name": dest_name,
                },
                "departure_time": departure_time.isoformat(),
            },
            recommendation=recommendation,
            alternatives=alternatives,
            weather_impact=self._weather_cache,
            active_alerts=active_alerts,
            explanation=explanation,
        )

    def _get_segment_ids(self, path: List[str]) -> List[str]:
        """Get segment IDs for a path."""
        segment_ids = []
        for i in range(len(path) - 1):
            if self.road_network.graph.has_edge(path[i], path[i + 1]):
                edge_data = self.road_network.graph[path[i]][path[i + 1]]
                segment_ids.append(edge_data["segment_id"])
        return segment_ids

    def _select_with_rl(
        self, route_scores: List[Dict], route_risks: List[Dict], current_time: datetime
    ) -> Tuple[int, float]:
        """Select route using trained RL agent."""
        # Build state vector
        state = self._build_state_vector(route_scores, route_risks, current_time)

        # Get action from agent
        action, confidence, q_values = self.agent.select_action_with_confidence(
            state, training=False
        )

        # Ensure valid action
        action = min(action, len(route_scores) - 1)

        return action, confidence

    def _select_heuristic(self, route_scores: List[Dict]) -> Tuple[int, float]:
        """
        Select route using simple heuristic.
        Balances time and risk.
        """
        if not route_scores:
            return 0, 0.5

        scores = []
        for route in route_scores:
            # Lower is better
            time_score = route["adjusted_time"] / 60  # Normalize by hour
            risk_score = route["risk"]["average_risk"]

            # Weighted combination
            combined = 0.6 * time_score + 0.4 * risk_score
            scores.append(combined)

        best_idx = np.argmin(scores)

        # Confidence based on score separation
        if len(scores) > 1:
            score_range = max(scores) - min(scores)
            confidence = min(0.9, 0.5 + score_range)
        else:
            confidence = 0.7

        return best_idx, confidence

    def _build_state_vector(
        self, route_scores: List[Dict], route_risks: List[Dict], current_time: datetime
    ) -> np.ndarray:
        """Build state vector for RL agent."""
        features = []

        for i in range(self.k_routes):
            if i < len(route_scores):
                route = route_scores[i]
                risk = route_risks[i]

                features.extend(
                    [
                        risk["average_risk"],
                        risk["max_risk"],
                        min(risk["num_hazards"] / 5.0, 1.0),
                        route["distance"] / 20.0,
                        route["adjusted_time"] / 60.0,
                        route["details"]["num_intersections"] / 15.0,
                        risk.get("segment_risks", {}).get("anomaly", 0.0),
                        risk.get("segment_risks", {}).get("social", 0.0),
                        risk.get("segment_risks", {}).get("weather", 0.0),
                        risk.get("segment_risks", {}).get("congestion", 0.0),
                        1.0 if risk["max_risk"] > 0.6 else 0.0,
                    ]
                )
            else:
                features.extend([1.0] * self.features_per_route)

        # Temporal features
        hour = current_time.hour
        features.extend(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                1.0 if current_time.weekday() >= 5 else 0.0,
                1.0 if hour in [7, 8, 9, 17, 18, 19] else 0.0,
            ]
        )

        return np.array(features, dtype=np.float32)

    def _build_recommendation(
        self, route_idx: int, route_data: Dict, confidence: float
    ) -> RouteRecommendation:
        """Build RouteRecommendation from route data."""
        path = route_data["path"]

        return RouteRecommendation(
            route_id=route_idx,
            path_nodes=path,
            path_names=[self.road_network.intersections[n].name for n in path],
            coordinates=self.road_network.get_path_coordinates(path),
            estimated_time_min=route_data["adjusted_time"],
            distance_km=route_data["distance"],
            risk_level=route_data["risk"]["risk_level"],
            risk_score=route_data["risk"]["average_risk"],
            confidence=confidence,
            segments=route_data["details"].get("segments", []),
        )

    def _collect_avoided_hazards(
        self, best_idx: int, route_scores: List[Dict], route_risks: List[Dict]
    ) -> List[Dict]:
        """Collect hazards avoided by not taking alternative routes."""
        avoided = []

        for i, (route, risk) in enumerate(zip(route_scores, route_risks)):
            if i == best_idx:
                continue

            for hazard in risk.get("hazards", []):
                if hazard["total_risk"] > 0.4:
                    hazard_info = {
                        "route_id": i,
                        "segment": hazard["segment_id"],
                        "risk_level": hazard["risk_level"],
                        "factors": hazard.get("factors", []),
                    }
                    avoided.append(hazard_info)

        return avoided[:5]  # Limit to top 5

    def _generate_explanation(
        self,
        recommendation: RouteRecommendation,
        alternatives: List[RouteRecommendation],
        avoided_hazards: List[Dict],
        departure_time: datetime,
    ) -> str:
        """Generate human-readable explanation."""
        lines = []

        # Main recommendation
        path_str = " → ".join(recommendation.path_names[:4])
        if len(recommendation.path_names) > 4:
            path_str += f" → ... → {recommendation.path_names[-1]}"

        lines.append(f"Recommended: {path_str}")
        lines.append(
            f"  Time: {recommendation.estimated_time_min:.0f} min | Distance: {recommendation.distance_km:.1f} km"
        )
        lines.append(
            f"  Risk: {recommendation.risk_level} ({recommendation.risk_score:.0%})"
        )

        # Avoided hazards
        if avoided_hazards:
            lines.append("\nAvoided hazards:")
            for hazard in avoided_hazards[:3]:
                for factor in hazard.get("factors", [])[:1]:
                    lines.append(
                        f"  • {factor.get('detail', 'Unknown hazard')} ({factor.get('confidence', 0):.0%} confidence)"
                    )

        # Time context
        hour = departure_time.hour
        if hour in [7, 8, 9]:
            lines.append("\n⚠️ Morning rush hour - expect delays")
        elif hour in [17, 18, 19]:
            lines.append("\n⚠️ Evening rush hour - expect delays")

        # Weather
        if self._weather_cache:
            condition = self._weather_cache.get("condition", "")
            impact = self._weather_cache.get("impact_score", 0)
            if impact > 0.3:
                lines.append(
                    f"\n🌧️ Weather impact: {condition} (affecting travel by {impact:.0%})"
                )

        return "\n".join(lines)

    def _get_active_alerts(self, current_time: datetime) -> List[Dict]:
        """Get currently active alerts from all sources."""
        alerts = []

        # Check anomaly alerts
        if self.risk_scorer._anomaly_data is not None:
            for _, row in self.risk_scorer._anomaly_data.iterrows():
                if row.get("severity") in ["high", "medium"]:
                    alerts.append(
                        {
                            "type": "anomaly",
                            "category": row.get("anomaly_type", "unknown"),
                            "location": row.get("location", "Unknown"),
                            "severity": row.get("severity", "medium"),
                            "source": "VAE Anomaly Detection",
                        }
                    )

        # Check social events
        if self.risk_scorer._social_events:
            for event in self.risk_scorer._social_events[:5]:
                if event.get("severity") in ["high", "medium"]:
                    alerts.append(
                        {
                            "type": "social_event",
                            "category": event.get("event_type", "unknown"),
                            "location": event.get("location", "Unknown"),
                            "severity": event.get("severity", "medium"),
                            "source": "Social Media (BERT)",
                        }
                    )

        return alerts[:10]  # Limit to 10 alerts

    def _no_route_response(
        self,
        origin: Tuple[float, float],
        destination: Tuple[float, float],
        departure_time: datetime,
    ) -> RouteAdvisorResponse:
        """Return response when no route is found."""
        empty_recommendation = RouteRecommendation(
            route_id=-1,
            path_nodes=[],
            path_names=[],
            coordinates=[],
            estimated_time_min=0,
            distance_km=0,
            risk_level="UNKNOWN",
            risk_score=0,
            confidence=0,
        )

        return RouteAdvisorResponse(
            query={
                "origin": {"lat": origin[0], "lon": origin[1]},
                "destination": {"lat": destination[0], "lon": destination[1]},
                "departure_time": departure_time.isoformat(),
            },
            recommendation=empty_recommendation,
            alternatives=[],
            weather_impact={},
            active_alerts=[],
            explanation="No route found between the specified locations.",
        )

    def get_network_info(self) -> Dict:
        """Get information about the road network."""
        return {
            "stats": self.road_network.get_network_stats(),
            "intersections": [
                {"id": i.node_id, "name": i.name, "lat": i.latitude, "lon": i.longitude}
                for i in self.road_network.intersections.values()
            ],
        }


# Factory function
def create_route_advisor(
    model_path: Optional[str] = None, use_rl: bool = True
) -> RouteAdvisor:
    """Create and initialize a Route Advisor."""
    return RouteAdvisor(model_path=model_path, use_rl=use_rl)


if __name__ == "__main__":
    # Test the Route Advisor
    advisor = create_route_advisor(use_rl=False)  # Use heuristic without trained model

    # Test route from UMT to Packages Mall
    origin = (31.5204, 74.3587)  # UMT Johar Town
    destination = (31.4697, 74.2728)  # Packages Mall

    print("\n" + "=" * 60)
    print("ROUTE RECOMMENDATION")
    print("=" * 60)

    response = advisor.get_recommendation(origin, destination)

    print(f"\nFrom: {response.query['origin']['name']}")
    print(f"To: {response.query['destination']['name']}")
    print(f"\n{response.explanation}")

    print("\n" + "-" * 40)
    print("ALTERNATIVES:")
    for alt in response.alternatives:
        path_short = " → ".join(alt.path_names[:3]) + "..."
        print(
            f"  Route {alt.route_id}: {alt.estimated_time_min:.0f} min, Risk: {alt.risk_level}"
        )

    print("\n" + "-" * 40)
    print("FULL JSON RESPONSE:")
    print(response.to_json())
