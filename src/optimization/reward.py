"""
Reward Function for Route Optimization RL
==========================================
Multi-objective reward function balancing efficiency, safety, emissions, and fairness.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from dataclasses import dataclass


@dataclass
class RewardWeights:
    """Configurable weights for reward components."""

    efficiency: float = 0.40  # Travel time reduction
    safety: float = 0.25  # Risk avoidance
    emissions: float = 0.20  # Environmental impact
    fairness: float = 0.15  # Route diversity/fairness

    def normalize(self):
        """Ensure weights sum to 1."""
        total = self.efficiency + self.safety + self.emissions + self.fairness
        if total > 0:
            self.efficiency /= total
            self.safety /= total
            self.emissions /= total
            self.fairness /= total


class RewardCalculator:
    """
    Multi-objective reward calculator for route optimization.

    Balances:
    - Efficiency: Minimize travel time
    - Safety: Avoid high-risk routes (accidents, events)
    - Emissions: Prefer routes with better traffic flow
    - Fairness: Encourage route diversity, avoid always picking same route
    """

    def __init__(self, weights: Optional[RewardWeights] = None):
        self.weights = weights or RewardWeights()
        self.weights.normalize()

        # History for fairness calculation
        self.route_selection_history: List[int] = []
        self.max_history = 100

        # Baseline for comparison
        self.baseline_times: Dict[str, float] = {}

    def calculate(
        self,
        chosen_route_idx: int,
        candidate_routes: List[Tuple[List[str], float]],
        route_risks: List[Dict],
        actual_travel_time: float,
        incident_occurred: bool = False,
        current_time: Optional[datetime] = None,
    ) -> float:
        """
        Calculate reward for a route selection action.

        Args:
            chosen_route_idx: Index of the chosen route
            candidate_routes: List of (path, base_time) tuples
            route_risks: Risk info for each route from RiskScorer
            actual_travel_time: Actual travel time (may include delays)
            incident_occurred: Whether an incident was encountered
            current_time: Current timestamp

        Returns:
            Total reward value
        """
        if not candidate_routes or chosen_route_idx >= len(candidate_routes):
            return -1.0

        # Get chosen route info
        chosen_path, chosen_base_time = candidate_routes[chosen_route_idx]
        chosen_risk = (
            route_risks[chosen_route_idx] if chosen_route_idx < len(route_risks) else {}
        )

        # Calculate component rewards
        efficiency_reward = self._efficiency_reward(
            chosen_base_time, actual_travel_time, candidate_routes
        )
        safety_reward = self._safety_reward(chosen_risk, route_risks, incident_occurred)
        emissions_reward = self._emissions_reward(
            chosen_risk, actual_travel_time, chosen_base_time
        )
        fairness_reward = self._fairness_reward(chosen_route_idx, len(candidate_routes))

        # Weighted combination
        total_reward = (
            self.weights.efficiency * efficiency_reward
            + self.weights.safety * safety_reward
            + self.weights.emissions * emissions_reward
            + self.weights.fairness * fairness_reward
        )

        # Update history
        self.route_selection_history.append(chosen_route_idx)
        if len(self.route_selection_history) > self.max_history:
            self.route_selection_history.pop(0)

        return total_reward

    def _efficiency_reward(
        self,
        base_time: float,
        actual_time: float,
        candidate_routes: List[Tuple[List[str], float]],
    ) -> float:
        """
        Reward for travel time efficiency.

        Compares chosen route time against alternatives.
        """
        if not candidate_routes:
            return 0.0

        # Get min and max possible times
        times = [t for _, t in candidate_routes]
        min_time = min(times)
        max_time = max(times)

        # How close is chosen route to optimal (min time)?
        if max_time == min_time:
            base_efficiency = 1.0
        else:
            base_efficiency = 1.0 - (base_time - min_time) / (max_time - min_time)

        # Penalty if actual time is much worse than base time
        time_penalty = 0.0
        if actual_time > base_time * 1.5:
            time_penalty = -0.5 * ((actual_time / base_time) - 1.5)

        # Bonus if actual time is close to or better than base time
        time_bonus = 0.0
        if actual_time <= base_time * 1.1:
            time_bonus = 0.2

        return np.clip(base_efficiency + time_penalty + time_bonus, -1.0, 1.0)

    def _safety_reward(
        self, chosen_risk: Dict, all_risks: List[Dict], incident_occurred: bool
    ) -> float:
        """
        Reward for choosing safe routes.

        Rewards low-risk route selection and penalizes incidents.
        """
        if not chosen_risk:
            return 0.0

        avg_risk = chosen_risk.get("average_risk", 0.5)
        max_risk = chosen_risk.get("max_risk", 0.5)

        # Base safety score (inverse of risk)
        safety_score = 1.0 - (0.6 * avg_risk + 0.4 * max_risk)

        # Compare to alternatives
        if all_risks:
            avg_risks = [r.get("average_risk", 0.5) for r in all_risks]
            min_risk = min(avg_risks)

            # Bonus if chose the safest route
            if avg_risk <= min_risk + 0.05:
                safety_score += 0.2

        # Heavy penalty for incidents
        if incident_occurred:
            safety_score -= 0.5

        # Penalty for routes with critical hazards
        num_hazards = chosen_risk.get("num_hazards", 0)
        if num_hazards > 2:
            safety_score -= 0.1 * (num_hazards - 2)

        return np.clip(safety_score, -1.0, 1.0)

    def _emissions_reward(
        self, chosen_risk: Dict, actual_time: float, base_time: float
    ) -> float:
        """
        Reward for emission-conscious routing.

        Stop-and-go traffic (high congestion) = more emissions.
        Smooth flow = fewer emissions.
        """
        # Congestion leads to more idling = more emissions
        congestion_risk = 0.0
        if chosen_risk and "hazards" in chosen_risk:
            for hazard in chosen_risk["hazards"]:
                for factor in hazard.get("factors", []):
                    if factor.get("type") == "congestion":
                        congestion_risk = max(congestion_risk, factor.get("risk", 0))

        # Emission score based on congestion
        emission_score = 1.0 - congestion_risk

        # Penalty for excessive delays (idling)
        delay_ratio = actual_time / base_time if base_time > 0 else 1.0
        if delay_ratio > 1.3:
            emission_score -= 0.3 * (delay_ratio - 1.3)

        # Slight bonus for choosing non-congested routes
        avg_risk = chosen_risk.get("average_risk", 0.5) if chosen_risk else 0.5
        if avg_risk < 0.3:
            emission_score += 0.1

        return np.clip(emission_score, -1.0, 1.0)

    def _fairness_reward(self, chosen_idx: int, num_routes: int) -> float:
        """
        Reward for route diversity (fairness).

        Penalizes always choosing the same route.
        Encourages exploration of different paths.
        """
        if not self.route_selection_history:
            return 0.5  # Neutral for first selection

        # Count selections in recent history
        recent = (
            self.route_selection_history[-20:]
            if len(self.route_selection_history) >= 20
            else self.route_selection_history
        )

        if not recent:
            return 0.5

        # Calculate selection frequency for chosen route
        chosen_freq = recent.count(chosen_idx) / len(recent)

        # Ideal frequency for uniform distribution
        ideal_freq = 1.0 / num_routes if num_routes > 0 else 0.5

        # Reward diversity (penalize over-selection of same route)
        diversity_score = 1.0 - abs(chosen_freq - ideal_freq) * 2

        # Small exploration bonus if route hasn't been chosen recently
        if chosen_idx not in recent[-5:]:
            diversity_score += 0.1

        return np.clip(diversity_score, -0.5, 1.0)

    def get_reward_breakdown(
        self,
        chosen_route_idx: int,
        candidate_routes: List[Tuple[List[str], float]],
        route_risks: List[Dict],
        actual_travel_time: float,
        incident_occurred: bool = False,
    ) -> Dict[str, float]:
        """
        Get detailed breakdown of reward components.
        Useful for debugging and explainability.
        """
        chosen_path, chosen_base_time = candidate_routes[chosen_route_idx]
        chosen_risk = (
            route_risks[chosen_route_idx] if chosen_route_idx < len(route_risks) else {}
        )

        efficiency = self._efficiency_reward(
            chosen_base_time, actual_travel_time, candidate_routes
        )
        safety = self._safety_reward(chosen_risk, route_risks, incident_occurred)
        emissions = self._emissions_reward(
            chosen_risk, actual_travel_time, chosen_base_time
        )
        fairness = self._fairness_reward(chosen_route_idx, len(candidate_routes))

        return {
            "efficiency": {
                "score": round(efficiency, 3),
                "weight": self.weights.efficiency,
                "weighted": round(efficiency * self.weights.efficiency, 3),
            },
            "safety": {
                "score": round(safety, 3),
                "weight": self.weights.safety,
                "weighted": round(safety * self.weights.safety, 3),
            },
            "emissions": {
                "score": round(emissions, 3),
                "weight": self.weights.emissions,
                "weighted": round(emissions * self.weights.emissions, 3),
            },
            "fairness": {
                "score": round(fairness, 3),
                "weight": self.weights.fairness,
                "weighted": round(fairness * self.weights.fairness, 3),
            },
            "total": round(
                efficiency * self.weights.efficiency
                + safety * self.weights.safety
                + emissions * self.weights.emissions
                + fairness * self.weights.fairness,
                3,
            ),
        }

    def reset_history(self):
        """Reset selection history (call at start of evaluation)."""
        self.route_selection_history = []


class AdaptiveRewardCalculator(RewardCalculator):
    """
    Reward calculator with adaptive weights based on context.

    Adjusts weights based on:
    - Time of day (rush hour = prioritize efficiency)
    - Weather conditions (bad weather = prioritize safety)
    - Special events (protests = prioritize safety)
    """

    def __init__(self):
        super().__init__()
        self.base_weights = RewardWeights()

    def adapt_weights(
        self,
        current_time: datetime,
        weather_severity: float = 0.0,
        has_special_event: bool = False,
    ):
        """Adapt weights based on current conditions."""
        self.weights = RewardWeights(
            efficiency=self.base_weights.efficiency,
            safety=self.base_weights.safety,
            emissions=self.base_weights.emissions,
            fairness=self.base_weights.fairness,
        )

        # Rush hour: increase efficiency weight
        if current_time.hour in [7, 8, 9, 17, 18, 19]:
            self.weights.efficiency += 0.1
            self.weights.fairness -= 0.1

        # Bad weather: increase safety weight
        if weather_severity > 0.5:
            self.weights.safety += 0.15
            self.weights.efficiency -= 0.1
            self.weights.emissions -= 0.05

        # Special event (protest, accident): prioritize safety
        if has_special_event:
            self.weights.safety += 0.2
            self.weights.efficiency -= 0.1
            self.weights.fairness -= 0.1

        self.weights.normalize()


if __name__ == "__main__":
    # Test reward calculator
    calc = RewardCalculator()

    # Simulate a routing scenario
    candidate_routes = [
        (["A", "B", "C"], 15.0),  # Route 0: 15 min base time
        (["A", "D", "C"], 20.0),  # Route 1: 20 min base time
        (["A", "E", "F", "C"], 25.0),  # Route 2: 25 min base time
    ]

    route_risks = [
        {"average_risk": 0.6, "max_risk": 0.8, "num_hazards": 2, "hazards": []},
        {"average_risk": 0.2, "max_risk": 0.3, "num_hazards": 0, "hazards": []},
        {"average_risk": 0.1, "max_risk": 0.15, "num_hazards": 0, "hazards": []},
    ]

    print("Route Reward Analysis:")
    print("=" * 50)

    for idx in range(3):
        actual_time = candidate_routes[idx][1] * (1 + route_risks[idx]["average_risk"])
        reward = calc.calculate(
            chosen_route_idx=idx,
            candidate_routes=candidate_routes,
            route_risks=route_risks,
            actual_travel_time=actual_time,
            incident_occurred=False,
        )

        breakdown = calc.get_reward_breakdown(
            idx, candidate_routes, route_risks, actual_time, False
        )

        print(f"\nRoute {idx}:")
        print(f"  Base time: {candidate_routes[idx][1]:.1f} min")
        print(f"  Risk: {route_risks[idx]['average_risk']:.2f}")
        print(f"  Actual time: {actual_time:.1f} min")
        print(f"  Total Reward: {reward:.3f}")
        print(f"  Breakdown: {breakdown}")
