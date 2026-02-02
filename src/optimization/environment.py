"""
Gymnasium Environment for Route Optimization
=============================================
Custom RL environment for training route selection agents.
Follows OpenAI Gymnasium interface for compatibility with stable-baselines3.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import random

from .road_network import RoadNetwork, create_lahore_network
from .risk_scorer import RiskScorer, create_risk_scorer
from .reward import RewardCalculator


class RouteOptimizationEnv(gym.Env):
    """
    Gymnasium environment for route optimization using reinforcement learning.

    State: Risk features for K candidate routes + temporal features
    Action: Select one of K candidate routes
    Reward: Based on travel time, safety, emissions, fairness
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        k_routes: int = 5,
        max_episode_steps: int = 100,
        render_mode: Optional[str] = None,
    ):
        """
        Initialize the route optimization environment.

        Args:
            k_routes: Number of candidate routes to consider
            max_episode_steps: Maximum steps per episode
            render_mode: Rendering mode ('human' or 'rgb_array')
        """
        super().__init__()

        self.k_routes = k_routes
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        # Initialize components
        self.road_network = create_lahore_network()
        self.risk_scorer = create_risk_scorer()
        self.reward_calculator = RewardCalculator()

        # Features per route: 8 risk features + 3 route features
        self.features_per_route = 11
        # Temporal features: 4
        self.temporal_features = 4

        # Total state size
        self.state_size = (
            self.k_routes * self.features_per_route
        ) + self.temporal_features

        # Define spaces
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.state_size,), dtype=np.float32
        )

        self.action_space = spaces.Discrete(k_routes)

        # Episode state
        self.current_step = 0
        self.current_time: datetime = datetime.now()
        self.origin: Optional[str] = None
        self.destination: Optional[str] = None
        self.candidate_routes: List[Tuple[List[str], float]] = []
        self.route_risks: List[Dict] = []

        # For training data generation
        self._od_pairs = self._generate_od_pairs()
        self._current_od_idx = 0

        # Episode history for reward calculation
        self.episode_history: List[Dict] = []

    def _generate_od_pairs(self) -> List[Tuple[str, str]]:
        """Generate origin-destination pairs for training."""
        nodes = list(self.road_network.intersections.keys())
        pairs = []

        for origin in nodes:
            for dest in nodes:
                if origin != dest:
                    # Check if path exists
                    paths = self.road_network.get_k_shortest_paths(origin, dest, k=1)
                    if paths:
                        pairs.append((origin, dest))

        random.shuffle(pairs)
        return pairs

    def _get_route_features(self, path: List[str], path_time: float) -> np.ndarray:
        """Extract features for a single route."""
        # Get path details
        details = self.road_network.get_path_details(path)

        # Get segment IDs from path
        segment_ids = []
        for i in range(len(path) - 1):
            edge_data = self.road_network.graph[path[i]][path[i + 1]]
            segment_ids.append(edge_data["segment_id"])

        # Score the path
        path_risk = self.risk_scorer.score_path(segment_ids, self.current_time)

        # Build feature vector (11 features)
        features = [
            # Risk features (normalized 0-1)
            path_risk["average_risk"],
            path_risk["max_risk"],
            min(path_risk["num_hazards"] / 5.0, 1.0),  # Normalize hazard count
            # Route features (normalized)
            details["total_distance_km"] / 20.0,  # Normalize by max expected distance
            details["total_time_min"] / 60.0,  # Normalize by 1 hour
            details["num_intersections"] / 15.0,  # Normalize
            # Risk breakdown
            self._get_avg_risk_component(segment_ids, "anomaly"),
            self._get_avg_risk_component(segment_ids, "social"),
            self._get_avg_risk_component(segment_ids, "weather"),
            self._get_avg_risk_component(segment_ids, "congestion"),
            # Has high risk segment
            1.0 if path_risk["max_risk"] > 0.6 else 0.0,
        ]

        return np.array(features, dtype=np.float32)

    def _get_avg_risk_component(self, segment_ids: List[str], component: str) -> float:
        """Get average of a specific risk component across segments."""
        if not segment_ids:
            return 0.0

        total = 0.0
        for seg_id in segment_ids:
            risk = self.risk_scorer.score_segment(seg_id, self.current_time)
            if component == "anomaly":
                total += risk.anomaly_risk
            elif component == "social":
                total += risk.social_event_risk
            elif component == "weather":
                total += risk.weather_risk
            elif component == "congestion":
                total += risk.congestion_risk

        return total / len(segment_ids)

    def _get_temporal_features(self) -> np.ndarray:
        """Get temporal context features."""
        hour = self.current_time.hour
        return np.array(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                1.0 if self.current_time.weekday() >= 5 else 0.0,
                1.0 if hour in [7, 8, 9, 17, 18, 19] else 0.0,
            ],
            dtype=np.float32,
        )

    def _build_state(self) -> np.ndarray:
        """Build the full state vector."""
        # Get features for each candidate route
        route_features = []
        self.route_risks = []

        for path, path_time in self.candidate_routes:
            features = self._get_route_features(path, path_time)
            route_features.append(features)

            # Store risk info for reward calculation
            segment_ids = []
            for i in range(len(path) - 1):
                edge_data = self.road_network.graph[path[i]][path[i + 1]]
                segment_ids.append(edge_data["segment_id"])
            self.route_risks.append(
                self.risk_scorer.score_path(segment_ids, self.current_time)
            )

        # Pad if fewer than k routes
        while len(route_features) < self.k_routes:
            route_features.append(np.ones(self.features_per_route, dtype=np.float32))
            self.route_risks.append(
                {
                    "total_risk": 1.0,
                    "average_risk": 1.0,
                    "max_risk": 1.0,
                    "num_hazards": 0,
                    "hazards": [],
                }
            )

        # Concatenate route features
        state = np.concatenate(route_features[: self.k_routes])

        # Add temporal features
        temporal = self._get_temporal_features()
        state = np.concatenate([state, temporal])

        return state

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the environment for a new episode."""
        super().reset(seed=seed)

        self.current_step = 0
        self.episode_history = []

        # Set random time for variety in training
        base_time = datetime.now()
        random_hours = random.randint(0, 23)
        random_days = random.randint(0, 6)
        self.current_time = base_time.replace(hour=random_hours) + timedelta(
            days=random_days
        )

        # Get next OD pair (or use provided)
        if options and "origin" in options and "destination" in options:
            self.origin = options["origin"]
            self.destination = options["destination"]
        else:
            self.origin, self.destination = self._od_pairs[self._current_od_idx]
            self._current_od_idx = (self._current_od_idx + 1) % len(self._od_pairs)

        # Find candidate routes
        self.candidate_routes = self.road_network.get_k_shortest_paths(
            self.origin, self.destination, k=self.k_routes
        )

        # If no routes found, reset with different OD pair
        while not self.candidate_routes:
            self.origin, self.destination = random.choice(self._od_pairs)
            self.candidate_routes = self.road_network.get_k_shortest_paths(
                self.origin, self.destination, k=self.k_routes
            )

        state = self._build_state()
        info = {
            "origin": self.road_network.intersections[self.origin].name,
            "destination": self.road_network.intersections[self.destination].name,
            "num_routes": len(self.candidate_routes),
            "time": self.current_time.isoformat(),
        }

        return state, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.

        Args:
            action: Index of the chosen route (0 to k_routes-1)

        Returns:
            observation, reward, terminated, truncated, info
        """
        self.current_step += 1

        # Validate action
        action = min(action, len(self.candidate_routes) - 1)

        # Get chosen route details
        chosen_path, chosen_base_time = self.candidate_routes[action]
        chosen_risk = self.route_risks[action]
        chosen_details = self.road_network.get_path_details(chosen_path)

        # Calculate actual travel time (base time * risk multiplier + random noise)
        time_multiplier = 1.0 + (chosen_risk["average_risk"] * 1.5)
        noise = np.random.normal(0, 0.1)
        actual_time = chosen_base_time * time_multiplier * (1 + noise)

        # Simulate incident occurrence based on risk
        incident_occurred = np.random.random() < chosen_risk["max_risk"] * 0.3
        if incident_occurred:
            actual_time *= 1.5  # 50% delay if incident

        # Calculate reward
        reward = self.reward_calculator.calculate(
            chosen_route_idx=action,
            candidate_routes=self.candidate_routes,
            route_risks=self.route_risks,
            actual_travel_time=actual_time,
            incident_occurred=incident_occurred,
            current_time=self.current_time,
        )

        # Store history
        self.episode_history.append(
            {
                "step": self.current_step,
                "action": action,
                "actual_time": actual_time,
                "risk": chosen_risk["average_risk"],
                "incident": incident_occurred,
                "reward": reward,
            }
        )

        # Episode terminates after one routing decision
        # In practice, could extend to multi-leg journeys
        terminated = True
        truncated = self.current_step >= self.max_episode_steps

        # Build next state (same OD pair but time advanced)
        self.current_time += timedelta(minutes=actual_time)

        info = {
            "chosen_route": action,
            "path": [self.road_network.intersections[n].name for n in chosen_path],
            "base_time": chosen_base_time,
            "actual_time": actual_time,
            "distance": chosen_details["total_distance_km"],
            "risk": chosen_risk["average_risk"],
            "incident": incident_occurred,
        }

        # For terminated episode, state doesn't matter
        state = (
            self._build_state()
            if not terminated
            else np.zeros(self.state_size, dtype=np.float32)
        )

        return state, reward, terminated, truncated, info

    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            print(f"\n--- Step {self.current_step} ---")
            print(f"Time: {self.current_time}")
            print(f"From: {self.road_network.intersections[self.origin].name}")
            print(f"To: {self.road_network.intersections[self.destination].name}")
            print(f"Candidate routes: {len(self.candidate_routes)}")
            for i, (path, time) in enumerate(self.candidate_routes):
                risk = (
                    self.route_risks[i]["average_risk"]
                    if i < len(self.route_risks)
                    else 0
                )
                print(f"  Route {i}: {time:.1f} min, risk: {risk:.2f}")

    def close(self):
        """Clean up resources."""
        pass

    def get_route_info(self, route_idx: int) -> Dict:
        """Get detailed information about a specific route."""
        if route_idx >= len(self.candidate_routes):
            return {}

        path, base_time = self.candidate_routes[route_idx]
        details = self.road_network.get_path_details(path)
        risk = self.route_risks[route_idx] if route_idx < len(self.route_risks) else {}

        return {
            "route_idx": route_idx,
            "path_names": [self.road_network.intersections[n].name for n in path],
            "coordinates": self.road_network.get_path_coordinates(path),
            "details": details,
            "risk": risk,
        }


class MultiRouteEnv(RouteOptimizationEnv):
    """
    Extended environment for multiple sequential routing decisions.
    Useful for testing adaptive re-routing scenarios.
    """

    def __init__(self, num_decisions: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.num_decisions = num_decisions
        self.decisions_made = 0

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict]:
        self.decisions_made = 0
        return super().reset(**kwargs)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        state, reward, terminated, truncated, info = super().step(action)

        self.decisions_made += 1

        # Don't terminate until all decisions made
        if self.decisions_made < self.num_decisions:
            terminated = False
            # Generate new OD pair for next decision
            self.origin, self.destination = random.choice(self._od_pairs)
            self.candidate_routes = self.road_network.get_k_shortest_paths(
                self.origin, self.destination, k=self.k_routes
            )
            if self.candidate_routes:
                state = self._build_state()

        info["decisions_made"] = self.decisions_made
        info["decisions_remaining"] = self.num_decisions - self.decisions_made

        return state, reward, terminated, truncated, info


# Register environment with Gymnasium
def register_envs():
    """Register custom environments with Gymnasium."""
    try:
        gym.register(
            id="RouteOptimization-v0",
            entry_point="src.optimization.environment:RouteOptimizationEnv",
            max_episode_steps=100,
        )
        gym.register(
            id="MultiRouteOptimization-v0",
            entry_point="src.optimization.environment:MultiRouteEnv",
            max_episode_steps=500,
        )
    except gym.error.Error:
        pass  # Already registered


if __name__ == "__main__":
    # Test the environment
    env = RouteOptimizationEnv(k_routes=5, render_mode="human")

    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Info: {info}")

    env.render()

    # Take a random action
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    print(f"\nAction: {action}")
    print(f"Reward: {reward:.3f}")
    print(f"Info: {info}")

    env.close()
