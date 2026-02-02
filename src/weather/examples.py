"""
Weather Integration Examples for Route Optimization.

This file demonstrates how to use the weather module with
reinforcement learning for route optimization.
"""

from typing import List, Tuple, Dict, Any
import numpy as np


def example_basic_usage():
    """Basic weather data retrieval."""
    from src.weather import WeatherService, get_weather, get_rl_weather_features

    # Method 1: Using convenience functions
    weather, impact = get_weather(56.1629, 10.2039)  # Aarhus
    print(f"Temperature: {weather.temperature_c}°C")
    print(f"Condition: {weather.condition_text}")
    print(f"Driving condition: {impact.driving_condition.value}")
    print(f"Speed factor: {impact.speed_factor}")

    # Method 2: Get RL features directly
    features = get_rl_weather_features(56.1629, 10.2039)
    print(f"RL features: {features}")


def example_route_assessment():
    """Assess weather along a route."""
    from src.weather import WeatherService

    service = WeatherService()

    # Define route waypoints (Aarhus to Copenhagen)
    route = [
        (56.1629, 10.2039),  # Aarhus
        (55.9397, 10.9084),  # Odense area
        (55.6761, 12.5683),  # Copenhagen
    ]

    assessment = service.assess_route_weather(route)

    print(f"Route impact score: {assessment.aggregate_impact.impact_score}")
    print(f"Speed factor: {assessment.aggregate_impact.speed_factor}")
    print(f"Travel time multiplier: {assessment.estimated_travel_time_multiplier}x")
    print(f"RL features: {assessment.rl_state_features}")


def example_rl_state_integration():
    """
    Example of integrating weather into RL state representation.

    This shows how weather features can be combined with other
    state features for the route optimization agent.
    """
    from src.weather import WeatherService

    service = WeatherService()

    # Current position
    current_lat, current_lon = 56.1629, 10.2039

    # Get weather features (14 dimensions)
    weather_features = service.get_weather_features_for_rl(current_lat, current_lon)

    # Other state features (example)
    traffic_density = 0.7  # Normalized 0-1
    time_of_day = 0.5  # Normalized (0=midnight, 0.5=noon)
    distance_remaining = 0.8  # Normalized

    # Combined state for RL agent
    state = np.array(
        [
            traffic_density,
            time_of_day,
            distance_remaining,
            *weather_features,  # Unpack 14 weather features
        ]
    )

    print(f"Combined state shape: {state.shape}")
    print(f"State vector: {state}")

    return state


def example_reward_shaping():
    """
    Example of using weather impact for reward shaping in RL.

    Weather conditions affect the reward calculation to encourage
    safer route choices in adverse conditions.
    """
    from src.weather import WeatherService, DrivingCondition

    service = WeatherService()

    def calculate_route_reward(
        route_time: float, route_distance: float, waypoints: List[Tuple[float, float]]
    ) -> float:
        """
        Calculate reward with weather penalty.

        Args:
            route_time: Estimated travel time (minutes)
            route_distance: Route distance (km)
            waypoints: List of route coordinates

        Returns:
            Reward value (higher is better)
        """
        # Base reward (negative time + distance efficiency bonus)
        base_reward = -route_time + (route_distance / route_time) * 10

        # Get weather assessment
        assessment = service.assess_route_weather(waypoints)
        impact = assessment.aggregate_impact

        # Weather penalty
        weather_penalty = impact.impact_score * 50  # Scale factor

        # Extra penalty for hazardous conditions
        if impact.driving_condition == DrivingCondition.HAZARDOUS:
            weather_penalty += 100
        elif impact.driving_condition == DrivingCondition.POOR:
            weather_penalty += 50

        # Adjusted reward
        total_reward = base_reward - weather_penalty

        return total_reward

    # Example usage
    route = [(56.1629, 10.2039), (55.6761, 12.5683)]
    reward = calculate_route_reward(180, 300, route)
    print(f"Route reward: {reward}")


def example_action_masking():
    """
    Example of using weather for action masking in RL.

    Some routes/actions should be avoided entirely in severe weather.
    """
    from src.weather import WeatherService, DrivingCondition

    service = WeatherService()

    def get_valid_actions(
        possible_routes: List[List[Tuple[float, float]]],
    ) -> List[bool]:
        """
        Determine which routes are valid given weather conditions.

        Args:
            possible_routes: List of possible routes (each is list of waypoints)

        Returns:
            Boolean mask indicating valid routes
        """
        valid_actions = []

        for route in possible_routes:
            assessment = service.assess_route_weather(route)

            # Mask out hazardous routes
            if (
                assessment.aggregate_impact.driving_condition
                == DrivingCondition.HAZARDOUS
            ):
                # Still allow if it's the only option (checked later)
                valid_actions.append(False)
            else:
                valid_actions.append(True)

        # Ensure at least one action is valid
        if not any(valid_actions):
            # Find least bad option
            impacts = [
                service.assess_route_weather(r).aggregate_impact.impact_score
                for r in possible_routes
            ]
            best_idx = np.argmin(impacts)
            valid_actions[best_idx] = True

        return valid_actions


def example_forecast_planning():
    """
    Example of using weather forecast for departure time planning.
    """
    from src.weather import WeatherService

    service = WeatherService()

    # Find optimal departure in next 6 hours
    optimal_time, optimal_impact = service.find_optimal_departure_window(
        56.1629, 10.2039, max_delay_hours=6  # Aarhus
    )

    print(f"Optimal departure: {optimal_time}")
    print(f"Expected impact: {optimal_impact.impact_score}")
    print(f"Expected condition: {optimal_impact.driving_condition.value}")


class WeatherAwareRLEnvironment:
    """
    Example RL environment wrapper that includes weather state.

    This demonstrates how to integrate the weather module with
    a reinforcement learning environment for route optimization.
    """

    def __init__(self, base_env):
        """
        Initialize weather-aware environment.

        Args:
            base_env: Base RL environment for route optimization
        """
        from src.weather import WeatherService

        self.base_env = base_env
        self.weather_service = WeatherService()

        # Weather features add 14 dimensions to state
        self.weather_feature_dim = 14

    def get_state(self) -> np.ndarray:
        """Get current state including weather features."""
        # Get base state from environment
        base_state = self.base_env.get_state()

        # Get current position from environment
        lat, lon = self.base_env.get_current_position()

        # Get weather features
        weather_features = self.weather_service.get_weather_features_for_rl(lat, lon)

        # Combine states
        combined_state = np.concatenate([base_state, np.array(weather_features)])

        return combined_state

    def step(self, action):
        """
        Take a step in the environment.

        Modifies reward based on weather conditions.
        """
        # Execute base action
        next_state, reward, done, info = self.base_env.step(action)

        # Get weather impact at new position
        lat, lon = self.base_env.get_current_position()
        _, impact = self.weather_service.get_weather_at_location(lat, lon)

        # Modify reward based on weather
        weather_penalty = impact.impact_score * 10
        modified_reward = reward - weather_penalty

        # Adjust travel time estimate
        info["weather_speed_factor"] = impact.speed_factor
        info["weather_condition"] = impact.driving_condition.value

        # Get combined state
        combined_next_state = self.get_state()

        return combined_next_state, modified_reward, done, info

    def reset(self):
        """Reset environment."""
        self.base_env.reset()
        return self.get_state()


if __name__ == "__main__":
    print("=" * 60)
    print("Weather Integration Examples")
    print("=" * 60)

    print("\n1. Basic Usage:")
    print("-" * 40)
    example_basic_usage()

    print("\n2. Route Assessment:")
    print("-" * 40)
    example_route_assessment()

    print("\n3. RL State Integration:")
    print("-" * 40)
    example_rl_state_integration()

    print("\n4. Forecast Planning:")
    print("-" * 40)
    example_forecast_planning()
