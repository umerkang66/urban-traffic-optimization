"""
Weather Service - High-level interface for weather integration.

Provides a unified API for fetching weather data and calculating impacts
for use in route optimization reinforcement learning.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

from .config import WeatherConfig
from .weather_client import WeatherAPIClient, WeatherCondition, WeatherForecastHour
from .impact_calculator import (
    WeatherImpactCalculator,
    WeatherImpact,
    DrivingCondition,
    WeatherHazard,
)

logger = logging.getLogger(__name__)


@dataclass
class RouteWeatherAssessment:
    """Complete weather assessment for a route."""

    # Route info
    start_coords: Tuple[float, float]
    end_coords: Tuple[float, float]
    waypoint_count: int

    # Weather assessment
    aggregate_impact: WeatherImpact
    waypoint_impacts: List[WeatherImpact]

    # RL features
    rl_state_features: List[float]

    # Recommendations
    recommended_departure_delay: int  # minutes
    estimated_travel_time_multiplier: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "start_coords": self.start_coords,
            "end_coords": self.end_coords,
            "waypoint_count": self.waypoint_count,
            "aggregate_impact": self.aggregate_impact.to_dict(),
            "waypoint_impacts": [imp.to_dict() for imp in self.waypoint_impacts],
            "rl_state_features": self.rl_state_features,
            "recommended_departure_delay": self.recommended_departure_delay,
            "estimated_travel_time_multiplier": self.estimated_travel_time_multiplier,
        }


class WeatherService:
    """
    High-level weather service for route optimization.

    Combines weather API access with impact calculations
    to provide actionable data for RL-based route optimization.
    """

    def __init__(self, config: Optional[WeatherConfig] = None):
        """
        Initialize the weather service.

        Args:
            config: Weather configuration. If None, loads from environment.
        """
        self.config = config or WeatherConfig.from_env()
        self.client = WeatherAPIClient(self.config)
        self.calculator = WeatherImpactCalculator(self.config)

        logger.info("Weather service initialized")

    def get_weather_at_location(
        self, latitude: float, longitude: float
    ) -> Tuple[WeatherCondition, WeatherImpact]:
        """
        Get weather and impact assessment for a single location.

        Args:
            latitude: GPS latitude
            longitude: GPS longitude

        Returns:
            Tuple of (weather condition, weather impact)
        """
        weather = self.client.get_current_weather(latitude, longitude)
        impact = self.calculator.calculate_impact(weather)

        return weather, impact

    def get_weather_features_for_rl(
        self, latitude: float, longitude: float
    ) -> List[float]:
        """
        Get weather features formatted for reinforcement learning state.

        Args:
            latitude: GPS latitude
            longitude: GPS longitude

        Returns:
            List of normalized features for RL state representation
        """
        weather = self.client.get_current_weather(latitude, longitude)
        impact = self.calculator.calculate_impact(weather)

        return impact.to_rl_features()

    def assess_route_weather(
        self, waypoints: List[Tuple[float, float]], include_intermediate: bool = True
    ) -> RouteWeatherAssessment:
        """
        Assess weather conditions along a route.

        Args:
            waypoints: List of (latitude, longitude) tuples for the route
            include_intermediate: If True, assesses all waypoints;
                                  if False, only start and end

        Returns:
            RouteWeatherAssessment with complete analysis
        """
        if len(waypoints) < 2:
            raise ValueError("Route must have at least 2 waypoints")

        # Determine which points to assess
        if include_intermediate and len(waypoints) > 2:
            # Sample waypoints to avoid too many API calls
            # Use start, end, and up to 3 intermediate points
            if len(waypoints) <= 5:
                points_to_assess = waypoints
            else:
                indices = [
                    0,
                    len(waypoints) // 4,
                    len(waypoints) // 2,
                    3 * len(waypoints) // 4,
                    len(waypoints) - 1,
                ]
                points_to_assess = [waypoints[i] for i in indices]
        else:
            points_to_assess = [waypoints[0], waypoints[-1]]

        # Fetch weather for each point
        weather_conditions = self.client.get_weather_for_route(points_to_assess)

        if not weather_conditions:
            raise RuntimeError("Failed to fetch weather for any waypoints")

        # Calculate impacts
        aggregate_impact, individual_impacts = self.calculator.calculate_route_impact(
            weather_conditions
        )

        # Generate RL features from aggregate impact
        rl_features = aggregate_impact.to_rl_features()

        # Calculate recommendations
        departure_delay = self._recommend_departure_delay(aggregate_impact)
        time_multiplier = 1.0 / aggregate_impact.speed_factor

        return RouteWeatherAssessment(
            start_coords=waypoints[0],
            end_coords=waypoints[-1],
            waypoint_count=len(waypoints),
            aggregate_impact=aggregate_impact,
            waypoint_impacts=individual_impacts,
            rl_state_features=rl_features,
            recommended_departure_delay=departure_delay,
            estimated_travel_time_multiplier=round(time_multiplier, 2),
        )

    def _recommend_departure_delay(self, impact: WeatherImpact) -> int:
        """
        Recommend departure delay based on weather conditions.

        Args:
            impact: Weather impact assessment

        Returns:
            Recommended delay in minutes (0 = depart now)
        """
        if impact.driving_condition == DrivingCondition.EXCELLENT:
            return 0
        elif impact.driving_condition == DrivingCondition.GOOD:
            return 0
        elif impact.driving_condition == DrivingCondition.MODERATE:
            return 0
        elif impact.driving_condition == DrivingCondition.POOR:
            return 30  # Wait 30 minutes
        else:  # HAZARDOUS
            return 60  # Wait 1 hour minimum

    def get_forecast_impact(
        self, latitude: float, longitude: float, hours_ahead: int = 6
    ) -> List[Tuple[str, WeatherImpact]]:
        """
        Get forecasted weather impacts for upcoming hours.

        Args:
            latitude: GPS latitude
            longitude: GPS longitude
            hours_ahead: Number of hours to forecast (max 24)

        Returns:
            List of (time_string, impact) tuples
        """
        _, hourly_forecasts = self.client.get_forecast(latitude, longitude, days=1)

        results = []
        for i, forecast in enumerate(hourly_forecasts[:hours_ahead]):
            # Convert forecast to WeatherCondition-like object for impact calculation
            # Create a temporary condition from forecast data
            pseudo_condition = WeatherCondition(
                latitude=latitude,
                longitude=longitude,
                location_name="",
                region="",
                country="",
                timezone="",
                local_time=forecast.time,
                temperature_c=forecast.temperature_c,
                temperature_f=forecast.temperature_c * 9 / 5 + 32,
                feels_like_c=forecast.feels_like_c,
                feels_like_f=forecast.feels_like_c * 9 / 5 + 32,
                humidity=forecast.humidity,
                cloud_cover=forecast.cloud_cover,
                wind_kph=forecast.wind_kph,
                wind_mph=forecast.wind_kph * 0.621371,
                wind_degree=0,
                wind_direction=forecast.wind_direction,
                gust_kph=forecast.wind_kph * 1.2,  # Estimate
                precipitation_mm=forecast.precipitation_mm,
                visibility_km=forecast.visibility_km,
                uv_index=0,
                condition_text=forecast.condition_text,
                condition_code=forecast.condition_code,
                is_day=forecast.is_day,
                last_updated=forecast.time,
                fetched_at=forecast.time,
            )

            impact = self.calculator.calculate_impact(pseudo_condition)
            results.append((forecast.time, impact))

        return results

    def find_optimal_departure_window(
        self, latitude: float, longitude: float, max_delay_hours: int = 6
    ) -> Tuple[str, WeatherImpact]:
        """
        Find the optimal departure time within a window.

        Args:
            latitude: GPS latitude
            longitude: GPS longitude
            max_delay_hours: Maximum hours willing to delay

        Returns:
            Tuple of (optimal_time, impact_at_optimal_time)
        """
        forecast_impacts = self.get_forecast_impact(
            latitude, longitude, max_delay_hours
        )

        if not forecast_impacts:
            # Return current conditions if no forecast available
            _, impact = self.get_weather_at_location(latitude, longitude)
            return "now", impact

        # Find the time with lowest impact
        optimal = min(forecast_impacts, key=lambda x: x[1].impact_score)
        return optimal

    def clear_cache(self) -> None:
        """Clear the weather data cache."""
        self.client.clear_cache()


# Convenience functions for direct use
def get_weather(
    latitude: float, longitude: float
) -> Tuple[WeatherCondition, WeatherImpact]:
    """
    Get weather and impact for a location.

    Args:
        latitude: GPS latitude
        longitude: GPS longitude

    Returns:
        Tuple of (weather condition, weather impact)
    """
    service = WeatherService()
    return service.get_weather_at_location(latitude, longitude)


def get_rl_weather_features(latitude: float, longitude: float) -> List[float]:
    """
    Get weather features for RL state representation.

    Args:
        latitude: GPS latitude
        longitude: GPS longitude

    Returns:
        List of normalized features
    """
    service = WeatherService()
    return service.get_weather_features_for_rl(latitude, longitude)


def assess_route(waypoints: List[Tuple[float, float]]) -> RouteWeatherAssessment:
    """
    Assess weather conditions for a route.

    Args:
        waypoints: List of (latitude, longitude) tuples

    Returns:
        Complete route weather assessment
    """
    service = WeatherService()
    return service.assess_route_weather(waypoints)
