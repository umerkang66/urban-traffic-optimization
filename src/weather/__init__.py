"""
Weather Integration Module for Urban Traffic Optimization.

Provides weather data fetching from WeatherAPI.com and impact calculations
for use in reinforcement learning-based route optimization.

Example usage:
    from src.weather import WeatherService, get_weather, get_rl_weather_features

    # Using the service class
    service = WeatherService()
    weather, impact = service.get_weather_at_location(56.1629, 10.2039)
    print(f"Temperature: {weather.temperature_c}°C")
    print(f"Driving condition: {impact.driving_condition.value}")

    # Get features for RL
    features = service.get_weather_features_for_rl(56.1629, 10.2039)

    # Assess a route
    route = [(56.1629, 10.2039), (55.6761, 12.5683)]  # Aarhus to Copenhagen
    assessment = service.assess_route_weather(route)
    print(f"Speed factor: {assessment.aggregate_impact.speed_factor}")

    # Convenience functions
    weather, impact = get_weather(56.1629, 10.2039)
    features = get_rl_weather_features(56.1629, 10.2039)
"""

from .config import WeatherConfig
from .weather_client import WeatherAPIClient, WeatherCondition, WeatherForecastHour
from .impact_calculator import (
    WeatherImpactCalculator,
    WeatherImpact,
    DrivingCondition,
    WeatherHazard,
)
from .service import (
    WeatherService,
    RouteWeatherAssessment,
    get_weather,
    get_rl_weather_features,
    assess_route,
)

__all__ = [
    # Config
    "WeatherConfig",
    # Client
    "WeatherAPIClient",
    "WeatherCondition",
    "WeatherForecastHour",
    # Impact Calculator
    "WeatherImpactCalculator",
    "WeatherImpact",
    "DrivingCondition",
    "WeatherHazard",
    # Service
    "WeatherService",
    "RouteWeatherAssessment",
    # Convenience functions
    "get_weather",
    "get_rl_weather_features",
    "assess_route",
]
