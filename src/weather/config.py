"""
Configuration for Weather Integration Module.

Handles API keys, endpoints, and weather parameters for route optimization.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class WeatherConfig:
    """Configuration for the weather integration module."""

    # API Configuration
    api_key: str = field(default_factory=lambda: os.getenv("WEATHER_API_KEY", ""))
    api_base_url: str = "https://api.weatherapi.com/v1"

    # Rate limiting
    max_qps: int = 50
    request_timeout: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0

    # Data paths
    project_root: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent
    )
    cache_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent
        / "data"
        / "weather_cache"
    )

    # Cache settings
    cache_ttl_minutes: int = 15  # Weather data cache TTL
    enable_cache: bool = True

    # Weather impact thresholds for route optimization
    # Visibility thresholds (km)
    visibility_poor: float = 1.0
    visibility_moderate: float = 5.0
    visibility_good: float = 10.0

    # Precipitation thresholds (mm/h)
    precipitation_light: float = 2.5
    precipitation_moderate: float = 7.5
    precipitation_heavy: float = 50.0

    # Wind speed thresholds (km/h)
    wind_light: float = 20.0
    wind_moderate: float = 40.0
    wind_strong: float = 60.0

    # Temperature thresholds (°C) - for icy road conditions
    temp_freezing: float = 0.0
    temp_cold: float = 5.0
    temp_hot: float = 35.0

    # Default location (Aarhus, Denmark - matching CityPulse data)
    default_latitude: float = 56.1629
    default_longitude: float = 10.2039

    def __post_init__(self):
        """Initialize configuration and create directories."""
        # Load API key from environment if not set
        if not self.api_key:
            self.api_key = os.getenv("WEATHER_API_KEY", "")

        # Create cache directory if it doesn't exist
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "WeatherConfig":
        """Create configuration from environment variables."""
        from dotenv import load_dotenv

        # Load .env file
        env_path = Path(__file__).parent.parent.parent / ".env"
        load_dotenv(env_path)

        return cls(
            api_key=os.getenv("WEATHER_API_KEY", ""),
        )

    def validate(self) -> bool:
        """Validate the configuration."""
        if not self.api_key:
            raise ValueError("WEATHER_API_KEY is not set in environment variables")
        return True
