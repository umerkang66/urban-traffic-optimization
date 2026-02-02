"""
Weather API Client for WeatherAPI.com integration.

Fetches current and forecast weather data for GPS coordinates.
"""

import os
import json
import time
import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, asdict

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import WeatherConfig

logger = logging.getLogger(__name__)


@dataclass
class WeatherCondition:
    """Structured weather condition data."""

    # Location info
    latitude: float
    longitude: float
    location_name: str
    region: str
    country: str
    timezone: str
    local_time: str

    # Current conditions
    temperature_c: float
    temperature_f: float
    feels_like_c: float
    feels_like_f: float
    humidity: int
    cloud_cover: int

    # Wind
    wind_kph: float
    wind_mph: float
    wind_degree: int
    wind_direction: str
    gust_kph: float

    # Precipitation & Visibility
    precipitation_mm: float
    visibility_km: float
    uv_index: float

    # Condition
    condition_text: str
    condition_code: int
    is_day: bool

    # Timestamps
    last_updated: str
    fetched_at: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_api_response(cls, data: Dict[str, Any]) -> "WeatherCondition":
        """Create from WeatherAPI.com response."""
        location = data.get("location", {})
        current = data.get("current", {})
        condition = current.get("condition", {})

        return cls(
            latitude=location.get("lat", 0.0),
            longitude=location.get("lon", 0.0),
            location_name=location.get("name", "Unknown"),
            region=location.get("region", ""),
            country=location.get("country", ""),
            timezone=location.get("tz_id", ""),
            local_time=location.get("localtime", ""),
            temperature_c=current.get("temp_c", 0.0),
            temperature_f=current.get("temp_f", 0.0),
            feels_like_c=current.get("feelslike_c", 0.0),
            feels_like_f=current.get("feelslike_f", 0.0),
            humidity=current.get("humidity", 0),
            cloud_cover=current.get("cloud", 0),
            wind_kph=current.get("wind_kph", 0.0),
            wind_mph=current.get("wind_mph", 0.0),
            wind_degree=current.get("wind_degree", 0),
            wind_direction=current.get("wind_dir", ""),
            gust_kph=current.get("gust_kph", 0.0),
            precipitation_mm=current.get("precip_mm", 0.0),
            visibility_km=current.get("vis_km", 10.0),
            uv_index=current.get("uv", 0.0),
            condition_text=condition.get("text", "Unknown"),
            condition_code=condition.get("code", 0),
            is_day=bool(current.get("is_day", 1)),
            last_updated=current.get("last_updated", ""),
            fetched_at=datetime.now().isoformat(),
        )


@dataclass
class WeatherForecastHour:
    """Hourly forecast data."""

    time: str
    temperature_c: float
    feels_like_c: float
    humidity: int
    cloud_cover: int
    wind_kph: float
    wind_direction: str
    precipitation_mm: float
    chance_of_rain: int
    chance_of_snow: int
    visibility_km: float
    condition_text: str
    condition_code: int
    is_day: bool

    @classmethod
    def from_api_response(cls, data: Dict[str, Any]) -> "WeatherForecastHour":
        """Create from WeatherAPI.com hourly forecast response."""
        condition = data.get("condition", {})

        return cls(
            time=data.get("time", ""),
            temperature_c=data.get("temp_c", 0.0),
            feels_like_c=data.get("feelslike_c", 0.0),
            humidity=data.get("humidity", 0),
            cloud_cover=data.get("cloud", 0),
            wind_kph=data.get("wind_kph", 0.0),
            wind_direction=data.get("wind_dir", ""),
            precipitation_mm=data.get("precip_mm", 0.0),
            chance_of_rain=data.get("chance_of_rain", 0),
            chance_of_snow=data.get("chance_of_snow", 0),
            visibility_km=data.get("vis_km", 10.0),
            condition_text=condition.get("text", "Unknown"),
            condition_code=condition.get("code", 0),
            is_day=bool(data.get("is_day", 1)),
        )


class WeatherAPIClient:
    """Client for WeatherAPI.com API."""

    def __init__(self, config: Optional[WeatherConfig] = None):
        """
        Initialize the weather API client.

        Args:
            config: Weather configuration. If None, loads from environment.
        """
        self.config = config or WeatherConfig.from_env()
        self.config.validate()

        # Setup session with retry logic
        self.session = self._create_session()

        # Cache for weather data
        self._cache: Dict[str, Tuple[datetime, Any]] = {}

        logger.info("Weather API client initialized")

    def _create_session(self) -> requests.Session:
        """Create a requests session with retry logic."""
        session = requests.Session()

        retry_strategy = Retry(
            total=self.config.max_retries,
            backoff_factor=self.config.retry_delay,
            status_forcelist=[429, 500, 502, 503, 504],
        )

        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        return session

    def _get_cache_key(self, endpoint: str, params: Dict[str, Any]) -> str:
        """Generate a cache key for the request."""
        key_data = f"{endpoint}:{json.dumps(params, sort_keys=True)}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def _get_from_cache(self, cache_key: str) -> Optional[Any]:
        """Get data from cache if not expired."""
        if not self.config.enable_cache:
            return None

        if cache_key in self._cache:
            cached_time, data = self._cache[cache_key]
            ttl = timedelta(minutes=self.config.cache_ttl_minutes)

            if datetime.now() - cached_time < ttl:
                logger.debug(f"Cache hit for key: {cache_key[:8]}...")
                return data
            else:
                del self._cache[cache_key]

        return None

    def _set_cache(self, cache_key: str, data: Any) -> None:
        """Store data in cache."""
        if self.config.enable_cache:
            self._cache[cache_key] = (datetime.now(), data)

    def _make_request(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make a request to the WeatherAPI.com API.

        Args:
            endpoint: API endpoint (e.g., 'current.json', 'forecast.json')
            params: Query parameters

        Returns:
            API response as dictionary
        """
        # Add API key to params
        params["key"] = self.config.api_key

        # Check cache first
        cache_key = self._get_cache_key(
            endpoint, {k: v for k, v in params.items() if k != "key"}
        )
        cached_data = self._get_from_cache(cache_key)
        if cached_data is not None:
            return cached_data

        url = f"{self.config.api_base_url}/{endpoint}"

        try:
            response = self.session.get(
                url, params=params, timeout=self.config.request_timeout
            )
            response.raise_for_status()

            data = response.json()

            # Cache successful response
            self._set_cache(cache_key, data)

            return data

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                raise ValueError("Invalid API key") from e
            elif e.response.status_code == 400:
                error_data = e.response.json()
                raise ValueError(
                    f"Bad request: {error_data.get('error', {}).get('message', str(e))}"
                ) from e
            raise
        except requests.exceptions.RequestException as e:
            logger.error(f"Weather API request failed: {e}")
            raise

    def get_current_weather(
        self, latitude: float, longitude: float
    ) -> WeatherCondition:
        """
        Get current weather for GPS coordinates.

        Args:
            latitude: GPS latitude
            longitude: GPS longitude

        Returns:
            WeatherCondition object with current weather data
        """
        params = {
            "q": f"{latitude},{longitude}",
            "aqi": "no",  # Air quality data (no for free tier)
        }

        logger.info(f"Fetching current weather for ({latitude}, {longitude})")

        data = self._make_request("current.json", params)
        return WeatherCondition.from_api_response(data)

    def get_forecast(
        self, latitude: float, longitude: float, days: int = 1
    ) -> Tuple[WeatherCondition, List[WeatherForecastHour]]:
        """
        Get weather forecast for GPS coordinates.

        Args:
            latitude: GPS latitude
            longitude: GPS longitude
            days: Number of forecast days (1-3 for free tier)

        Returns:
            Tuple of (current weather, list of hourly forecasts)
        """
        params = {
            "q": f"{latitude},{longitude}",
            "days": min(days, 3),  # Free tier limit
            "aqi": "no",
            "alerts": "no",
        }

        logger.info(f"Fetching {days}-day forecast for ({latitude}, {longitude})")

        data = self._make_request("forecast.json", params)

        current = WeatherCondition.from_api_response(data)

        # Parse hourly forecasts
        hourly_forecasts = []
        forecast_days = data.get("forecast", {}).get("forecastday", [])

        for day in forecast_days:
            hours = day.get("hour", [])
            for hour_data in hours:
                hourly_forecasts.append(
                    WeatherForecastHour.from_api_response(hour_data)
                )

        return current, hourly_forecasts

    def get_weather_by_location_name(self, location: str) -> WeatherCondition:
        """
        Get current weather by location name.

        Args:
            location: Location name (city, address, etc.)

        Returns:
            WeatherCondition object with current weather data
        """
        params = {"q": location, "aqi": "no"}

        logger.info(f"Fetching current weather for location: {location}")

        data = self._make_request("current.json", params)
        return WeatherCondition.from_api_response(data)

    def get_weather_for_route(
        self, waypoints: List[Tuple[float, float]]
    ) -> List[WeatherCondition]:
        """
        Get weather data for multiple waypoints along a route.

        Args:
            waypoints: List of (latitude, longitude) tuples

        Returns:
            List of WeatherCondition objects for each waypoint
        """
        logger.info(f"Fetching weather for {len(waypoints)} waypoints")

        weather_data = []
        for lat, lon in waypoints:
            try:
                weather = self.get_current_weather(lat, lon)
                weather_data.append(weather)
            except Exception as e:
                logger.warning(f"Failed to get weather for ({lat}, {lon}): {e}")

        return weather_data

    def clear_cache(self) -> None:
        """Clear the weather data cache."""
        self._cache.clear()
        logger.info("Weather cache cleared")
