"""
Weather Impact Calculator for Route Optimization.

Calculates driving condition scores based on weather data
for use in reinforcement learning route optimization.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum

from .config import WeatherConfig
from .weather_client import WeatherCondition, WeatherForecastHour

logger = logging.getLogger(__name__)


class DrivingCondition(Enum):
    """Driving condition severity levels."""

    EXCELLENT = "excellent"
    GOOD = "good"
    MODERATE = "moderate"
    POOR = "poor"
    HAZARDOUS = "hazardous"


class WeatherHazard(Enum):
    """Types of weather hazards affecting driving."""

    NONE = "none"
    RAIN = "rain"
    HEAVY_RAIN = "heavy_rain"
    SNOW = "snow"
    ICE = "ice"
    FOG = "fog"
    STRONG_WIND = "strong_wind"
    EXTREME_HEAT = "extreme_heat"
    THUNDERSTORM = "thunderstorm"


@dataclass
class WeatherImpact:
    """Weather impact assessment for route optimization."""

    # Overall impact score (0.0 = no impact, 1.0 = severe impact)
    impact_score: float

    # Individual factor scores (0.0 to 1.0)
    visibility_impact: float
    precipitation_impact: float
    wind_impact: float
    temperature_impact: float

    # Driving condition assessment
    driving_condition: DrivingCondition

    # Active hazards
    hazards: List[WeatherHazard]

    # Speed reduction factor (1.0 = no reduction, 0.5 = 50% slower)
    speed_factor: float

    # Recommended caution level (0-10)
    caution_level: int

    # Human-readable description
    description: str

    # Raw weather data
    weather_data: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "impact_score": self.impact_score,
            "visibility_impact": self.visibility_impact,
            "precipitation_impact": self.precipitation_impact,
            "wind_impact": self.wind_impact,
            "temperature_impact": self.temperature_impact,
            "driving_condition": self.driving_condition.value,
            "hazards": [h.value for h in self.hazards],
            "speed_factor": self.speed_factor,
            "caution_level": self.caution_level,
            "description": self.description,
        }

    def to_rl_features(self) -> List[float]:
        """
        Convert to feature vector for reinforcement learning.

        Returns:
            List of normalized features for RL state representation
        """
        # Hazard one-hot encoding
        hazard_features = [
            1.0 if WeatherHazard.RAIN in self.hazards else 0.0,
            1.0 if WeatherHazard.HEAVY_RAIN in self.hazards else 0.0,
            1.0 if WeatherHazard.SNOW in self.hazards else 0.0,
            1.0 if WeatherHazard.ICE in self.hazards else 0.0,
            1.0 if WeatherHazard.FOG in self.hazards else 0.0,
            1.0 if WeatherHazard.STRONG_WIND in self.hazards else 0.0,
            1.0 if WeatherHazard.THUNDERSTORM in self.hazards else 0.0,
        ]

        return [
            self.impact_score,
            self.visibility_impact,
            self.precipitation_impact,
            self.wind_impact,
            self.temperature_impact,
            self.speed_factor,
            self.caution_level / 10.0,  # Normalize to 0-1
        ] + hazard_features


class WeatherImpactCalculator:
    """
    Calculator for weather impact on driving conditions.

    Used by the reinforcement learning route optimizer to assess
    weather-related risks and adjust route decisions.
    """

    # Weather condition codes from WeatherAPI.com that indicate hazardous conditions
    RAIN_CODES = {1063, 1180, 1183, 1186, 1189, 1192, 1195, 1240, 1243, 1246}
    HEAVY_RAIN_CODES = {1192, 1195, 1243, 1246, 1276}
    SNOW_CODES = {1066, 1114, 1210, 1213, 1216, 1219, 1222, 1225, 1255, 1258}
    THUNDERSTORM_CODES = {1087, 1273, 1276, 1279, 1282}
    FOG_CODES = {1030, 1135, 1147}
    ICE_CODES = {1069, 1072, 1168, 1171, 1198, 1201, 1237, 1249, 1252, 1261, 1264}

    def __init__(self, config: Optional[WeatherConfig] = None):
        """
        Initialize the weather impact calculator.

        Args:
            config: Weather configuration with thresholds
        """
        self.config = config or WeatherConfig()
        logger.info("Weather impact calculator initialized")

    def calculate_visibility_impact(self, visibility_km: float) -> float:
        """
        Calculate impact score based on visibility.

        Args:
            visibility_km: Visibility in kilometers

        Returns:
            Impact score (0.0 = clear, 1.0 = very poor visibility)
        """
        if visibility_km >= self.config.visibility_good:
            return 0.0
        elif visibility_km >= self.config.visibility_moderate:
            # Linear interpolation between good and moderate
            return 0.3 * (
                1
                - (visibility_km - self.config.visibility_moderate)
                / (self.config.visibility_good - self.config.visibility_moderate)
            )
        elif visibility_km >= self.config.visibility_poor:
            # Linear interpolation between moderate and poor
            return 0.3 + 0.4 * (
                1
                - (visibility_km - self.config.visibility_poor)
                / (self.config.visibility_moderate - self.config.visibility_poor)
            )
        else:
            # Very poor visibility
            return min(
                1.0, 0.7 + 0.3 * (1 - visibility_km / self.config.visibility_poor)
            )

    def calculate_precipitation_impact(self, precipitation_mm: float) -> float:
        """
        Calculate impact score based on precipitation.

        Args:
            precipitation_mm: Precipitation in mm per hour

        Returns:
            Impact score (0.0 = dry, 1.0 = heavy precipitation)
        """
        if precipitation_mm <= 0:
            return 0.0
        elif precipitation_mm <= self.config.precipitation_light:
            return 0.2 * (precipitation_mm / self.config.precipitation_light)
        elif precipitation_mm <= self.config.precipitation_moderate:
            return 0.2 + 0.4 * (
                (precipitation_mm - self.config.precipitation_light)
                / (self.config.precipitation_moderate - self.config.precipitation_light)
            )
        elif precipitation_mm <= self.config.precipitation_heavy:
            return 0.6 + 0.3 * (
                (precipitation_mm - self.config.precipitation_moderate)
                / (self.config.precipitation_heavy - self.config.precipitation_moderate)
            )
        else:
            return 1.0

    def calculate_wind_impact(self, wind_kph: float, gust_kph: float = 0) -> float:
        """
        Calculate impact score based on wind conditions.

        Args:
            wind_kph: Wind speed in km/h
            gust_kph: Wind gust speed in km/h

        Returns:
            Impact score (0.0 = calm, 1.0 = dangerous winds)
        """
        # Use maximum of sustained wind and gusts
        effective_wind = max(wind_kph, gust_kph * 0.8)

        if effective_wind <= self.config.wind_light:
            return 0.0
        elif effective_wind <= self.config.wind_moderate:
            return 0.3 * (
                (effective_wind - self.config.wind_light)
                / (self.config.wind_moderate - self.config.wind_light)
            )
        elif effective_wind <= self.config.wind_strong:
            return 0.3 + 0.4 * (
                (effective_wind - self.config.wind_moderate)
                / (self.config.wind_strong - self.config.wind_moderate)
            )
        else:
            return min(
                1.0, 0.7 + 0.3 * ((effective_wind - self.config.wind_strong) / 40)
            )

    def calculate_temperature_impact(self, temperature_c: float) -> float:
        """
        Calculate impact score based on temperature (affects road conditions).

        Args:
            temperature_c: Temperature in Celsius

        Returns:
            Impact score (0.0 = ideal, 1.0 = dangerous conditions)
        """
        if self.config.temp_cold <= temperature_c <= self.config.temp_hot:
            return 0.0
        elif temperature_c < self.config.temp_freezing:
            # Below freezing - icy conditions likely
            return min(1.0, 0.5 + 0.5 * abs(temperature_c) / 10)
        elif temperature_c < self.config.temp_cold:
            # Cold but above freezing
            return (
                0.2
                * (self.config.temp_cold - temperature_c)
                / (self.config.temp_cold - self.config.temp_freezing)
            )
        else:
            # Hot conditions
            excess_heat = temperature_c - self.config.temp_hot
            return min(0.5, 0.1 * excess_heat / 5)

    def identify_hazards(self, weather: WeatherCondition) -> List[WeatherHazard]:
        """
        Identify active weather hazards.

        Args:
            weather: Current weather condition

        Returns:
            List of active weather hazards
        """
        hazards = []

        condition_code = weather.condition_code

        # Check for specific hazards based on condition codes
        if condition_code in self.THUNDERSTORM_CODES:
            hazards.append(WeatherHazard.THUNDERSTORM)

        if condition_code in self.HEAVY_RAIN_CODES:
            hazards.append(WeatherHazard.HEAVY_RAIN)
        elif condition_code in self.RAIN_CODES:
            hazards.append(WeatherHazard.RAIN)

        if condition_code in self.SNOW_CODES:
            hazards.append(WeatherHazard.SNOW)

        if condition_code in self.ICE_CODES:
            hazards.append(WeatherHazard.ICE)

        if condition_code in self.FOG_CODES:
            hazards.append(WeatherHazard.FOG)
        elif weather.visibility_km < self.config.visibility_poor:
            hazards.append(WeatherHazard.FOG)

        # Wind hazard
        if (
            weather.wind_kph >= self.config.wind_strong
            or weather.gust_kph >= self.config.wind_strong * 1.2
        ):
            hazards.append(WeatherHazard.STRONG_WIND)

        # Temperature hazard - check for ice conditions
        if weather.temperature_c <= self.config.temp_freezing:
            if WeatherHazard.ICE not in hazards:
                hazards.append(WeatherHazard.ICE)

        # Extreme heat
        if weather.temperature_c >= self.config.temp_hot + 5:
            hazards.append(WeatherHazard.EXTREME_HEAT)

        if not hazards:
            hazards.append(WeatherHazard.NONE)

        return hazards

    def calculate_speed_factor(
        self, impact_score: float, hazards: List[WeatherHazard]
    ) -> float:
        """
        Calculate recommended speed reduction factor.

        Args:
            impact_score: Overall weather impact score
            hazards: List of active hazards

        Returns:
            Speed factor (1.0 = normal speed, 0.5 = 50% of normal)
        """
        base_factor = 1.0 - (impact_score * 0.4)  # Max 40% reduction from base impact

        # Additional reductions for specific hazards
        hazard_reductions = {
            WeatherHazard.ICE: 0.15,
            WeatherHazard.HEAVY_RAIN: 0.1,
            WeatherHazard.SNOW: 0.15,
            WeatherHazard.FOG: 0.1,
            WeatherHazard.THUNDERSTORM: 0.1,
            WeatherHazard.STRONG_WIND: 0.05,
        }

        for hazard in hazards:
            if hazard in hazard_reductions:
                base_factor -= hazard_reductions[hazard]

        return max(0.3, base_factor)  # Minimum 30% of normal speed

    def determine_driving_condition(
        self, impact_score: float, hazards: List[WeatherHazard]
    ) -> DrivingCondition:
        """
        Determine overall driving condition category.

        Args:
            impact_score: Overall weather impact score
            hazards: List of active hazards

        Returns:
            Driving condition category
        """
        # Check for hazardous conditions first
        severe_hazards = {
            WeatherHazard.ICE,
            WeatherHazard.THUNDERSTORM,
            WeatherHazard.HEAVY_RAIN,
        }
        if any(h in severe_hazards for h in hazards):
            return DrivingCondition.HAZARDOUS

        if impact_score >= 0.7:
            return DrivingCondition.HAZARDOUS
        elif impact_score >= 0.5:
            return DrivingCondition.POOR
        elif impact_score >= 0.3:
            return DrivingCondition.MODERATE
        elif impact_score >= 0.1:
            return DrivingCondition.GOOD
        else:
            return DrivingCondition.EXCELLENT

    def generate_description(
        self,
        weather: WeatherCondition,
        hazards: List[WeatherHazard],
        driving_condition: DrivingCondition,
    ) -> str:
        """
        Generate human-readable description of conditions.

        Args:
            weather: Current weather condition
            hazards: List of active hazards
            driving_condition: Overall driving condition

        Returns:
            Description string
        """
        parts = []

        # Weather summary
        parts.append(f"{weather.condition_text}, {weather.temperature_c:.1f}°C")

        # Wind if significant
        if weather.wind_kph >= self.config.wind_light:
            parts.append(f"Wind: {weather.wind_kph:.0f} km/h {weather.wind_direction}")

        # Visibility if reduced
        if weather.visibility_km < self.config.visibility_good:
            parts.append(f"Visibility: {weather.visibility_km:.1f} km")

        # Hazards
        active_hazards = [h for h in hazards if h != WeatherHazard.NONE]
        if active_hazards:
            hazard_names = [h.value.replace("_", " ").title() for h in active_hazards]
            parts.append(f"Hazards: {', '.join(hazard_names)}")

        # Driving recommendation
        condition_advice = {
            DrivingCondition.EXCELLENT: "Ideal driving conditions.",
            DrivingCondition.GOOD: "Good driving conditions.",
            DrivingCondition.MODERATE: "Drive with caution.",
            DrivingCondition.POOR: "Reduce speed and increase following distance.",
            DrivingCondition.HAZARDOUS: "Consider delaying travel if possible.",
        }
        parts.append(condition_advice[driving_condition])

        return " | ".join(parts)

    def calculate_impact(self, weather: WeatherCondition) -> WeatherImpact:
        """
        Calculate comprehensive weather impact assessment.

        Args:
            weather: Current weather condition data

        Returns:
            WeatherImpact object with all assessments
        """
        # Calculate individual impacts
        visibility_impact = self.calculate_visibility_impact(weather.visibility_km)
        precipitation_impact = self.calculate_precipitation_impact(
            weather.precipitation_mm
        )
        wind_impact = self.calculate_wind_impact(weather.wind_kph, weather.gust_kph)
        temperature_impact = self.calculate_temperature_impact(weather.temperature_c)

        # Overall impact (weighted average)
        weights = {
            "visibility": 0.25,
            "precipitation": 0.35,
            "wind": 0.2,
            "temperature": 0.2,
        }

        impact_score = (
            weights["visibility"] * visibility_impact
            + weights["precipitation"] * precipitation_impact
            + weights["wind"] * wind_impact
            + weights["temperature"] * temperature_impact
        )

        # Identify hazards
        hazards = self.identify_hazards(weather)

        # Calculate speed factor
        speed_factor = self.calculate_speed_factor(impact_score, hazards)

        # Determine driving condition
        driving_condition = self.determine_driving_condition(impact_score, hazards)

        # Calculate caution level (0-10)
        caution_level = min(
            10,
            int(impact_score * 10)
            + len([h for h in hazards if h != WeatherHazard.NONE]),
        )

        # Generate description
        description = self.generate_description(weather, hazards, driving_condition)

        return WeatherImpact(
            impact_score=round(impact_score, 3),
            visibility_impact=round(visibility_impact, 3),
            precipitation_impact=round(precipitation_impact, 3),
            wind_impact=round(wind_impact, 3),
            temperature_impact=round(temperature_impact, 3),
            driving_condition=driving_condition,
            hazards=hazards,
            speed_factor=round(speed_factor, 3),
            caution_level=caution_level,
            description=description,
            weather_data=weather.to_dict(),
        )

    def calculate_route_impact(
        self, weather_conditions: List[WeatherCondition]
    ) -> Tuple[WeatherImpact, List[WeatherImpact]]:
        """
        Calculate weather impact for an entire route.

        Args:
            weather_conditions: List of weather conditions along route

        Returns:
            Tuple of (aggregate impact, list of individual impacts)
        """
        if not weather_conditions:
            raise ValueError("No weather conditions provided")

        individual_impacts = [self.calculate_impact(w) for w in weather_conditions]

        # Aggregate impact - use worst conditions for safety
        max_impact = max(imp.impact_score for imp in individual_impacts)
        min_speed_factor = min(imp.speed_factor for imp in individual_impacts)
        worst_condition = max(
            individual_impacts, key=lambda x: x.impact_score
        ).driving_condition

        # Combine all hazards
        all_hazards = set()
        for imp in individual_impacts:
            all_hazards.update(imp.hazards)
        all_hazards.discard(WeatherHazard.NONE)
        if not all_hazards:
            all_hazards.add(WeatherHazard.NONE)

        # Average impacts
        avg_visibility = sum(imp.visibility_impact for imp in individual_impacts) / len(
            individual_impacts
        )
        avg_precipitation = sum(
            imp.precipitation_impact for imp in individual_impacts
        ) / len(individual_impacts)
        avg_wind = sum(imp.wind_impact for imp in individual_impacts) / len(
            individual_impacts
        )
        avg_temperature = sum(
            imp.temperature_impact for imp in individual_impacts
        ) / len(individual_impacts)

        aggregate_impact = WeatherImpact(
            impact_score=round(max_impact, 3),
            visibility_impact=round(avg_visibility, 3),
            precipitation_impact=round(avg_precipitation, 3),
            wind_impact=round(avg_wind, 3),
            temperature_impact=round(avg_temperature, 3),
            driving_condition=worst_condition,
            hazards=list(all_hazards),
            speed_factor=round(min_speed_factor, 3),
            caution_level=max(imp.caution_level for imp in individual_impacts),
            description=f"Route weather: {len(weather_conditions)} waypoints assessed. Worst condition: {worst_condition.value}",
        )

        return aggregate_impact, individual_impacts
