"""
CLI Demo for Smart Route Advisor
=================================
Terminal-based interface for route recommendations.
Run with: python -m src.optimization.demo_cli
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, Optional

# Setup path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.route_advisor import create_route_advisor


class WeatherFetcher:
    """Handles weather data fetching from the weather module."""

    def __init__(self):
        self.service = None
        self.available = False
        self._initialize()

    def _initialize(self):
        """Try to initialize the weather service."""
        try:
            from src.weather import WeatherService

            self.service = WeatherService()
            self.available = True
        except Exception as e:
            print(f"  [Note] Weather service not available: {e}")
            self.available = False

    def fetch(self, lat: float, lon: float) -> Dict:
        """Fetch weather for given coordinates."""
        if not self.available or self.service is None:
            return {"condition": "Clear", "impact_score": 0.0}

        try:
            weather, impact = self.service.get_weather_at_location(lat, lon)

            condition = getattr(weather, "condition", "Unknown")
            temp = getattr(weather, "temp_c", None)
            humidity = getattr(weather, "humidity", None)

            # Get impact score from travel time multiplier
            multiplier = getattr(impact, "travel_time_multiplier", 1.0)
            impact_score = max(0.0, min(1.0, multiplier - 1.0))

            return {
                "condition": condition,
                "impact_score": impact_score,
                "temperature": temp,
                "humidity": humidity,
            }
        except Exception as e:
            print(f"  [Warning] Weather fetch failed: {e}")
            return {"condition": "Clear", "impact_score": 0.0}


def print_banner():
    """Print the application banner."""
    print()
    print("=" * 65)
    print("       SMART ROUTE ADVISOR - Urban Traffic Optimization")
    print("=" * 65)
    print("  Deep Learning & Neural Networks Course Project (CS4152)")
    print("  University of Management and Technology, Lahore")
    print("-" * 65)
    print()


def get_intersections(advisor):
    """Get list of available intersections."""
    return list(advisor.road_network.intersections.values())


def display_locations(intersections):
    """Display available locations to user."""
    print("Available Locations:")
    print("-" * 50)
    for i, loc in enumerate(intersections, 1):
        print(f"  [{i:2d}] {loc.name}")
        print(f"       Coordinates: ({loc.latitude:.4f}, {loc.longitude:.4f})")
    print("-" * 50)


def get_user_coordinates(prompt: str, intersections: list) -> Tuple[float, float]:
    """
    Get coordinates from user input.
    User can either select a numbered location or enter GPS coordinates.
    """
    print(f"\n{prompt}")
    print("  Options:")
    print("    - Enter a number (1-20) to select from the list above")
    print("    - Enter GPS coordinates as: latitude, longitude")
    print("    - Example: 31.5204, 74.3587")

    while True:
        user_input = input("\n  Your choice: ").strip()

        if not user_input:
            print("  [Error] Please enter a value.")
            continue

        # Check if user entered a number (location selection)
        if user_input.isdigit():
            idx = int(user_input) - 1
            if 0 <= idx < len(intersections):
                selected = intersections[idx]
                print(f"  [OK] Selected: {selected.name}")
                return (selected.latitude, selected.longitude)
            else:
                print(
                    f"  [Error] Please enter a number between 1 and {len(intersections)}."
                )
                continue

        # Check if user entered coordinates
        if "," in user_input:
            try:
                parts = user_input.replace(" ", "").split(",")
                lat = float(parts[0])
                lon = float(parts[1])

                # Validate coordinates are in Pakistan/Lahore region
                if 30.0 <= lat <= 35.0 and 72.0 <= lon <= 76.0:
                    print(f"  [OK] Coordinates: ({lat:.4f}, {lon:.4f})")
                    return (lat, lon)
                else:
                    print("  [Error] Coordinates are outside the Lahore region.")
                    continue
            except (ValueError, IndexError):
                print("  [Error] Invalid format. Use: latitude, longitude")
                continue

        print("  [Error] Invalid input. Enter a number or coordinates.")


def display_route_result(response):
    """Display the route recommendation results."""
    rec = response.recommendation

    print()
    print("=" * 65)
    print("  RECOMMENDED ROUTE")
    print("=" * 65)

    # Display the path
    print("\n  Path:")
    for i, location in enumerate(rec.path_names):
        if i == 0:
            prefix = "  [START]"
        elif i == len(rec.path_names) - 1:
            prefix = "  [END]  "
        else:
            prefix = "    |    "
        print(f"  {prefix} {location}")

    # Display statistics
    print("\n  Route Statistics:")
    print(f"    - Estimated Time    : {rec.estimated_time_min:.1f} minutes")
    print(f"    - Distance          : {rec.distance_km:.2f} km")
    print(f"    - Risk Level        : {rec.risk_level}")
    print(f"    - Risk Score        : {rec.risk_score:.1%}")
    print(f"    - Confidence        : {rec.confidence:.1%}")

    # Display hazards if any
    if rec.hazards_avoided:
        print("\n  Hazards Avoided:")
        for hazard in rec.hazards_avoided[:3]:
            factors = hazard.get("factors", [])
            for factor in factors[:1]:
                detail = factor.get("detail", "Unknown hazard")
                source = factor.get("type", "unknown").upper()
                print(f"    - [{source}] {detail}")

    # Display weather impact
    if response.weather_impact:
        impact = response.weather_impact.get("impact_score", 0)
        condition = response.weather_impact.get("condition", "Unknown")
        if impact > 0:
            print(f"\n  Weather Impact:")
            print(f"    - Condition: {condition}")
            print(f"    - Travel time impact: +{impact:.0%}")


def display_alternatives(response):
    """Display alternative routes."""
    alternatives = response.alternatives

    if not alternatives:
        return

    print()
    print("-" * 65)
    print("  ALTERNATIVE ROUTES")
    print("-" * 65)

    for i, alt in enumerate(alternatives[:3], 2):
        path_str = " -> ".join(alt.path_names[:4])
        if len(alt.path_names) > 4:
            path_str += " -> ..."

        print(f"\n  Route {i}:")
        print(f"    Path: {path_str}")
        print(
            f"    Time: {alt.estimated_time_min:.1f} min | Distance: {alt.distance_km:.2f} km"
        )
        print(f"    Risk: {alt.risk_level} ({alt.risk_score:.1%})")


def display_alerts(response):
    """Display active alerts."""
    alerts = response.active_alerts

    if not alerts:
        return

    print()
    print("-" * 65)
    print("  ACTIVE ALERTS")
    print("-" * 65)

    for alert in alerts[:5]:
        category = alert.get("category", "unknown").upper()
        location = alert.get("location", "Unknown")
        severity = alert.get("severity", "unknown")
        print(f"  [{category}] {location} - Severity: {severity}")


def display_explanation(response):
    """Display the detailed explanation."""
    print()
    print("-" * 65)
    print("  EXPLANATION")
    print("-" * 65)
    print(f"  {response.explanation}")


def main():
    """Main application entry point."""
    print_banner()

    # Initialize components
    print("Initializing Smart Route Advisor...")
    print("  - Loading road network (Lahore)...")
    print("  - Loading risk scorer (VAE Anomaly, BERT Social, LSTM)...")

    advisor = create_route_advisor(use_rl=False)
    weather_fetcher = WeatherFetcher()

    print("  - Ready!")

    # Main loop
    while True:
        # Get available locations
        intersections = get_intersections(advisor)

        print()
        display_locations(intersections)

        # Get origin from user
        origin = get_user_coordinates("ORIGIN (Starting Point):", intersections)

        # Get destination from user
        destination = get_user_coordinates("DESTINATION (End Point):", intersections)

        # Auto-fetch weather
        print("\n  Fetching weather data...")
        weather_data = weather_fetcher.fetch(origin[0], origin[1])
        print(f"  [OK] Weather: {weather_data['condition']}")
        if weather_data.get("temperature"):
            print(f"       Temperature: {weather_data['temperature']}C")

        # Set weather in advisor
        advisor.set_weather_data(weather_data)

        # Show departure time
        now = datetime.now()
        print(f"\n  Departure Time: {now.strftime('%I:%M %p, %B %d, %Y')}")

        # Analyze routes
        print("\n  Analyzing routes...")
        print("    - Checking anomaly alerts (VAE)...")
        print("    - Checking social media events (BERT)...")
        print("    - Checking weather conditions...")
        print("    - Loading traffic predictions (LSTM)...")
        print("    - Computing optimal route...")

        # Get recommendation
        response = advisor.get_recommendation(
            origin=origin, destination=destination, departure_time=now
        )

        # Display results
        display_route_result(response)
        display_alternatives(response)
        display_alerts(response)
        display_explanation(response)

        # Ask to continue
        print()
        print("=" * 65)
        again = input("  Get another route? (y/n) [y]: ").strip().lower()
        if again == "n":
            print("\n  Thank you for using Smart Route Advisor!")
            print("  Drive safely!\n")
            break


if __name__ == "__main__":
    main()
