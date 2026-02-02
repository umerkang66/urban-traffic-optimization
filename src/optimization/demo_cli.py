"""
CLI Demo for Smart Route Advisor
=================================
Terminal-based interface for route recommendations.
Run with: python -m src.optimization.demo_cli
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.route_advisor import create_route_advisor
from src.optimization.explainer import create_explainer

# Try to import weather service
try:
    from src.weather.service import WeatherService

    WEATHER_AVAILABLE = True
except ImportError:
    WEATHER_AVAILABLE = False


def print_header():
    """Print application header."""
    print("\n" + "=" * 60)
    print("🚗  SMART ROUTE ADVISOR - Urban Traffic Optimization")
    print("=" * 60)
    print("Deep Learning & Neural Networks Project")
    print("University of Management and Technology, Lahore")
    print("-" * 60)


def print_intersections(advisor):
    """Print available intersections."""
    print("\n📍 Available Locations:")
    print("-" * 40)
    intersections = list(advisor.road_network.intersections.values())
    for i, intersection in enumerate(intersections, 1):
        print(f"  {i:2d}. {intersection.name}")
        print(f"      ({intersection.latitude:.4f}, {intersection.longitude:.4f})")
    print("-" * 40)
    return intersections


def get_coordinates_from_user(prompt: str, intersections: list) -> Tuple[float, float]:
    """Get coordinates from user - either by selection or manual input."""
    print(f"\n{prompt}")
    print("  Enter location number (1-20) OR")
    print("  Enter GPS coordinates as: lat,lon (e.g., 31.5204,74.3587)")

    while True:
        user_input = input("  > ").strip()

        if not user_input:
            print("  ❌ Please enter a value")
            continue

        # Check if it's a number (location selection)
        if user_input.isdigit():
            idx = int(user_input) - 1
            if 0 <= idx < len(intersections):
                intersection = intersections[idx]
                print(f"  ✅ Selected: {intersection.name}")
                return (intersection.latitude, intersection.longitude)
            else:
                print(f"  ❌ Invalid selection. Enter 1-{len(intersections)}")
                continue

        # Check if it's coordinates
        if "," in user_input:
            try:
                parts = user_input.split(",")
                lat = float(parts[0].strip())
                lon = float(parts[1].strip())
                if (
                    30 <= lat <= 35 and 72 <= lon <= 76
                ):  # Rough bounds for Lahore region
                    print(f"  ✅ Coordinates: ({lat}, {lon})")
                    return (lat, lon)
                else:
                    print("  ❌ Coordinates seem outside Lahore region")
                    continue
            except (ValueError, IndexError):
                print("  ❌ Invalid format. Use: lat,lon")
                continue

        print("  ❌ Invalid input. Enter number or coordinates")


def fetch_weather_auto(latitude: float, longitude: float) -> Tuple[str, float, dict]:
    """Fetch weather automatically from weather module."""
    if not WEATHER_AVAILABLE:
        print("  ⚠️  Weather module not available, using clear weather")
        return "Clear", 0.0, {}

    try:
        weather_service = WeatherService()
        weather, impact = weather_service.get_weather_at_location(latitude, longitude)

        # Extract condition and impact score
        condition = weather.condition if hasattr(weather, "condition") else "Unknown"
        impact_score = (
            impact.travel_time_multiplier - 1.0
            if hasattr(impact, "travel_time_multiplier")
            else 0.0
        )
        impact_score = max(0.0, min(1.0, impact_score))  # Clamp to 0-1

        weather_data = {
            "condition": condition,
            "impact_score": impact_score,
            "temperature": getattr(weather, "temp_c", None),
            "humidity": getattr(weather, "humidity", None),
            "wind_speed": getattr(weather, "wind_kph", None),
        }

        return condition, impact_score, weather_data
    except Exception as e:
        print(f"  ⚠️  Could not fetch weather: {e}")
        print("  ⚠️  Using clear weather as default")
        return "Clear", 0.0, {}


def print_route_recommendation(response):
    """Print the route recommendation in a formatted way."""
    rec = response.recommendation

    print("\n" + "=" * 60)
    print("✅ RECOMMENDED ROUTE")
    print("=" * 60)

    # Path
    path = rec.path_names
    if path:
        print(f"\n📌 Route:")
        for i, location in enumerate(path):
            prefix = "   ├──" if i < len(path) - 1 else "   └──"
            print(f"{prefix} {location}")

    # Metrics
    print(f"\n📊 Route Statistics:")
    print(f"   ⏱️  Estimated Time: {rec.estimated_time_min:.0f} minutes")
    print(f"   📏 Distance: {rec.distance_km:.1f} km")
    print(f"   ⚠️  Risk Level: {rec.risk_level} ({rec.risk_score:.0%})")
    print(f"   🎯 Confidence: {rec.confidence:.0%}")

    # Hazards avoided
    if rec.hazards_avoided:
        print(f"\n🚫 Hazards Avoided:")
        for hazard in rec.hazards_avoided[:5]:
            for factor in hazard.get("factors", [])[:1]:
                detail = factor.get("detail", "Unknown")
                conf = factor.get("confidence", 0)
                source = factor.get("type", "unknown").title()
                print(f"   • {detail}")
                print(f"     (Source: {source}, Confidence: {conf:.0%})")

    # Weather impact
    if response.weather_impact:
        condition = response.weather_impact.get("condition", "")
        impact = response.weather_impact.get("impact_score", 0)
        if impact > 0:
            print(f"\n🌧️  Weather Impact:")
            print(f"   Condition: {condition}")
            print(f"   Travel impact: {impact:.0%}")


def print_alternatives(response):
    """Print alternative routes."""
    alternatives = response.alternatives

    if not alternatives:
        return

    print("\n" + "-" * 60)
    print("🔄 ALTERNATIVE ROUTES")
    print("-" * 60)

    for i, alt in enumerate(alternatives[:3], 1):
        alt_dict = alt.to_dict()
        path_short = " → ".join(alt_dict["path"][:4])
        if len(alt_dict["path"]) > 4:
            path_short += " → ..."

        print(f"\n  Route {i + 1}:")
        print(f"    Path: {path_short}")
        print(
            f"    Time: {alt_dict['estimated_time_min']:.0f} min | Distance: {alt_dict['distance_km']:.1f} km"
        )
        print(f"    Risk: {alt_dict['risk_level']} ({alt_dict['risk_score']:.0%})")


def print_active_alerts(response):
    """Print active alerts."""
    alerts = response.active_alerts

    if not alerts:
        return

    print("\n" + "-" * 60)
    print("🚨 ACTIVE ALERTS")
    print("-" * 60)

    for alert in alerts[:5]:
        category = alert.get("category", "unknown")
        location = alert.get("location", "Unknown")
        severity = alert.get("severity", "unknown")
        source = alert.get("source", "Unknown")

        icon = {
            "accident": "🚗",
            "breakdown": "🔧",
            "protest": "📢",
            "road_closure": "🚧",
            "congestion": "🚦",
        }.get(category, "⚠️")

        print(f"  {icon} {category.title()} at {location}")
        print(f"     Severity: {severity} | Source: {source}")


def print_explanation(response):
    """Print detailed explanation."""
    print("\n" + "-" * 60)
    print("📝 DETAILED EXPLANATION")
    print("-" * 60)
    print(response.explanation)


def print_json_output(response):
    """Print JSON output for debugging."""
    import json

    print("\n" + "-" * 60)
    print("🔧 JSON OUTPUT")
    print("-" * 60)
    print(json.dumps(response.to_dict(), indent=2))


def main():
    """Main CLI application."""
    print_header()

    # Initialize advisor
    print("\n⏳ Initializing Route Advisor...")
    advisor = create_route_advisor(use_rl=False)
    print("✅ Ready!")

    while True:
        # Show available intersections
        intersections = print_intersections(advisor)

        # Get origin
        origin = get_coordinates_from_user("📍 ORIGIN (Starting Point):", intersections)

        # Get destination
        destination = get_coordinates_from_user(
            "🎯 DESTINATION (End Point):", intersections
        )

        # Auto-fetch weather from weather module
        print("\n🌤️  Fetching weather data...")
        weather_condition, weather_impact, weather_data = fetch_weather_auto(
            origin[0], origin[1]
        )
        print(f"  ✅ Weather: {weather_condition} (Impact: {weather_impact:.0%})")
        if weather_data.get("temperature"):
            print(f"     Temperature: {weather_data['temperature']}°C")

        # Set weather data
        advisor.set_weather_data(
            {"condition": weather_condition, "impact_score": weather_impact}
        )

        # Get departure time
        print(f"\n🕐 Departure Time: {datetime.now().strftime('%I:%M %p, %B %d, %Y')}")

        # Get recommendation
        print("\n⏳ Analyzing routes...")
        print("   • Checking anomaly alerts (VAE)...")
        print("   • Checking social media events (BERT)...")
        print("   • Checking weather conditions...")
        print("   • Loading traffic predictions (LSTM)...")
        print("   • Computing optimal route...")

        response = advisor.get_recommendation(
            origin=origin, destination=destination, departure_time=datetime.now()
        )

        # Print results
        print_route_recommendation(response)
        print_alternatives(response)
        print_active_alerts(response)
        print_explanation(response)

        # Ask for JSON output
        show_json = input("\n📋 Show JSON output? (y/n) [n]: ").strip().lower()
        if show_json == "y":
            print_json_output(response)

        # Continue or exit
        print("\n" + "=" * 60)
        again = input("🔄 Get another route? (y/n) [y]: ").strip().lower()
        if again == "n":
            print("\n👋 Thank you for using Smart Route Advisor!")
            print("   Drive safe! 🚗\n")
            break


if __name__ == "__main__":
    main()
