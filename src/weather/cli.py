"""
Command Line Interface for Weather Integration Module.

Usage:
    python -m src.weather.cli current --lat 56.1629 --lon 10.2039
    python -m src.weather.cli forecast --lat 56.1629 --lon 10.2039 --hours 6
    python -m src.weather.cli route --start "56.1629,10.2039" --end "55.6761,12.5683"
    python -m src.weather.cli location --name "Aarhus, Denmark"
"""

import argparse
import json
import sys
import logging
from typing import List, Tuple

from .service import WeatherService
from .config import WeatherConfig


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


def parse_coordinates(coord_string: str) -> Tuple[float, float]:
    """Parse 'lat,lon' string to tuple."""
    parts = coord_string.split(",")
    if len(parts) != 2:
        raise ValueError(f"Invalid coordinate format: {coord_string}. Use 'lat,lon'")
    return float(parts[0].strip()), float(parts[1].strip())


def cmd_current(args):
    """Get current weather at coordinates."""
    service = WeatherService()

    weather, impact = service.get_weather_at_location(args.lat, args.lon)

    print("\n" + "=" * 60)
    print(f"WEATHER AT ({args.lat}, {args.lon})")
    print("=" * 60)
    print(f"\nLocation: {weather.location_name}, {weather.region}, {weather.country}")
    print(f"Local Time: {weather.local_time}")
    print(f"\nConditions: {weather.condition_text}")
    print(
        f"Temperature: {weather.temperature_c}°C (feels like {weather.feels_like_c}°C)"
    )
    print(f"Humidity: {weather.humidity}%")
    print(f"Wind: {weather.wind_kph} km/h {weather.wind_direction}")
    print(f"Visibility: {weather.visibility_km} km")
    print(f"Precipitation: {weather.precipitation_mm} mm")

    print("\n" + "-" * 60)
    print("DRIVING IMPACT ASSESSMENT")
    print("-" * 60)
    print(f"\nOverall Impact Score: {impact.impact_score:.2f}")
    print(f"Driving Condition: {impact.driving_condition.value.upper()}")
    print(
        f"Speed Factor: {impact.speed_factor:.2f} ({(1-impact.speed_factor)*100:.0f}% reduction)"
    )
    print(f"Caution Level: {impact.caution_level}/10")

    hazards = [h.value for h in impact.hazards if h.value != "none"]
    if hazards:
        print(f"Active Hazards: {', '.join(hazards)}")
    else:
        print("Active Hazards: None")

    print(f"\nDescription: {impact.description}")

    if args.json:
        print("\n" + "-" * 60)
        print("JSON OUTPUT")
        print("-" * 60)
        print(
            json.dumps(
                {"weather": weather.to_dict(), "impact": impact.to_dict()}, indent=2
            )
        )

    if args.rl_features:
        print("\n" + "-" * 60)
        print("RL STATE FEATURES")
        print("-" * 60)
        features = impact.to_rl_features()
        print(f"Feature vector ({len(features)} dimensions): {features}")


def cmd_forecast(args):
    """Get weather forecast."""
    service = WeatherService()

    forecasts = service.get_forecast_impact(args.lat, args.lon, args.hours)

    print("\n" + "=" * 60)
    print(f"WEATHER FORECAST ({args.hours} hours)")
    print("=" * 60)

    for time_str, impact in forecasts:
        condition_emoji = {
            "excellent": "☀️",
            "good": "🌤️",
            "moderate": "⛅",
            "poor": "🌧️",
            "hazardous": "⛈️",
        }.get(impact.driving_condition.value, "")

        print(f"\n{time_str}")
        print(
            f"  {condition_emoji} {impact.driving_condition.value.upper()} | "
            f"Impact: {impact.impact_score:.2f} | "
            f"Speed factor: {impact.speed_factor:.2f}"
        )


def cmd_route(args):
    """Assess weather for a route."""
    service = WeatherService()

    start = parse_coordinates(args.start)
    end = parse_coordinates(args.end)

    waypoints = [start, end]
    if args.via:
        for via in args.via:
            waypoints.insert(-1, parse_coordinates(via))

    assessment = service.assess_route_weather(waypoints)

    print("\n" + "=" * 60)
    print("ROUTE WEATHER ASSESSMENT")
    print("=" * 60)

    print(f"\nRoute: {assessment.start_coords} → {assessment.end_coords}")
    print(f"Waypoints assessed: {assessment.waypoint_count}")

    print("\n" + "-" * 60)
    print("AGGREGATE CONDITIONS")
    print("-" * 60)

    agg = assessment.aggregate_impact
    print(f"\nOverall Impact Score: {agg.impact_score:.2f}")
    print(f"Driving Condition: {agg.driving_condition.value.upper()}")
    print(f"Speed Factor: {agg.speed_factor:.2f}")
    print(f"Travel Time Multiplier: {assessment.estimated_travel_time_multiplier:.2f}x")

    if assessment.recommended_departure_delay > 0:
        print(
            f"\n⚠️  Recommended delay: {assessment.recommended_departure_delay} minutes"
        )

    print(f"\nDescription: {agg.description}")

    if args.json:
        print("\n" + "-" * 60)
        print("JSON OUTPUT")
        print("-" * 60)
        print(json.dumps(assessment.to_dict(), indent=2))


def cmd_location(args):
    """Get weather by location name."""
    service = WeatherService()

    weather = service.client.get_weather_by_location_name(args.name)
    impact = service.calculator.calculate_impact(weather)

    print("\n" + "=" * 60)
    print(f"WEATHER FOR: {args.name}")
    print("=" * 60)
    print(
        f"\nResolved to: {weather.location_name}, {weather.region}, {weather.country}"
    )
    print(f"Coordinates: ({weather.latitude}, {weather.longitude})")
    print(f"\nConditions: {weather.condition_text}")
    print(f"Temperature: {weather.temperature_c}°C")
    print(f"Driving Condition: {impact.driving_condition.value.upper()}")


def cmd_optimal(args):
    """Find optimal departure time."""
    service = WeatherService()

    optimal_time, optimal_impact = service.find_optimal_departure_window(
        args.lat, args.lon, args.hours
    )

    print("\n" + "=" * 60)
    print(f"OPTIMAL DEPARTURE WINDOW (next {args.hours} hours)")
    print("=" * 60)

    print(f"\nOptimal departure: {optimal_time}")
    print(f"Impact score: {optimal_impact.impact_score:.2f}")
    print(f"Driving condition: {optimal_impact.driving_condition.value}")
    print(f"Speed factor: {optimal_impact.speed_factor:.2f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Weather Integration CLI for Urban Traffic Optimization"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Current weather command
    current_parser = subparsers.add_parser("current", help="Get current weather")
    current_parser.add_argument("--lat", type=float, required=True, help="Latitude")
    current_parser.add_argument("--lon", type=float, required=True, help="Longitude")
    current_parser.add_argument("--json", action="store_true", help="Output JSON")
    current_parser.add_argument(
        "--rl-features", action="store_true", help="Show RL state features"
    )

    # Forecast command
    forecast_parser = subparsers.add_parser("forecast", help="Get weather forecast")
    forecast_parser.add_argument("--lat", type=float, required=True, help="Latitude")
    forecast_parser.add_argument("--lon", type=float, required=True, help="Longitude")
    forecast_parser.add_argument(
        "--hours", type=int, default=6, help="Hours to forecast (default: 6)"
    )

    # Route command
    route_parser = subparsers.add_parser("route", help="Assess route weather")
    route_parser.add_argument(
        "--start", required=True, help="Start coordinates (lat,lon)"
    )
    route_parser.add_argument("--end", required=True, help="End coordinates (lat,lon)")
    route_parser.add_argument("--via", nargs="*", help="Via waypoints (lat,lon)")
    route_parser.add_argument("--json", action="store_true", help="Output JSON")

    # Location command
    location_parser = subparsers.add_parser(
        "location", help="Get weather by location name"
    )
    location_parser.add_argument("--name", required=True, help="Location name")

    # Optimal departure command
    optimal_parser = subparsers.add_parser(
        "optimal", help="Find optimal departure time"
    )
    optimal_parser.add_argument("--lat", type=float, required=True, help="Latitude")
    optimal_parser.add_argument("--lon", type=float, required=True, help="Longitude")
    optimal_parser.add_argument(
        "--hours", type=int, default=6, help="Max delay hours (default: 6)"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    setup_logging(args.verbose)

    try:
        commands = {
            "current": cmd_current,
            "forecast": cmd_forecast,
            "route": cmd_route,
            "location": cmd_location,
            "optimal": cmd_optimal,
        }
        commands[args.command](args)

    except Exception as e:
        logging.error(f"Error: {e}")
        if args.verbose:
            raise
        sys.exit(1)


if __name__ == "__main__":
    main()


#  python -m src.weather.cli route --start "31.453096,74.288245" --end "31.460574,74.303564"


# curl -s "https://api.weatherapi.com/v1/current.json?key=4e800b1cbba549ef9a065626212504&q=31.453096,74.288245" | python -m json.tool
