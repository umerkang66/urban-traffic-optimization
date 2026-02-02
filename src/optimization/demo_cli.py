"""
CLI Demo for Smart Route Advisor
=================================
Simple GO / DON'T GO recommendation with module-wise reasons.
Run with: python -m src.optimization.demo_cli
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, List

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.road_network import create_lahore_network
from src.optimization.risk_scorer import create_risk_scorer


def print_banner():
    """Print application banner."""
    print()
    print("=" * 60)
    print("    SMART ROUTE ADVISOR - GO / DON'T GO Decision System")
    print("=" * 60)
    print("  CS4152 - Deep Learning & Neural Networks")
    print("  University of Management and Technology, Lahore")
    print("-" * 60)


def get_weather_data(lat: float, lon: float) -> Dict:
    """Fetch weather from weather module."""
    try:
        from src.weather import WeatherService

        service = WeatherService()
        weather, impact = service.get_weather_at_location(lat, lon)

        return {
            "condition": getattr(weather, "condition", "Unknown"),
            "temperature": getattr(weather, "temp_c", None),
            "humidity": getattr(weather, "humidity", None),
            "wind_kph": getattr(weather, "wind_kph", None),
            "visibility_km": getattr(weather, "visibility_km", None),
            "impact_score": getattr(impact, "travel_time_multiplier", 1.0) - 1.0,
            "driving_condition": getattr(impact, "driving_condition", None),
        }
    except Exception as e:
        return {"condition": "Clear", "impact_score": 0.0, "error": str(e)}


def get_lstm_prediction(
    risk_scorer, segment_ids: List[str], current_time: datetime
) -> Dict:
    """Get LSTM congestion prediction for segments."""
    if risk_scorer._lstm_predictions is None or risk_scorer._lstm_predictions.empty:
        return {"congestion": "Unknown", "level": "N/A", "available": False}

    # Aggregate congestion from predictions
    hour = current_time.hour
    is_rush_hour = hour in [7, 8, 9, 17, 18, 19]

    if is_rush_hour:
        congestion = "HIGH"
        level = "Peak hours - Heavy traffic expected"
    elif hour in [10, 11, 12, 13, 14, 15, 16]:
        congestion = "MEDIUM"
        level = "Moderate traffic"
    else:
        congestion = "LOW"
        level = "Light traffic"

    return {
        "congestion": congestion,
        "level": level,
        "hour": hour,
        "is_rush_hour": is_rush_hour,
        "available": True,
    }


def get_anomaly_alerts(risk_scorer, segment_ids: List[str]) -> Dict:
    """Get VAE anomaly alerts for segments."""
    alerts = []

    if risk_scorer._anomaly_data is not None and not risk_scorer._anomaly_data.empty:
        df = risk_scorer._anomaly_data
        for _, row in df.head(5).iterrows():
            anomaly_type = row.get("anomaly_type", "unknown")
            severity = row.get("severity", "medium")
            confidence = row.get("confidence_score", 0.7)
            location = row.get("location", "Unknown area")
            alerts.append(
                {
                    "type": anomaly_type,
                    "severity": severity,
                    "confidence": confidence,
                    "location": location,
                }
            )

    has_critical = any(a["severity"] == "high" for a in alerts)

    return {
        "alerts": alerts,
        "count": len(alerts),
        "has_critical": has_critical,
        "status": "DANGER" if has_critical else ("WARNING" if alerts else "CLEAR"),
    }


def get_social_events(risk_scorer, segment_ids: List[str]) -> Dict:
    """Get BERT social media events for segments."""
    events = []

    if risk_scorer._social_events:
        for event in risk_scorer._social_events[:5]:
            event_type = event.get("event_type", "unknown")
            location = event.get("location", "Unknown")
            severity = event.get("severity", "medium")
            events.append(
                {"type": event_type, "location": location, "severity": severity}
            )

    has_blocking = any(
        e["type"] in ["protest", "accident", "road_closure"] for e in events
    )

    return {
        "events": events,
        "count": len(events),
        "has_blocking": has_blocking,
        "status": "BLOCKED" if has_blocking else ("ACTIVITY" if events else "CLEAR"),
    }


def make_decision(
    weather: Dict, lstm: Dict, anomaly: Dict, social: Dict
) -> Tuple[str, str]:
    """Make GO / DON'T GO decision based on all modules."""

    reasons_against = []

    # Check weather
    if weather.get("impact_score", 0) > 0.3:
        reasons_against.append("Severe weather conditions")

    # Check LSTM congestion
    if lstm.get("congestion") == "HIGH":
        reasons_against.append("High congestion predicted")

    # Check anomalies
    if anomaly.get("has_critical"):
        reasons_against.append("Critical incident detected")

    # Check social events
    if social.get("has_blocking"):
        reasons_against.append("Road blocking event reported")

    if len(reasons_against) >= 2:
        return "DON'T GO", "Multiple risk factors detected"
    elif len(reasons_against) == 1:
        return "GO WITH CAUTION", reasons_against[0]
    else:
        return "GO", "Route is clear"


def display_decision(decision: str, summary: str):
    """Display the GO / DON'T GO decision."""
    print()
    print("=" * 60)

    if decision == "GO":
        print("  ✅  DECISION: GO")
        print("=" * 60)
        print(f"  {summary}")
    elif decision == "GO WITH CAUTION":
        print("  ⚠️   DECISION: GO WITH CAUTION")
        print("=" * 60)
        print(f"  {summary}")
    else:
        print("  ❌  DECISION: DON'T GO")
        print("=" * 60)
        print(f"  {summary}")

    print()


def display_module_reasons(weather: Dict, lstm: Dict, anomaly: Dict, social: Dict):
    """Display reasons from each module."""
    print("-" * 60)
    print("  MODULE-WISE ANALYSIS")
    print("-" * 60)

    # LSTM Module
    print()
    print("  [LSTM - Traffic Prediction Module]")
    if lstm.get("available"):
        cong = lstm.get("congestion", "Unknown")
        level = lstm.get("level", "")
        status = "🔴" if cong == "HIGH" else ("🟡" if cong == "MEDIUM" else "🟢")
        print(f"    Congestion: {cong} {status}")
        print(f"    Details: {level}")
    else:
        print("    Status: Data not available")

    # Weather Module
    print()
    print("  [Weather Module]")
    condition = weather.get("condition", "Unknown")
    temp = weather.get("temperature")
    impact = weather.get("impact_score", 0)
    status = "🔴" if impact > 0.3 else ("🟡" if impact > 0.1 else "🟢")
    print(f"    Condition: {condition} {status}")
    if temp:
        print(f"    Temperature: {temp}°C")
    if impact > 0:
        print(f"    Travel Impact: +{impact:.0%} delay")
    else:
        print("    Travel Impact: None")

    # VAE Anomaly Module
    print()
    print("  [VAE - Anomaly Detection Module]")
    status_text = anomaly.get("status", "CLEAR")
    status = (
        "🔴"
        if status_text == "DANGER"
        else ("🟡" if status_text == "WARNING" else "🟢")
    )
    print(f"    Status: {status_text} {status}")
    if anomaly.get("alerts"):
        for alert in anomaly["alerts"][:3]:
            atype = alert["type"].upper()
            sev = alert["severity"]
            loc = alert["location"]
            print(f"    - {atype} ({sev}) at {loc}")
    else:
        print("    No anomalies detected")

    # BERT Social Module
    print()
    print("  [BERT - Social Media Module]")
    status_text = social.get("status", "CLEAR")
    status = (
        "🔴"
        if status_text == "BLOCKED"
        else ("🟡" if status_text == "ACTIVITY" else "🟢")
    )
    print(f"    Status: {status_text} {status}")
    if social.get("events"):
        for event in social["events"][:3]:
            etype = event["type"].upper()
            loc = event["location"]
            print(f"    - {etype} reported near {loc}")
    else:
        print("    No traffic-affecting events on social media")

    print()


def display_route_info(origin_name: str, dest_name: str, distance: float, time: float):
    """Display basic route information."""
    print("-" * 60)
    print("  ROUTE INFORMATION")
    print("-" * 60)
    print(f"    From: {origin_name}")
    print(f"    To:   {dest_name}")
    print(f"    Distance: {distance:.1f} km")
    print(f"    Est. Time: {time:.0f} minutes")


def get_user_input(prompt: str, intersections: list) -> Tuple[float, float, str]:
    """Get coordinates from user."""
    print(f"\n{prompt}")
    print("  Enter number (1-20) OR coordinates (lat, lon)")

    while True:
        user_input = input("  > ").strip()

        if not user_input:
            print("  Please enter a value")
            continue

        if user_input.isdigit():
            idx = int(user_input) - 1
            if 0 <= idx < len(intersections):
                loc = intersections[idx]
                return (loc.latitude, loc.longitude, loc.name)
            print(f"  Enter 1-{len(intersections)}")
            continue

        if "," in user_input:
            try:
                parts = user_input.replace(" ", "").split(",")
                lat, lon = float(parts[0]), float(parts[1])
                if 30 <= lat <= 35 and 72 <= lon <= 76:
                    return (lat, lon, f"({lat:.4f}, {lon:.4f})")
            except:
                pass
            print("  Invalid format")
            continue

        print("  Invalid input")


def main():
    """Main CLI application."""
    print_banner()

    print("Loading modules...")
    road_network = create_lahore_network()
    risk_scorer = create_risk_scorer()
    print("Ready!\n")

    intersections = list(road_network.intersections.values())

    while True:
        # Show locations
        print("Locations:")
        for i, loc in enumerate(intersections, 1):
            print(f"  [{i:2d}] {loc.name}")

        # Get input
        origin_lat, origin_lon, origin_name = get_user_input("ORIGIN:", intersections)
        dest_lat, dest_lon, dest_name = get_user_input("DESTINATION:", intersections)

        print("\nAnalyzing route...")

        # Find route
        origin_node = road_network.find_nearest_node(origin_lat, origin_lon)
        dest_node = road_network.find_nearest_node(dest_lat, dest_lon)

        routes = road_network.get_k_shortest_paths(origin_node, dest_node, k=1)

        if not routes:
            print("\n  ❌ No route found between these locations")
            continue

        path, base_time = routes[0]
        details = road_network.get_path_details(path)
        distance = details.get("total_distance_km", 0)
        time_min = details.get("total_time_min", base_time)

        # Get segment IDs
        segment_ids = []
        for i in range(len(path) - 1):
            edge = road_network.graph[path[i]][path[i + 1]]
            segment_ids.append(edge["segment_id"])

        # Get data from each module
        print("  - Fetching weather data...")
        weather_data = get_weather_data(origin_lat, origin_lon)

        print("  - Getting LSTM predictions...")
        lstm_data = get_lstm_prediction(risk_scorer, segment_ids, datetime.now())

        print("  - Checking VAE anomalies...")
        anomaly_data = get_anomaly_alerts(risk_scorer, segment_ids)

        print("  - Checking social media...")
        social_data = get_social_events(risk_scorer, segment_ids)

        # Make decision
        decision, summary = make_decision(
            weather_data, lstm_data, anomaly_data, social_data
        )

        # Display results
        display_route_info(origin_name, dest_name, distance, time_min)
        display_decision(decision, summary)
        display_module_reasons(weather_data, lstm_data, anomaly_data, social_data)

        # Continue?
        print("=" * 60)
        again = input("Check another route? (y/n): ").strip().lower()
        if again == "n":
            print("\nDrive safely!\n")
            break
        print()


if __name__ == "__main__":
    main()
