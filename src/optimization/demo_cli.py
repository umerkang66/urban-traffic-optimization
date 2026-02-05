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
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.road_network import create_lahore_network
from src.optimization.risk_scorer import create_risk_scorer

# Mapping from intersection IDs to readable location names
INTERSECTION_NAMES = {
    "002b485a-3f6603f2": "Johar Town",
    "INT_01": "UMT Johar Town",
    "INT_02": "Faisal Town",
    "INT_03": "Model Town",
    "INT_04": "Liberty Market",
    "INT_05": "Mall Road Junction",
    "INT_06": "Data Darbar",
    "INT_07": "Railway Station",
    "INT_08": "Anarkali",
    "INT_09": "Canal Road",
    "INT_10": "DHA Phase 5",
    "INT_11": "Gulberg III",
    "INT_12": "Jail Road Junction",
    "INT_13": "Garden Town",
    "INT_14": "Cavalry Ground",
    "INT_15": "Packages Mall",
    "INT_16": "Thokar Niaz Baig",
    "INT_17": "Walton Road",
    "INT_18": "Shahdara",
    "INT_19": "GT Road Junction",
    "INT_20": "Ring Road Interchange",
}


def print_banner():
    """Print application banner."""
    print()
    print("=" * 60)
    print("    SMART ROUTE ADVISOR - GO / DON'T GO Decision System")
    print("=" * 60)
    print("  CS4152 - Deep Learning & Neural Networks")
    print("  University of Management and Technology, Lahore")
    print("-" * 60)


def get_intersection_name(intersection_id: str) -> str:
    """Get human-readable name for intersection ID."""
    return INTERSECTION_NAMES.get(intersection_id, intersection_id)


def get_weather_data(lat: float, lon: float) -> Dict:
    """Fetch real-time weather from weather module."""
    try:
        from src.weather import WeatherService

        service = WeatherService()
        weather, impact = service.get_weather_at_location(lat, lon)

        # Use correct attribute names from WeatherCondition class
        return {
            "condition": getattr(weather, "condition_text", "Unknown"),
            "temperature": getattr(weather, "temperature_c", None),
            "humidity": getattr(weather, "humidity", None),
            "wind_kph": getattr(weather, "wind_kph", None),
            "visibility_km": getattr(weather, "visibility_km", None),
            "impact_score": getattr(impact, "travel_time_multiplier", 1.0) - 1.0,
            "driving_condition": getattr(impact, "driving_condition", None),
        }
    except Exception as e:
        return {"condition": "Unknown", "impact_score": 0.0, "error": str(e)}


def get_lstm_prediction(
    risk_scorer, segment_ids: List[str], current_time: datetime
) -> Dict:
    """Get LSTM congestion prediction for segments based on actual prediction data."""
    if risk_scorer._lstm_predictions is None or risk_scorer._lstm_predictions.empty:
        return {"congestion": "Unknown", "level": "N/A", "available": False}

    df = risk_scorer._lstm_predictions
    current_hour = current_time.hour

    # Find the closest timestamp prediction to current time
    # Match by hour (e.g., 23:30 should use 23:00 prediction)
    best_match = None
    best_congestion = "Low"
    best_vehicle_count = 0.0
    best_timestamp = None

    for _, row in df.iterrows():
        try:
            pred_time = pd.to_datetime(row.get("timestamp"))
            pred_hour = pred_time.hour

            # Match predictions for current hour or closest
            if pred_hour == current_hour:
                congestion = row.get("congestion_level", "Low")
                vehicle_count = row.get("predicted_vehicle_count", 0)

                # Take the worst congestion found
                congestion_rank = {"Low": 0, "Medium": 1, "High": 2}
                if congestion_rank.get(congestion, 0) > congestion_rank.get(
                    best_congestion, 0
                ):
                    best_congestion = congestion
                    best_vehicle_count = vehicle_count
                    best_timestamp = pred_time
                    best_match = row
        except:
            continue

    if best_match is not None:
        level_desc = {
            "Low": "Light traffic expected",
            "Medium": "Moderate traffic - expect delays",
            "High": "Heavy congestion - significant delays",
        }
        return {
            "congestion": best_congestion.upper(),
            "level": level_desc.get(best_congestion, "Unknown traffic level"),
            "hour": current_hour,
            "predicted_vehicles": best_vehicle_count,
            "prediction_time": (
                best_timestamp.strftime("%Y-%m-%d %H:%M") if best_timestamp else None
            ),
            "available": True,
        }

    # Fallback if no matching predictions found
    return {
        "congestion": "Unknown",
        "level": "No prediction data for current hour",
        "hour": current_hour,
        "available": False,
    }


def get_anomaly_alerts(risk_scorer, segment_ids: List[str], lstm_data: Dict) -> Dict:
    """Get VAE anomaly alerts for segments with LSTM correlation."""
    alerts = []

    if risk_scorer._anomaly_data is not None and not risk_scorer._anomaly_data.empty:
        df = risk_scorer._anomaly_data
        current_time = datetime.now()

        for _, row in df.head(10).iterrows():
            anomaly_type = row.get("anomaly_type", "unknown")
            severity = row.get("severity", "medium")
            confidence = row.get("confidence_score", 0.7)

            # Get location from intersection_id and map to readable name
            intersection_id = row.get("intersection_id", "")
            location = get_intersection_name(intersection_id)

            # Get timestamp for freshness check
            try:
                anomaly_time = pd.to_datetime(row.get("timestamp"))
                time_diff_hours = abs(
                    (current_time - anomaly_time).total_seconds() / 3600
                )
                is_recent = time_diff_hours <= 6  # Within 6 hours
            except:
                is_recent = True

            # Correlate with LSTM prediction
            lstm_correlation = ""
            if lstm_data.get("available") and lstm_data.get("congestion") in [
                "HIGH",
                "MEDIUM",
            ]:
                lstm_correlation = (
                    f" (correlates with {lstm_data['congestion']} congestion)"
                )

            if (
                confidence > 0.5 and is_recent
            ):  # Only show high-confidence recent alerts
                alerts.append(
                    {
                        "type": anomaly_type,
                        "severity": severity,
                        "confidence": confidence,
                        "location": location,
                        "lstm_correlation": lstm_correlation,
                    }
                )

    # Deduplicate by type and location
    seen = set()
    unique_alerts = []
    for alert in alerts:
        key = (alert["type"], alert["location"])
        if key not in seen:
            seen.add(key)
            unique_alerts.append(alert)

    has_critical = any(a["severity"] == "high" for a in unique_alerts)

    return {
        "alerts": unique_alerts[:5],  # Limit to top 5
        "count": len(unique_alerts),
        "has_critical": has_critical,
        "status": (
            "DANGER" if has_critical else ("WARNING" if unique_alerts else "CLEAR")
        ),
    }


def get_social_events(
    risk_scorer, segment_ids: List[str], origin_name: str, dest_name: str
) -> Dict:
    """Get BERT social media events filtered by route relevance."""
    events = []

    # Keywords to match route locations
    route_keywords = []
    for name in [origin_name, dest_name]:
        # Add the name and its parts
        route_keywords.append(name.lower())
        for part in name.split():
            if len(part) > 3:  # Skip short words
                route_keywords.append(part.lower())

    # Add general Lahore keywords for relevance
    lahore_keywords = [
        "lahore",
        "johar",
        "faisal",
        "model",
        "liberty",
        "mall road",
        "data darbar",
        "railway",
        "anarkali",
        "canal",
        "dha",
        "gulberg",
        "jail road",
        "garden",
        "cavalry",
        "packages",
        "thokar",
        "walton",
        "shahdara",
        "gt road",
        "ring road",
        "motorway",
        "m-2",
    ]

    if risk_scorer._social_events:
        current_time = datetime.now()

        for event in risk_scorer._social_events:
            event_type = event.get("event_type", "unknown")
            location = event.get("location", "Unknown")
            severity = event.get("severity", "medium")
            source_text = event.get("source_text", "")
            affected_roads = event.get("affected_roads", [])

            # Check event freshness (within 24 hours)
            try:
                event_timestamp = event.get("timestamp", "")
                if event_timestamp:
                    # Parse various timestamp formats
                    try:
                        evt_time = datetime.strptime(
                            event_timestamp, "%a %b %d %H:%M:%S %z %Y"
                        )
                    except:
                        try:
                            evt_time = datetime.fromisoformat(
                                event_timestamp.replace("Z", "+00:00")
                            )
                        except:
                            evt_time = current_time

                    # Make comparison timezone-naive
                    evt_time_naive = evt_time.replace(tzinfo=None)
                    hours_old = abs(
                        (current_time - evt_time_naive).total_seconds() / 3600
                    )
                    if hours_old > 48:  # Skip events older than 48 hours
                        continue
            except:
                pass

            # Check if event is relevant to route or Lahore area
            event_text = f"{location} {source_text} {' '.join(affected_roads)}".lower()
            is_relevant = any(kw in event_text for kw in lahore_keywords)
            is_route_specific = any(kw in event_text for kw in route_keywords)

            # Prioritize route-specific events, but include Lahore events
            if is_relevant or is_route_specific:
                events.append(
                    {
                        "type": event_type,
                        "location": location,
                        "severity": severity,
                        "is_route_specific": is_route_specific,
                        "source_preview": (
                            source_text[:80] + "..."
                            if len(source_text) > 80
                            else source_text
                        ),
                    }
                )

    # Sort: route-specific first, then by severity
    severity_order = {"high": 0, "medium": 1, "low": 2, "unknown": 3}
    events.sort(
        key=lambda e: (
            0 if e["is_route_specific"] else 1,
            severity_order.get(e["severity"], 3),
        )
    )

    # Deduplicate by location and type
    seen = set()
    unique_events = []
    for event in events:
        key = (event["type"], event["location"])
        if key not in seen:
            seen.add(key)
            unique_events.append(event)

    has_blocking = any(
        e["type"] in ["protest", "accident", "road_closure"] for e in unique_events
    )

    return {
        "events": unique_events[:5],  # Top 5
        "count": len(unique_events),
        "has_blocking": has_blocking,
        "status": (
            "BLOCKED" if has_blocking else ("ACTIVITY" if unique_events else "CLEAR")
        ),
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
    """Display reasons from each module with proper integration."""
    print("-" * 60)
    print("  MODULE-WISE ANALYSIS")
    print("-" * 60)

    # LSTM Module
    print()
    print("  [LSTM - Traffic Prediction Module]")
    if lstm.get("available"):
        cong = lstm.get("congestion", "Unknown")
        level = lstm.get("level", "")
        pred_time = lstm.get("prediction_time", "")
        pred_vehicles = lstm.get("predicted_vehicles", 0)
        status = "🔴" if cong == "HIGH" else ("🟡" if cong == "MEDIUM" else "🟢")
        print(f"    Congestion: {cong} {status}")
        print(f"    Details: {level}")
        if pred_time:
            print(
                f"    Prediction for: {pred_time} ({pred_vehicles:.1f} vehicles predicted)"
            )
    else:
        print("    Status: Data not available")
        print(f"    Note: {lstm.get('level', 'No prediction data')}")

    # Weather Module
    print()
    print("  [Weather Module]")
    condition = weather.get("condition", "Unknown")
    temp = weather.get("temperature")
    impact = weather.get("impact_score", 0)
    driving_cond = weather.get("driving_condition")
    error = weather.get("error")

    if error:
        print(f"    Status: Unable to fetch ⚠️")
        print(f"    Note: {error[:60]}...")
    else:
        status = "🔴" if impact > 0.3 else ("🟡" if impact > 0.1 else "🟢")
        print(f"    Condition: {condition} {status}")
        if temp is not None:
            print(f"    Temperature: {temp}°C")
        if driving_cond:
            print(f"    Driving: {driving_cond}")
        if impact > 0:
            print(f"    Travel Impact: +{impact:.0%} delay expected")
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
            corr = alert.get("lstm_correlation", "")
            conf = alert.get("confidence", 0)
            print(f"    - {atype} ({sev}, {conf:.0%} conf) at {loc}{corr}")
    else:
        print("    No anomalies detected on route")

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
            route_tag = " [ON ROUTE]" if event.get("is_route_specific") else ""
            print(f"    - {etype} reported near {loc}{route_tag}")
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
        current_time = datetime.now()
        print(f"  Current time: {current_time.strftime('%Y-%m-%d %H:%M')}")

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
        lstm_data = get_lstm_prediction(risk_scorer, segment_ids, current_time)

        print("  - Checking VAE anomalies...")
        anomaly_data = get_anomaly_alerts(risk_scorer, segment_ids, lstm_data)

        print("  - Checking social media...")
        social_data = get_social_events(
            risk_scorer, segment_ids, origin_name, dest_name
        )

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
