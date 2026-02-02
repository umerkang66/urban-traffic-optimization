"""
Explainer Module for Route Advisor
===================================
Generates human-readable explanations for route recommendations.
Supports multiple output formats (text, HTML, structured).
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
import json


@dataclass
class ExplanationConfig:
    """Configuration for explanation generation."""

    include_alternatives: bool = True
    include_hazards: bool = True
    include_weather: bool = True
    include_temporal: bool = True
    max_hazards: int = 5
    max_alternatives: int = 3
    language: str = "en"  # Future: support multiple languages


class RouteExplainer:
    """
    Generates human-readable explanations for route recommendations.

    Designed for:
    - User-facing explanations (why this route?)
    - Debug/audit explanations (what factors influenced decision?)
    - Report generation (academic documentation)
    """

    def __init__(self, config: Optional[ExplanationConfig] = None):
        self.config = config or ExplanationConfig()

        # Risk level descriptions
        self.risk_descriptions = {
            "LOW": "Safe route with minimal concerns",
            "MEDIUM": "Moderate risk - proceed with caution",
            "HIGH": "High risk - significant hazards present",
            "CRITICAL": "Critical risk - consider alternatives",
        }

        # Factor descriptions
        self.factor_descriptions = {
            "anomaly": {
                "accident": "Traffic accident reported",
                "breakdown": "Vehicle breakdown reported",
                "blockage": "Road blockage detected",
                "surge": "Unusual traffic surge",
            },
            "social_event": {
                "accident": "Accident reported on social media",
                "road_closure": "Road closure reported",
                "protest": "Protest or gathering reported",
                "weather": "Weather-related event",
                "congestion": "Heavy congestion reported",
                "construction": "Construction work ongoing",
            },
            "weather": {
                "rain": "Rain affecting driving conditions",
                "heavy_rain": "Heavy rain - reduced visibility",
                "snow": "Snow affecting road conditions",
                "ice": "Icy road conditions",
                "fog": "Fog reducing visibility",
                "wind": "Strong winds",
                "thunderstorm": "Thunderstorm activity",
            },
            "congestion": {
                "Low": "Light traffic expected",
                "Medium": "Moderate traffic expected",
                "High": "Heavy traffic - expect delays",
            },
        }

    def explain_recommendation(
        self,
        recommendation: Dict,
        alternatives: List[Dict],
        hazards_avoided: List[Dict],
        weather_impact: Dict,
        query: Dict,
    ) -> str:
        """
        Generate comprehensive text explanation.

        Args:
            recommendation: The recommended route data
            alternatives: List of alternative route data
            hazards_avoided: Hazards on rejected routes
            weather_impact: Current weather conditions
            query: Original query (origin, destination, time)

        Returns:
            Human-readable explanation string
        """
        lines = []

        # Header
        lines.append("=" * 60)
        lines.append("🚗 SMART ROUTE RECOMMENDATION")
        lines.append("=" * 60)

        # Journey summary
        origin_name = query.get("origin", {}).get("name", "Origin")
        dest_name = query.get("destination", {}).get("name", "Destination")
        dep_time = query.get("departure_time", "")

        lines.append(f"\n📍 From: {origin_name}")
        lines.append(f"📍 To: {dest_name}")
        if dep_time:
            try:
                dt = datetime.fromisoformat(dep_time)
                lines.append(f"🕐 Departure: {dt.strftime('%I:%M %p, %B %d')}")
            except:
                lines.append(f"🕐 Departure: {dep_time}")

        # Main recommendation
        lines.append("\n" + "-" * 40)
        lines.append("✅ RECOMMENDED ROUTE")
        lines.append("-" * 40)

        path = recommendation.get("path", [])
        if path:
            path_str = " → ".join(path[:5])
            if len(path) > 5:
                path_str += f" → ... → {path[-1]}"
            lines.append(f"📌 {path_str}")

        time_min = recommendation.get("estimated_time_min", 0)
        distance = recommendation.get("distance_km", 0)
        risk_level = recommendation.get("risk_level", "UNKNOWN")
        confidence = recommendation.get("confidence", 0)

        lines.append(f"\n⏱️  Estimated time: {time_min:.0f} minutes")
        lines.append(f"📏 Distance: {distance:.1f} km")
        lines.append(f"⚠️  Risk level: {risk_level}")
        lines.append(f"🎯 Confidence: {confidence:.0%}")

        # Risk explanation
        if risk_level in self.risk_descriptions:
            lines.append(f"\n💡 {self.risk_descriptions[risk_level]}")

        # Hazards avoided
        if self.config.include_hazards and hazards_avoided:
            lines.append("\n" + "-" * 40)
            lines.append("🚫 HAZARDS AVOIDED")
            lines.append("-" * 40)

            for hazard in hazards_avoided[: self.config.max_hazards]:
                factors = hazard.get("factors", [])
                for factor in factors[:2]:
                    factor_type = factor.get("type", "")
                    detail = factor.get("detail", "Unknown hazard")
                    conf = factor.get("confidence", 0)

                    icon = self._get_factor_icon(factor_type)
                    lines.append(f"  {icon} {detail} ({conf:.0%} confidence)")

        # Weather impact
        if self.config.include_weather and weather_impact:
            condition = weather_impact.get("condition", "")
            impact_score = weather_impact.get("impact_score", 0)

            if impact_score > 0.1:
                lines.append("\n" + "-" * 40)
                lines.append("🌤️ WEATHER CONDITIONS")
                lines.append("-" * 40)
                lines.append(f"  Condition: {condition}")
                lines.append(f"  Impact on travel: {impact_score:.0%}")

                if impact_score > 0.5:
                    lines.append("  ⚠️ Significant weather impact - drive carefully")

        # Alternatives
        if self.config.include_alternatives and alternatives:
            lines.append("\n" + "-" * 40)
            lines.append("🔄 ALTERNATIVE ROUTES")
            lines.append("-" * 40)

            for i, alt in enumerate(alternatives[: self.config.max_alternatives]):
                alt_path = alt.get("path", [])
                alt_time = alt.get("estimated_time_min", 0)
                alt_risk = alt.get("risk_level", "")

                path_short = (
                    " → ".join(alt_path[:3]) + "..."
                    if len(alt_path) > 3
                    else " → ".join(alt_path)
                )
                lines.append(f"\n  Option {i + 1}: {path_short}")
                lines.append(f"    Time: {alt_time:.0f} min | Risk: {alt_risk}")

        # Temporal context
        if self.config.include_temporal and dep_time:
            try:
                dt = datetime.fromisoformat(dep_time)
                temporal_note = self._get_temporal_note(dt)
                if temporal_note:
                    lines.append(f"\n📅 {temporal_note}")
            except:
                pass

        lines.append("\n" + "=" * 60)

        return "\n".join(lines)

    def explain_for_report(
        self,
        recommendation: Dict,
        alternatives: List[Dict],
        hazards_avoided: List[Dict],
        weather_impact: Dict,
        query: Dict,
    ) -> Dict:
        """
        Generate structured explanation for academic report.

        Returns dictionary suitable for LaTeX/JSON report generation.
        """
        origin = query.get("origin", {})
        dest = query.get("destination", {})

        report = {
            "summary": {
                "origin": origin.get("name", "Unknown"),
                "destination": dest.get("name", "Unknown"),
                "departure_time": query.get("departure_time", ""),
                "recommended_route": " → ".join(recommendation.get("path", [])),
                "estimated_time_min": recommendation.get("estimated_time_min", 0),
                "distance_km": recommendation.get("distance_km", 0),
                "risk_assessment": recommendation.get("risk_level", "UNKNOWN"),
                "confidence_score": recommendation.get("confidence", 0),
            },
            "risk_factors": {
                "total_score": recommendation.get("risk_score", 0),
                "level": recommendation.get("risk_level", "UNKNOWN"),
                "description": self.risk_descriptions.get(
                    recommendation.get("risk_level", ""), "Unknown risk level"
                ),
            },
            "hazards_avoided": [
                {
                    "segment": h.get("segment", ""),
                    "risk_level": h.get("risk_level", ""),
                    "factors": [
                        {
                            "type": f.get("type", ""),
                            "detail": f.get("detail", ""),
                            "confidence": f.get("confidence", 0),
                        }
                        for f in h.get("factors", [])
                    ],
                }
                for h in hazards_avoided[:5]
            ],
            "weather_impact": {
                "condition": weather_impact.get("condition", "Clear"),
                "impact_score": weather_impact.get("impact_score", 0),
                "affects_routing": weather_impact.get("impact_score", 0) > 0.3,
            },
            "alternatives_considered": len(alternatives),
            "decision_rationale": self._generate_rationale(
                recommendation, alternatives, hazards_avoided, weather_impact
            ),
        }

        return report

    def explain_to_html(
        self,
        recommendation: Dict,
        alternatives: List[Dict],
        hazards_avoided: List[Dict],
        weather_impact: Dict,
        query: Dict,
    ) -> str:
        """Generate HTML-formatted explanation for web display."""
        origin = query.get("origin", {})
        dest = query.get("destination", {})

        html = f"""
        <div class="route-explanation">
            <h2>🚗 Route Recommendation</h2>
            
            <div class="journey-info">
                <p><strong>From:</strong> {origin.get('name', 'Origin')}</p>
                <p><strong>To:</strong> {dest.get('name', 'Destination')}</p>
            </div>
            
            <div class="recommendation">
                <h3>✅ Recommended Route</h3>
                <p class="route-path">{' → '.join(recommendation.get('path', []))}</p>
                
                <div class="stats">
                    <span class="stat">⏱️ {recommendation.get('estimated_time_min', 0):.0f} min</span>
                    <span class="stat">📏 {recommendation.get('distance_km', 0):.1f} km</span>
                    <span class="stat risk-{recommendation.get('risk_level', 'unknown').lower()}">
                        ⚠️ {recommendation.get('risk_level', 'UNKNOWN')}
                    </span>
                </div>
                
                <div class="confidence">
                    <div class="confidence-bar" style="width: {recommendation.get('confidence', 0) * 100}%"></div>
                    <span>Confidence: {recommendation.get('confidence', 0):.0%}</span>
                </div>
            </div>
        """

        # Hazards avoided
        if hazards_avoided:
            html += """
            <div class="hazards-avoided">
                <h3>🚫 Hazards Avoided</h3>
                <ul>
            """
            for hazard in hazards_avoided[:3]:
                for factor in hazard.get("factors", [])[:1]:
                    html += f"""
                    <li>
                        <span class="hazard-type">{factor.get('type', '').title()}</span>
                        <span class="hazard-detail">{factor.get('detail', '')}</span>
                        <span class="hazard-confidence">({factor.get('confidence', 0):.0%})</span>
                    </li>
                    """
            html += "</ul></div>"

        # Weather
        if weather_impact and weather_impact.get("impact_score", 0) > 0.1:
            html += f"""
            <div class="weather-impact">
                <h3>🌤️ Weather Impact</h3>
                <p>{weather_impact.get('condition', 'Clear')} - 
                   {weather_impact.get('impact_score', 0):.0%} impact on travel</p>
            </div>
            """

        # Alternatives
        if alternatives:
            html += """
            <div class="alternatives">
                <h3>🔄 Alternatives</h3>
                <table>
                    <tr><th>Route</th><th>Time</th><th>Risk</th></tr>
            """
            for alt in alternatives[:3]:
                path_short = " → ".join(alt.get("path", [])[:3]) + "..."
                html += f"""
                    <tr>
                        <td>{path_short}</td>
                        <td>{alt.get('estimated_time_min', 0):.0f} min</td>
                        <td>{alt.get('risk_level', '')}</td>
                    </tr>
                """
            html += "</table></div>"

        html += "</div>"

        return html

    def _get_factor_icon(self, factor_type: str) -> str:
        """Get emoji icon for factor type."""
        icons = {
            "anomaly": "🚨",
            "social_event": "📢",
            "weather": "🌧️",
            "congestion": "🚗",
        }
        return icons.get(factor_type, "⚠️")

    def _get_temporal_note(self, dt: datetime) -> str:
        """Get note about temporal context."""
        hour = dt.hour
        weekday = dt.weekday()

        notes = []

        if hour in [7, 8, 9]:
            notes.append("Morning rush hour - expect higher traffic")
        elif hour in [17, 18, 19]:
            notes.append("Evening rush hour - expect higher traffic")
        elif hour in [22, 23, 0, 1, 2, 3, 4, 5]:
            notes.append("Off-peak hours - lighter traffic expected")

        if weekday >= 5:
            notes.append("Weekend - different traffic patterns")

        return " | ".join(notes) if notes else ""

    def _generate_rationale(
        self,
        recommendation: Dict,
        alternatives: List[Dict],
        hazards: List[Dict],
        weather: Dict,
    ) -> str:
        """Generate decision rationale for report."""
        points = []

        risk = recommendation.get("risk_score", 0)
        time = recommendation.get("estimated_time_min", 0)

        # Time efficiency
        if alternatives:
            times = [a.get("estimated_time_min", 0) for a in alternatives]
            if time <= min(times):
                points.append("Selected route offers optimal travel time")
            elif time <= sum(times) / len(times):
                points.append("Route provides good balance of time and safety")

        # Risk assessment
        if risk < 0.3:
            points.append("Route has low risk profile with minimal hazards")
        elif risk < 0.6:
            points.append("Moderate risk accepted for time efficiency")
        else:
            points.append("Higher risk route chosen due to no safer alternatives")

        # Hazard avoidance
        if hazards:
            num_hazards = len(hazards)
            points.append(
                f"Route avoids {num_hazards} significant hazard(s) on alternatives"
            )

        # Weather consideration
        weather_impact = weather.get("impact_score", 0)
        if weather_impact > 0.3:
            points.append("Weather conditions factored into route selection")

        return " ".join([f"({i+1}) {p}" for i, p in enumerate(points)])


# Factory function
def create_explainer(config: Optional[ExplanationConfig] = None) -> RouteExplainer:
    """Create a RouteExplainer instance."""
    return RouteExplainer(config)


if __name__ == "__main__":
    # Test the explainer
    explainer = create_explainer()

    # Mock data
    recommendation = {
        "path": ["UMT Johar Town", "Faisal Town", "Model Town", "Packages Mall Area"],
        "estimated_time_min": 28,
        "distance_km": 12.3,
        "risk_level": "LOW",
        "risk_score": 0.15,
        "confidence": 0.87,
    }

    alternatives = [
        {
            "path": ["UMT", "Liberty", "Mall Road", "Packages Mall"],
            "estimated_time_min": 35,
            "risk_level": "MEDIUM",
        },
        {
            "path": ["UMT", "Canal Road", "DHA", "Packages Mall"],
            "estimated_time_min": 40,
            "risk_level": "LOW",
        },
    ]

    hazards = [
        {
            "segment": "SEG_05",
            "risk_level": "HIGH",
            "factors": [
                {
                    "type": "anomaly",
                    "detail": "Accident detected on Main Boulevard",
                    "confidence": 0.92,
                }
            ],
        }
    ]

    weather = {"condition": "Light Rain", "impact_score": 0.25}

    query = {
        "origin": {"name": "UMT Johar Town"},
        "destination": {"name": "Packages Mall"},
        "departure_time": datetime.now().isoformat(),
    }

    # Generate explanations
    print(
        explainer.explain_recommendation(
            recommendation, alternatives, hazards, weather, query
        )
    )

    print("\n" + "=" * 60)
    print("STRUCTURED REPORT DATA:")
    print("=" * 60)
    report = explainer.explain_for_report(
        recommendation, alternatives, hazards, weather, query
    )
    print(json.dumps(report, indent=2))
