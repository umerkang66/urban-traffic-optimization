"""
Road Network Graph for Smart Route Advisor
==========================================
Graph-based representation of road network using NetworkX.
Supports shortest path computation and dynamic edge weight updates.
"""

import networkx as nx
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import json
import os


@dataclass
class RoadSegment:
    """Represents a road segment between two intersections."""

    segment_id: str
    start_node: str
    end_node: str
    distance_km: float
    base_travel_time_min: float
    speed_limit_kmh: float
    road_type: str  # 'highway', 'arterial', 'local'
    lanes: int = 2

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "start_node": self.start_node,
            "end_node": self.end_node,
            "distance_km": self.distance_km,
            "base_travel_time_min": self.base_travel_time_min,
            "speed_limit_kmh": self.speed_limit_kmh,
            "road_type": self.road_type,
            "lanes": self.lanes,
        }


@dataclass
class Intersection:
    """Represents an intersection (node) in the road network."""

    node_id: str
    name: str
    latitude: float
    longitude: float
    has_traffic_light: bool = True

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "has_traffic_light": self.has_traffic_light,
        }


class RoadNetwork:
    """
    Graph-based road network for route optimization.
    Uses NetworkX for efficient pathfinding algorithms.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.intersections: Dict[str, Intersection] = {}
        self.segments: Dict[str, RoadSegment] = {}
        self._build_lahore_network()

    def _build_lahore_network(self):
        """Build a representative road network for Lahore city."""
        # Key intersections in Lahore (approximate coordinates)
        intersections_data = [
            ("INT_01", "UMT Johar Town", 31.5204, 74.3587),
            ("INT_02", "Faisal Town", 31.5080, 74.3420),
            ("INT_03", "Model Town", 31.4830, 74.3240),
            ("INT_04", "Liberty Market", 31.5120, 74.3410),
            ("INT_05", "Mall Road Junction", 31.5540, 74.3310),
            ("INT_06", "Data Darbar", 31.5780, 74.3090),
            ("INT_07", "Railway Station", 31.5620, 74.3150),
            ("INT_08", "Anarkali", 31.5680, 74.3180),
            ("INT_09", "Canal Road Start", 31.4700, 74.3800),
            ("INT_10", "DHA Phase 5", 31.4680, 74.4100),
            ("INT_11", "Gulberg III", 31.5150, 74.3550),
            ("INT_12", "Jail Road Junction", 31.5250, 74.3350),
            ("INT_13", "Garden Town", 31.5050, 74.3480),
            ("INT_14", "Cavalry Ground", 31.5100, 74.3700),
            ("INT_15", "Packages Mall Area", 31.4697, 74.2728),
            ("INT_16", "Thokar Niaz Baig", 31.4650, 74.3950),
            ("INT_17", "Walton Road", 31.4900, 74.3600),
            ("INT_18", "Shahdara", 31.6100, 74.2900),
            ("INT_19", "GT Road Junction", 31.5900, 74.3050),
            ("INT_20", "Ring Road Interchange", 31.4500, 74.3200),
        ]

        for node_id, name, lat, lon in intersections_data:
            self.add_intersection(Intersection(node_id, name, lat, lon))

        # Road segments connecting intersections (bidirectional for most)
        segments_data = [
            # segment_id, start, end, distance_km, base_time_min, speed_limit, road_type, lanes
            ("SEG_01", "INT_01", "INT_02", 2.5, 6, 50, "arterial", 4),
            ("SEG_02", "INT_02", "INT_03", 3.0, 7, 50, "arterial", 4),
            ("SEG_03", "INT_03", "INT_15", 4.5, 10, 60, "highway", 6),
            ("SEG_04", "INT_01", "INT_14", 1.8, 4, 40, "local", 2),
            ("SEG_05", "INT_14", "INT_11", 2.0, 5, 40, "arterial", 4),
            ("SEG_06", "INT_11", "INT_04", 1.5, 4, 40, "arterial", 4),
            ("SEG_07", "INT_04", "INT_12", 1.2, 3, 40, "arterial", 4),
            ("SEG_08", "INT_12", "INT_05", 3.5, 8, 50, "arterial", 4),
            ("SEG_09", "INT_05", "INT_07", 1.8, 5, 40, "arterial", 4),
            ("SEG_10", "INT_07", "INT_06", 2.0, 6, 40, "local", 2),
            ("SEG_11", "INT_07", "INT_08", 0.8, 3, 30, "local", 2),
            ("SEG_12", "INT_08", "INT_06", 1.5, 5, 30, "local", 2),
            ("SEG_13", "INT_01", "INT_09", 3.2, 7, 50, "arterial", 4),
            ("SEG_14", "INT_09", "INT_16", 2.5, 5, 60, "highway", 6),
            ("SEG_15", "INT_16", "INT_10", 3.0, 6, 60, "highway", 6),
            ("SEG_16", "INT_02", "INT_13", 1.5, 4, 40, "local", 2),
            ("SEG_17", "INT_13", "INT_17", 2.0, 5, 40, "local", 2),
            ("SEG_18", "INT_17", "INT_09", 2.2, 5, 50, "arterial", 4),
            ("SEG_19", "INT_03", "INT_20", 3.5, 7, 60, "highway", 6),
            ("SEG_20", "INT_20", "INT_15", 2.0, 4, 60, "highway", 6),
            ("SEG_21", "INT_05", "INT_19", 4.0, 8, 50, "arterial", 4),
            ("SEG_22", "INT_19", "INT_18", 2.5, 6, 50, "arterial", 4),
            ("SEG_23", "INT_06", "INT_19", 1.5, 4, 40, "local", 2),
            ("SEG_24", "INT_11", "INT_12", 2.0, 5, 40, "arterial", 4),
            ("SEG_25", "INT_13", "INT_11", 1.8, 4, 40, "local", 2),
            ("SEG_26", "INT_14", "INT_17", 2.5, 6, 40, "local", 2),
            ("SEG_27", "INT_10", "INT_01", 4.0, 8, 50, "arterial", 4),
            ("SEG_28", "INT_04", "INT_05", 4.5, 10, 50, "arterial", 4),
            ("SEG_29", "INT_12", "INT_03", 2.8, 6, 50, "arterial", 4),
            ("SEG_30", "INT_18", "INT_06", 4.0, 10, 40, "arterial", 4),
        ]

        for seg_data in segments_data:
            seg_id, start, end, dist, time, speed, road_type, lanes = seg_data
            segment = RoadSegment(
                seg_id, start, end, dist, time, speed, road_type, lanes
            )
            self.add_segment(segment)
            # Add reverse direction
            reverse_seg = RoadSegment(
                f"{seg_id}_R", end, start, dist, time, speed, road_type, lanes
            )
            self.add_segment(reverse_seg)

    def add_intersection(self, intersection: Intersection):
        """Add an intersection (node) to the network."""
        self.intersections[intersection.node_id] = intersection
        self.graph.add_node(
            intersection.node_id,
            name=intersection.name,
            lat=intersection.latitude,
            lon=intersection.longitude,
            has_traffic_light=intersection.has_traffic_light,
        )

    def add_segment(self, segment: RoadSegment):
        """Add a road segment (edge) to the network."""
        self.segments[segment.segment_id] = segment
        self.graph.add_edge(
            segment.start_node,
            segment.end_node,
            segment_id=segment.segment_id,
            distance=segment.distance_km,
            base_time=segment.base_travel_time_min,
            speed_limit=segment.speed_limit_kmh,
            road_type=segment.road_type,
            lanes=segment.lanes,
            # Dynamic weights (updated by risk scorer)
            current_risk=0.0,
            current_time=segment.base_travel_time_min,
        )

    def update_edge_risk(
        self, segment_id: str, risk_score: float, time_multiplier: float = 1.0
    ):
        """Update risk score and travel time for a road segment."""
        if segment_id not in self.segments:
            return

        segment = self.segments[segment_id]
        if self.graph.has_edge(segment.start_node, segment.end_node):
            self.graph[segment.start_node][segment.end_node][
                "current_risk"
            ] = risk_score
            self.graph[segment.start_node][segment.end_node]["current_time"] = (
                segment.base_travel_time_min * time_multiplier
            )

    def find_nearest_node(self, lat: float, lon: float) -> str:
        """Find the nearest intersection to given GPS coordinates."""
        min_dist = float("inf")
        nearest_node = None

        for node_id, intersection in self.intersections.items():
            dist = self._haversine_distance(
                lat, lon, intersection.latitude, intersection.longitude
            )
            if dist < min_dist:
                min_dist = dist
                nearest_node = node_id

        return nearest_node

    def _haversine_distance(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> float:
        """Calculate distance between two GPS coordinates in km."""
        R = 6371  # Earth's radius in km

        lat1_rad = np.radians(lat1)
        lat2_rad = np.radians(lat2)
        delta_lat = np.radians(lat2 - lat1)
        delta_lon = np.radians(lon2 - lon1)

        a = (
            np.sin(delta_lat / 2) ** 2
            + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2
        )
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        return R * c

    def get_k_shortest_paths(
        self, origin: str, destination: str, k: int = 5, weight: str = "current_time"
    ) -> List[Tuple[List[str], float]]:
        """
        Find k shortest paths between origin and destination.
        Returns list of (path, total_weight) tuples.
        """
        try:
            paths = list(
                nx.shortest_simple_paths(self.graph, origin, destination, weight=weight)
            )

            result = []
            for path in paths[:k]:
                total_weight = sum(
                    self.graph[path[i]][path[i + 1]][weight]
                    for i in range(len(path) - 1)
                )
                result.append((path, total_weight))

            return result
        except nx.NetworkXNoPath:
            return []

    def get_path_details(self, path: List[str]) -> Dict:
        """Get detailed information about a path."""
        if len(path) < 2:
            return {}

        segments = []
        total_distance = 0
        total_time = 0
        total_risk = 0

        for i in range(len(path) - 1):
            start, end = path[i], path[i + 1]
            edge_data = self.graph[start][end]

            segments.append(
                {
                    "segment_id": edge_data["segment_id"],
                    "from": self.intersections[start].name,
                    "to": self.intersections[end].name,
                    "distance_km": edge_data["distance"],
                    "time_min": edge_data["current_time"],
                    "risk": edge_data["current_risk"],
                    "road_type": edge_data["road_type"],
                }
            )

            total_distance += edge_data["distance"]
            total_time += edge_data["current_time"]
            total_risk += edge_data["current_risk"]

        return {
            "path_nodes": path,
            "segments": segments,
            "total_distance_km": round(total_distance, 2),
            "total_time_min": round(total_time, 1),
            "average_risk": round(total_risk / len(segments), 3) if segments else 0,
            "num_intersections": len(path),
        }

    def get_path_coordinates(self, path: List[str]) -> List[Tuple[float, float]]:
        """Get GPS coordinates for each node in the path."""
        coords = []
        for node_id in path:
            if node_id in self.intersections:
                intersection = self.intersections[node_id]
                coords.append((intersection.latitude, intersection.longitude))
        return coords

    def get_all_segments_for_node(self, node_id: str) -> List[str]:
        """Get all road segments connected to a node."""
        segments = []
        for _, neighbor, data in self.graph.edges(node_id, data=True):
            segments.append(data["segment_id"])
        for predecessor, _, data in self.graph.in_edges(node_id, data=True):
            segments.append(data["segment_id"])
        return list(set(segments))

    def export_to_json(self, filepath: str):
        """Export network to JSON file."""
        data = {
            "intersections": [i.to_dict() for i in self.intersections.values()],
            "segments": [s.to_dict() for s in self.segments.values()],
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def get_network_stats(self) -> Dict:
        """Get network statistics."""
        return {
            "num_intersections": len(self.intersections),
            "num_segments": len(self.segments),
            "total_road_km": sum(s.distance_km for s in self.segments.values()),
            "avg_segment_length_km": np.mean(
                [s.distance_km for s in self.segments.values()]
            ),
            "road_types": list(set(s.road_type for s in self.segments.values())),
        }


# Convenience function for quick access
def create_lahore_network() -> RoadNetwork:
    """Create and return the Lahore road network."""
    return RoadNetwork()


if __name__ == "__main__":
    # Test the road network
    network = create_lahore_network()
    print("Network Stats:", network.get_network_stats())

    # Find nearest node to UMT
    nearest = network.find_nearest_node(31.5204, 74.3587)
    print(f"Nearest node to UMT: {nearest} - {network.intersections[nearest].name}")

    # Find paths from UMT to Packages Mall
    origin = network.find_nearest_node(31.5204, 74.3587)
    dest = network.find_nearest_node(31.4697, 74.2728)

    paths = network.get_k_shortest_paths(origin, dest, k=3)
    print(
        f"\nTop 3 paths from {network.intersections[origin].name} to {network.intersections[dest].name}:"
    )
    for i, (path, time) in enumerate(paths):
        details = network.get_path_details(path)
        print(
            f"  Route {i+1}: {details['total_time_min']} min, {details['total_distance_km']} km"
        )
