"""
Utility functions for Social Media Event Detection Module.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def load_jsonl(filepath: Path) -> List[Dict[str, Any]]:
    """
    Load data from a JSONL file.

    Args:
        filepath: Path to JSONL file

    Returns:
        List of dictionaries
    """
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line: {e}")
    return data


def save_jsonl(data: List[Dict[str, Any]], filepath: Path):
    """
    Save data to a JSONL file.

    Args:
        data: List of dictionaries
        filepath: Path to output file
    """
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_twitter_date(date_str: str) -> Optional[datetime]:
    """
    Parse Twitter API date string.

    Args:
        date_str: Date string from Twitter API

    Returns:
        datetime object or None
    """
    formats = [
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%a %b %d %H:%M:%S %z %Y",  # Old Twitter format
    ]

    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue

    logger.warning(f"Could not parse date: {date_str}")
    return None


def filter_by_timerange(
    tweets: List[Dict[str, Any]],
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    date_field: str = "createdAt",
) -> List[Dict[str, Any]]:
    """
    Filter tweets by time range.

    Args:
        tweets: List of tweet dictionaries
        start: Start datetime (inclusive)
        end: End datetime (inclusive)
        date_field: Field containing the date

    Returns:
        Filtered list of tweets
    """
    filtered = []

    for tweet in tweets:
        date_str = tweet.get(date_field)
        if not date_str:
            continue

        tweet_date = parse_twitter_date(date_str)
        if not tweet_date:
            continue

        if start and tweet_date < start:
            continue
        if end and tweet_date > end:
            continue

        filtered.append(tweet)

    return filtered


def filter_by_language(
    tweets: List[Dict[str, Any]],
    languages: List[str] = ["en"],
    lang_field: str = "lang",
) -> List[Dict[str, Any]]:
    """
    Filter tweets by language.

    Args:
        tweets: List of tweet dictionaries
        languages: Allowed language codes
        lang_field: Field containing the language

    Returns:
        Filtered list of tweets
    """
    return [t for t in tweets if t.get(lang_field) in languages]


def deduplicate_tweets(
    tweets: List[Dict[str, Any]], id_field: str = "id"
) -> List[Dict[str, Any]]:
    """
    Remove duplicate tweets by ID.

    Args:
        tweets: List of tweet dictionaries
        id_field: Field containing the unique ID

    Returns:
        Deduplicated list
    """
    seen = set()
    unique = []

    for tweet in tweets:
        tweet_id = tweet.get(id_field)
        if tweet_id and tweet_id not in seen:
            seen.add(tweet_id)
            unique.append(tweet)

    return unique


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """
    Split a list into chunks.

    Args:
        lst: Input list
        chunk_size: Size of each chunk

    Returns:
        List of chunks
    """
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def format_duration(minutes: int) -> str:
    """
    Format duration in minutes to human-readable string.

    Args:
        minutes: Duration in minutes

    Returns:
        Formatted string (e.g., "2h 30m")
    """
    if minutes < 60:
        return f"{minutes}m"

    hours = minutes // 60
    mins = minutes % 60

    if hours < 24:
        return f"{hours}h {mins}m" if mins else f"{hours}h"

    days = hours // 24
    hours = hours % 24

    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if mins:
        parts.append(f"{mins}m")

    return " ".join(parts)


def calculate_event_metrics(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calculate metrics for traffic events.

    Args:
        events: List of event dictionaries

    Returns:
        Dictionary with metrics
    """
    if not events:
        return {"total": 0}

    # Count by type
    type_counts = {}
    severity_counts = {}
    location_counts = {}

    total_confidence = 0
    with_duration = 0
    total_duration = 0

    for event in events:
        # Type
        event_type = event.get("event_type", "unknown")
        type_counts[event_type] = type_counts.get(event_type, 0) + 1

        # Severity
        severity = event.get("severity", "unknown")
        severity_counts[severity] = severity_counts.get(severity, 0) + 1

        # Location
        location = event.get("location")
        if location:
            location_counts[location] = location_counts.get(location, 0) + 1

        # Confidence
        total_confidence += event.get("confidence", 0)

        # Duration
        duration = event.get("estimated_duration")
        if duration:
            with_duration += 1
            total_duration += duration

    return {
        "total": len(events),
        "by_type": type_counts,
        "by_severity": severity_counts,
        "top_locations": sorted(
            location_counts.items(), key=lambda x: x[1], reverse=True
        )[:10],
        "avg_confidence": total_confidence / len(events),
        "avg_duration_minutes": total_duration / with_duration if with_duration else 0,
        "with_location": sum(1 for e in events if e.get("location")),
        "with_affected_roads": sum(1 for e in events if e.get("affected_roads")),
    }


def merge_events(
    events: List[Dict[str, Any]],
    time_window_minutes: int = 30,
    distance_threshold_km: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Merge potentially duplicate events based on time and location proximity.

    Args:
        events: List of event dictionaries
        time_window_minutes: Time window for considering events as duplicates
        distance_threshold_km: Distance threshold for spatial proximity

    Returns:
        Merged list of events
    """
    if not events:
        return []

    # Sort by timestamp
    sorted_events = sorted(events, key=lambda x: x.get("timestamp", ""))

    merged = []
    current_group = [sorted_events[0]]

    for event in sorted_events[1:]:
        # Check if should merge with current group
        should_merge = False

        for group_event in current_group:
            # Check time proximity
            if event.get("timestamp") and group_event.get("timestamp"):
                try:
                    t1 = parse_twitter_date(event["timestamp"])
                    t2 = parse_twitter_date(group_event["timestamp"])
                    if t1 and t2:
                        time_diff = abs((t1 - t2).total_seconds() / 60)
                        if time_diff <= time_window_minutes:
                            # Check location match
                            if event.get("location") == group_event.get(
                                "location"
                            ) and event.get("event_type") == group_event.get(
                                "event_type"
                            ):
                                should_merge = True
                                break
                except Exception:
                    pass

        if should_merge:
            current_group.append(event)
        else:
            # Finalize current group
            if current_group:
                merged.append(_merge_event_group(current_group))
            current_group = [event]

    # Don't forget last group
    if current_group:
        merged.append(_merge_event_group(current_group))

    return merged


def _merge_event_group(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge a group of similar events into one."""
    if len(events) == 1:
        return events[0]

    # Use highest confidence event as base
    base = max(events, key=lambda x: x.get("confidence", 0))

    # Aggregate information
    all_roads = set()
    all_sources = []

    for event in events:
        roads = event.get("affected_roads", [])
        if isinstance(roads, str):
            roads = roads.split("|")
        all_roads.update(roads)
        all_sources.append(event.get("source_id"))

    merged = base.copy()
    merged["affected_roads"] = list(all_roads)
    merged["merged_from"] = all_sources
    merged["merge_count"] = len(events)

    return merged
