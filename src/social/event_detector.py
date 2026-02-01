"""
Main Event Detector Pipeline for Social Media Traffic Events.

Combines all components to detect, classify, and structure traffic events
from social media data for use by Modules 5 (Route Optimization) and 6 (Traffic Lights).
"""

import json
import csv
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Iterator
from dataclasses import dataclass, asdict
from tqdm import tqdm

from .config import Config
from .twitter_client import TwitterClient
from .data_hydrator import DataHydrator
from .preprocessor import TextPreprocessor
from .event_classifier import EventClassifier, ClassificationResult
from .location_extractor import LocationExtractor, LocationExtractionResult

logger = logging.getLogger(__name__)


@dataclass
class TrafficEvent:
    """Structured traffic event for downstream modules."""

    # Core fields
    event_id: str
    timestamp: str
    event_type: (
        str  # accident, road_closure, protest, weather, congestion, construction
    )

    # Location
    location: Optional[str]
    affected_roads: List[str]

    # Event details
    severity: str  # high, medium, low, unknown
    confidence: float

    # Source information
    source_type: str  # twitter, reddit, etc.
    source_id: str
    source_text: str

    # Optional fields (must come after required fields)
    coordinates: Optional[tuple] = None
    estimated_duration: Optional[int] = None  # minutes
    crowd_size: Optional[int] = None  # for protests/events
    source_url: Optional[str] = None
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_csv_row(self) -> Dict[str, Any]:
        """Convert to flat dictionary for CSV."""
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "location": self.location or "",
            "affected_roads": (
                "|".join(self.affected_roads) if self.affected_roads else ""
            ),
            "latitude": self.coordinates[0] if self.coordinates else "",
            "longitude": self.coordinates[1] if self.coordinates else "",
            "severity": self.severity,
            "confidence": self.confidence,
            "estimated_duration": self.estimated_duration or "",
            "crowd_size": self.crowd_size or "",
            "source_type": self.source_type,
            "source_id": self.source_id,
            "source_text": self.source_text,
            "source_url": self.source_url or "",
            "created_at": self.created_at,
        }


class EventDetector:
    """
    Main pipeline for detecting traffic events from social media.

    Pipeline stages:
    1. Data ingestion (hydrate tweet IDs or search real-time)
    2. Preprocessing (clean text, extract metadata)
    3. Classification (BERT event type prediction)
    4. Location extraction (NER + pattern matching)
    5. Event structuring (create TrafficEvent objects)
    6. Output generation (CSV for Modules 5 & 6)

    Example:
        detector = EventDetector.from_env()

        # Process historical data
        events = detector.process_historical(max_tweets=1000)

        # Real-time monitoring
        for event in detector.monitor_realtime("traffic accident"):
            print(event)
    """

    def __init__(
        self,
        config: Config,
        client: Optional[TwitterClient] = None,
        classifier: Optional[EventClassifier] = None,
        use_zero_shot: bool = True,
    ):
        """
        Initialize the event detector.

        Args:
            config: Configuration object
            client: Optional TwitterClient (created from config if not provided)
            classifier: Optional pre-loaded classifier
            use_zero_shot: Use zero-shot classification (no fine-tuning needed)
        """
        self.config = config

        # Initialize components
        self.client = client or TwitterClient(
            api_keys=config.api_keys,
            max_retries=config.max_retries,
            retry_delay=config.retry_delay,
            request_timeout=config.request_timeout,
            max_qps=config.max_qps,
        )

        self.hydrator = DataHydrator(config, self.client)
        self.preprocessor = TextPreprocessor()
        self.location_extractor = LocationExtractor()

        # Initialize classifier (lazy load to avoid memory if not needed)
        self._classifier = classifier
        self._use_zero_shot = use_zero_shot

        # Event counter for IDs
        self._event_counter = 0

        logger.info("EventDetector initialized")

    @classmethod
    def from_env(cls, api_key_env: str = "X_API_KEY", **kwargs) -> "EventDetector":
        """
        Create detector from environment variables.

        Args:
            api_key_env: Environment variable name for API keys
            **kwargs: Additional arguments for EventDetector

        Returns:
            EventDetector instance
        """
        config = Config.from_env(api_key_env)
        return cls(config, **kwargs)

    @classmethod
    def from_keys(cls, keys: str, **kwargs) -> "EventDetector":
        """
        Create detector from comma-separated API keys.

        Args:
            keys: Comma-separated API keys
            **kwargs: Additional arguments for EventDetector

        Returns:
            EventDetector instance
        """
        config = Config.from_keys(keys)
        return cls(config, **kwargs)

    @property
    def classifier(self) -> EventClassifier:
        """Lazy-load classifier."""
        if self._classifier is None:
            logger.info("Loading event classifier...")
            self._classifier = EventClassifier(
                model_name=self.config.bert_model_name,
                max_length=self.config.max_sequence_length,
                use_zero_shot=self._use_zero_shot,
            )
        return self._classifier

    def _generate_event_id(self) -> str:
        """Generate unique event ID."""
        self._event_counter += 1
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"EVT-{timestamp}-{self._event_counter:06d}"

    def _estimate_duration(self, event_type: str, severity: str) -> Optional[int]:
        """Estimate event duration in minutes based on type and severity."""
        base_durations = {
            "accident": {"high": 120, "medium": 60, "low": 30, "unknown": 45},
            "road_closure": {"high": 480, "medium": 240, "low": 60, "unknown": 120},
            "protest": {"high": 360, "medium": 180, "low": 60, "unknown": 120},
            "weather": {"high": 240, "medium": 120, "low": 60, "unknown": 90},
            "congestion": {"high": 90, "medium": 45, "low": 20, "unknown": 30},
            "construction": {"high": 1440, "medium": 480, "low": 120, "unknown": 240},
        }

        return base_durations.get(event_type, {}).get(severity)

    def _process_tweet(self, tweet: Dict[str, Any]) -> Optional[TrafficEvent]:
        """
        Process a single tweet into a TrafficEvent.

        Args:
            tweet: Tweet dictionary from API

        Returns:
            TrafficEvent if relevant, None otherwise
        """
        text = tweet.get("text", "")

        if not text:
            return None

        # Quick relevance filter
        if not self.preprocessor.is_traffic_relevant(text):
            return None

        # Preprocess text
        processed = self.preprocessor.process(text)

        # Classify event type
        classification = self.classifier.predict(processed.cleaned)[0]

        # Skip if irrelevant or low confidence
        if classification.predicted_label == "irrelevant":
            return None
        if classification.confidence < self.config.confidence_threshold:
            return None

        # Extract location
        location_result = self.location_extractor.extract_from_tweet(tweet)

        # Extract severity
        severity_info = self.preprocessor.extract_severity_indicators(text)

        # Get timestamp
        tweet_time = tweet.get("createdAt", datetime.now().isoformat())

        # Build affected roads list
        affected_roads = []
        for loc in tweet.get("extracted_locations", []):
            if loc.get("type") == "road":
                affected_roads.append(loc.get("normalized") or loc.get("text"))

        # Create event
        event = TrafficEvent(
            event_id=self._generate_event_id(),
            timestamp=tweet_time,
            event_type=classification.predicted_label,
            location=tweet.get("primary_location"),
            affected_roads=affected_roads,
            coordinates=None,  # Would need geocoding
            severity=severity_info["severity"],
            confidence=classification.confidence,
            estimated_duration=self._estimate_duration(
                classification.predicted_label, severity_info["severity"]
            ),
            crowd_size=None,  # Could extract from text for protests
            source_type="twitter",
            source_id=str(tweet.get("id", "")),
            source_text=text,
            source_url=tweet.get("url"),
        )

        return event

    def process_historical(
        self, max_tweets: Optional[int] = None, output_csv: bool = True
    ) -> List[TrafficEvent]:
        """
        Process historical CrisisNLP data.

        Args:
            max_tweets: Maximum tweets to process (default from config)
            output_csv: Whether to save results to CSV

        Returns:
            List of detected TrafficEvent objects
        """
        max_tweets = max_tweets or self.config.max_tweets_to_hydrate

        logger.info(f"Processing historical data (max {max_tweets} tweets)")

        # Hydrate tweets if needed
        existing_tweets = self.hydrator.load_hydrated_tweets()

        if len(existing_tweets) < max_tweets:
            logger.info("Hydrating additional tweets...")
            needed = max_tweets - len(existing_tweets)
            self.hydrator.hydrate(max_tweets=needed)
            existing_tweets = self.hydrator.load_hydrated_tweets()

        # Process tweets
        events = []

        logger.info(f"Processing {len(existing_tweets)} hydrated tweets...")

        for tweet in tqdm(existing_tweets[:max_tweets], desc="Detecting events"):
            try:
                event = self._process_tweet(tweet)
                if event:
                    events.append(event)
            except Exception as e:
                logger.warning(f"Error processing tweet: {e}")
                continue

        logger.info(
            f"Detected {len(events)} traffic events from {len(existing_tweets)} tweets"
        )

        # Save to CSV
        if output_csv and events:
            self.save_events_csv(events)

        return events

    def monitor_realtime(
        self,
        query: str = "traffic accident OR road closure OR protest blocking",
        max_results: int = 100,
    ) -> Iterator[TrafficEvent]:
        """
        Monitor real-time tweets for traffic events.

        Args:
            query: Twitter search query
            max_results: Maximum tweets to fetch

        Yields:
            TrafficEvent objects as they are detected
        """
        logger.info(f"Starting real-time monitoring with query: {query}")

        for tweet in self.client.search_tweets_iter(
            query=query, query_type="Latest", max_results=max_results
        ):
            try:
                event = self._process_tweet(tweet)
                if event:
                    yield event
            except Exception as e:
                logger.warning(f"Error processing real-time tweet: {e}")
                continue

    def process_tweets(self, tweets: List[Dict[str, Any]]) -> List[TrafficEvent]:
        """
        Process a list of tweet dictionaries.

        Args:
            tweets: List of tweet dictionaries

        Returns:
            List of TrafficEvent objects
        """
        events = []

        for tweet in tweets:
            event = self._process_tweet(tweet)
            if event:
                events.append(event)

        return events

    def save_events_csv(
        self, events: List[TrafficEvent], filename: str = "social_events.csv"
    ) -> Path:
        """
        Save events to CSV file.

        Args:
            events: List of TrafficEvent objects
            filename: Output filename

        Returns:
            Path to saved file
        """
        output_path = self.config.output_dir / filename

        if not events:
            logger.warning("No events to save")
            return output_path

        # CSV fields
        fieldnames = [
            "event_id",
            "timestamp",
            "event_type",
            "location",
            "affected_roads",
            "latitude",
            "longitude",
            "severity",
            "confidence",
            "estimated_duration",
            "crowd_size",
            "source_type",
            "source_id",
            "source_text",
            "source_url",
            "created_at",
        ]

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for event in events:
                writer.writerow(event.to_csv_row())

        logger.info(f"Saved {len(events)} events to {output_path}")
        return output_path

    def save_events_json(
        self, events: List[TrafficEvent], filename: str = "social_events.json"
    ) -> Path:
        """
        Save events to JSON file.

        Args:
            events: List of TrafficEvent objects
            filename: Output filename

        Returns:
            Path to saved file
        """
        output_path = self.config.output_dir / filename

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                [event.to_dict() for event in events], f, indent=2, ensure_ascii=False
            )

        logger.info(f"Saved {len(events)} events to {output_path}")
        return output_path

    def get_events_summary(self, events: List[TrafficEvent]) -> Dict[str, Any]:
        """
        Generate summary statistics for detected events.

        Args:
            events: List of TrafficEvent objects

        Returns:
            Dictionary with summary statistics
        """
        if not events:
            return {"total": 0}

        # Count by type
        type_counts = {}
        severity_counts = {}

        for event in events:
            type_counts[event.event_type] = type_counts.get(event.event_type, 0) + 1
            severity_counts[event.severity] = severity_counts.get(event.severity, 0) + 1

        # Confidence stats
        confidences = [e.confidence for e in events]

        return {
            "total": len(events),
            "by_type": type_counts,
            "by_severity": severity_counts,
            "confidence": {
                "mean": sum(confidences) / len(confidences),
                "min": min(confidences),
                "max": max(confidences),
            },
            "with_location": sum(1 for e in events if e.location),
            "with_affected_roads": sum(1 for e in events if e.affected_roads),
        }

    def get_api_stats(self) -> Dict[str, Any]:
        """Get API usage statistics."""
        return {
            "key_stats": self.client.get_key_stats(),
            "hydration_stats": self.hydrator.get_hydration_stats(),
        }
