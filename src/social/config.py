"""
Configuration for Social Media Event Detection Module.

Handles API keys, model paths, and detection parameters.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class Config:
    """Configuration for the social media event detection module."""

    # API Configuration - Multiple keys for fallback (comma-separated)
    api_keys: List[str] = field(default_factory=list)
    api_base_url: str = "https://api.twitterapi.io"

    # Rate limiting
    max_qps: int = 200
    batch_size: int = 100  # Tweet IDs per request
    request_timeout: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0

    # Data paths
    project_root: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent
    )
    crisisnlp_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent
        / "archive"
        / "pk_crisis_tweet_ids"
    )
    hydrated_tweets_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent
        / "archive"
        / "hydrated_tweets"
    )
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).parent.parent.parent
        / "data"
        / "social_events"
    )
    models_dir: Path = field(default_factory=lambda: Path(__file__).parent / "models")

    # Hydration settings
    max_tweets_to_hydrate: int = 5000
    save_interval: int = 500  # Save progress every N tweets

    # Model configuration
    bert_model_name: str = "bert-base-uncased"
    max_sequence_length: int = 128
    num_labels: int = 7  # Event types + irrelevant

    # Event types
    event_types: List[str] = field(
        default_factory=lambda: [
            "accident",
            "road_closure",
            "protest",
            "weather",
            "congestion",
            "construction",
            "irrelevant",
        ]
    )

    # Detection thresholds
    confidence_threshold: float = 0.5
    location_confidence_threshold: float = 0.7

    def __post_init__(self):
        """Initialize API keys from environment variable if not provided."""
        if not self.api_keys:
            env_keys = os.environ.get("X_API_KEY", "")
            if env_keys:
                self.api_keys = [k.strip() for k in env_keys.split(",") if k.strip()]

        # Ensure directories exist
        self.hydrated_tweets_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, api_key_env: str = "X_API_KEY") -> "Config":
        """Create config from environment variables.

        Args:
            api_key_env: Environment variable name containing comma-separated API keys

        Returns:
            Config instance with API keys loaded
        """
        env_keys = os.environ.get(api_key_env, "")
        api_keys = [k.strip() for k in env_keys.split(",") if k.strip()]
        return cls(api_keys=api_keys)

    @classmethod
    def from_keys(cls, keys: str) -> "Config":
        """Create config from comma-separated key string.

        Args:
            keys: Comma-separated API keys string

        Returns:
            Config instance with API keys loaded
        """
        api_keys = [k.strip() for k in keys.split(",") if k.strip()]
        return cls(api_keys=api_keys)

    def get_hydrated_file_path(self, source_file: str) -> Path:
        """Get path for storing hydrated tweets from a source file.

        Args:
            source_file: Original CrisisNLP filename

        Returns:
            Path to the hydrated tweets file
        """
        base_name = Path(source_file).stem
        return self.hydrated_tweets_dir / f"{base_name}_hydrated.jsonl"

    def get_progress_file_path(self) -> Path:
        """Get path for hydration progress tracking file.

        Returns:
            Path to the progress file
        """
        return self.hydrated_tweets_dir / "hydration_progress.json"
