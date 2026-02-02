"""
Command-line interface for Social Media Event Detection Module.

Usage:
    # Hydrate CrisisNLP tweets
    python -m src.social.cli hydrate --max-tweets 5000

    # Detect events from hydrated data
    python -m src.social.cli detect --max-tweets 5000

    # Real-time monitoring
    python -m src.social.cli monitor --query "traffic accident lahore"

    # Full pipeline
    python -m src.social.cli pipeline --max-tweets 5000
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path

# Load .env file from project root
try:
    from dotenv import load_dotenv

    project_root = Path(__file__).parent.parent.parent
    env_path = project_root / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass  # dotenv not installed, rely on system env vars

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.social.config import Config
from src.social.twitter_client import TwitterClient
from src.social.data_hydrator import DataHydrator
from src.social.event_detector import EventDetector

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def setup_config(args) -> Config:
    """Setup configuration from arguments."""
    # Get API keys (strip quotes if present)
    api_keys_str = args.api_keys or os.environ.get("X_API_KEY", "")
    api_keys_str = api_keys_str.strip("'\"")

    if not api_keys_str:
        logger.error(
            "No API keys provided. Set X_API_KEY environment variable or use --api-keys"
        )
        sys.exit(1)

    config = Config.from_keys(api_keys_str)

    # Override max tweets if specified
    if hasattr(args, "max_tweets") and args.max_tweets:
        config.max_tweets_to_hydrate = args.max_tweets

    return config


def cmd_hydrate(args):
    """Hydrate CrisisNLP tweet IDs."""
    logger.info("Starting tweet hydration...")

    config = setup_config(args)
    hydrator = DataHydrator(config)

    successful, failed = hydrator.hydrate(
        max_tweets=args.max_tweets, skip_cached=not args.force
    )

    print(f"\n{'='*50}")
    print(f"Hydration Complete")
    print(f"{'='*50}")
    print(f"Successful: {successful}")
    print(f"Failed/Deleted: {failed}")
    print(f"Output: {config.hydrated_tweets_dir}")

    # Show stats
    stats = hydrator.get_hydration_stats()
    print(f"\nTotal hydrated tweets: {stats['total_hydrated']}")
    print(f"API Key Stats: {json.dumps(stats['api_key_stats'], indent=2)}")


def cmd_detect(args):
    """Detect events from hydrated tweets."""
    logger.info("Starting event detection...")

    config = setup_config(args)
    detector = EventDetector(config, use_zero_shot=args.zero_shot)

    events = detector.process_historical(max_tweets=args.max_tweets, output_csv=True)

    # Get summary
    summary = detector.get_events_summary(events)

    print(f"\n{'='*50}")
    print(f"Event Detection Complete")
    print(f"{'='*50}")
    print(f"Total events detected: {summary['total']}")
    print(f"\nBy type:")
    for event_type, count in summary.get("by_type", {}).items():
        print(f"  {event_type}: {count}")
    print(f"\nBy severity:")
    for severity, count in summary.get("by_severity", {}).items():
        print(f"  {severity}: {count}")
    print(f"\nWith location: {summary.get('with_location', 0)}")
    print(f"With affected roads: {summary.get('with_affected_roads', 0)}")
    print(f"\nOutput: {config.output_dir / 'social_events.csv'}")


def cmd_monitor(args):
    """Monitor real-time tweets."""
    logger.info(f"Starting real-time monitoring with query: {args.query}")

    config = setup_config(args)
    detector = EventDetector(config, use_zero_shot=args.zero_shot)

    events_detected = 0

    # Load existing events from output file if it exists
    existing_events = []
    if args.output and os.path.exists(args.output):
        try:
            with open(args.output, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    existing_events = json.loads(content)
                    if not isinstance(existing_events, list):
                        existing_events = [existing_events]
            logger.info(
                f"Loaded {len(existing_events)} existing events from {args.output}"
            )
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Could not load existing events: {e}. Starting fresh.")
            existing_events = []

    try:
        for event in detector.monitor_realtime(
            query=args.query, max_results=args.max_tweets
        ):
            events_detected += 1
            print(f"\n[{events_detected}] Event Detected!")
            print(f"  Type: {event.event_type}")
            print(f"  Location: {event.location}")
            print(f"  Severity: {event.severity}")
            print(f"  Confidence: {event.confidence:.2f}")
            print(f"  Text: {event.source_text[:100]}...")

            if args.output:
                # Append to events list and write proper JSON array
                existing_events.append(event.to_dict())
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(existing_events, f, indent=2, ensure_ascii=False)

    except KeyboardInterrupt:
        print(f"\n\nMonitoring stopped. Detected {events_detected} events.")
        if args.output:
            print(f"Events saved to: {args.output}")


def cmd_pipeline(args):
    """Run full pipeline: hydrate -> detect -> save."""
    logger.info("Running full pipeline...")

    # Step 1: Hydrate
    print("\n[1/3] Hydrating tweets...")
    cmd_hydrate(args)

    # Step 2: Detect
    print("\n[2/3] Detecting events...")
    cmd_detect(args)

    # Step 3: Summary
    print("\n[3/3] Pipeline complete!")

    config = setup_config(args)
    print(f"\nOutputs:")
    print(f"  Hydrated tweets: {config.hydrated_tweets_dir}")
    print(f"  Detected events: {config.output_dir / 'social_events.csv'}")


def cmd_stats(args):
    """Show statistics about hydrated data and API usage."""
    config = setup_config(args)

    # Load hydrator for stats
    hydrator = DataHydrator(config)
    stats = hydrator.get_hydration_stats()

    print(f"\n{'='*50}")
    print(f"Hydration Statistics")
    print(f"{'='*50}")
    print(f"Total available IDs: {stats['total_available_ids']}")
    print(f"Total hydrated: {stats['total_hydrated']}")
    print(f"Hydration %: {stats['hydration_percentage']:.1f}%")

    print(f"\nAPI Key Stats:")
    for key_stat in stats["api_key_stats"]:
        status = "✓" if key_stat["is_active"] else "✗"
        print(
            f"  [{status}] {key_stat['key_suffix']}: {key_stat['total_requests']} requests"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Social Media Event Detection for Traffic Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Global arguments
    parser.add_argument(
        "--api-keys",
        type=str,
        help="Comma-separated API keys (or set X_API_KEY env var)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Hydrate command
    hydrate_parser = subparsers.add_parser(
        "hydrate", help="Hydrate CrisisNLP tweet IDs"
    )
    hydrate_parser.add_argument(
        "--max-tweets", type=int, default=5000, help="Maximum tweets to hydrate"
    )
    hydrate_parser.add_argument(
        "--force", action="store_true", help="Re-hydrate even if cached"
    )

    # Detect command
    detect_parser = subparsers.add_parser(
        "detect", help="Detect events from hydrated tweets"
    )
    detect_parser.add_argument(
        "--max-tweets", type=int, default=5000, help="Maximum tweets to process"
    )
    detect_parser.add_argument(
        "--zero-shot",
        action="store_true",
        default=True,
        help="Use zero-shot classification",
    )
    detect_parser.add_argument(
        "--no-zero-shot",
        dest="zero_shot",
        action="store_false",
        help="Use fine-tuned model",
    )

    # Monitor command
    monitor_parser = subparsers.add_parser("monitor", help="Monitor real-time tweets")
    monitor_parser.add_argument(
        "--query",
        type=str,
        default="traffic accident OR road blocked",
        help="Search query",
    )
    monitor_parser.add_argument(
        "--max-tweets", type=int, default=100, help="Maximum tweets to fetch"
    )
    monitor_parser.add_argument(
        "--output", type=str, help="Output file for events (JSONL)"
    )
    monitor_parser.add_argument(
        "--zero-shot",
        action="store_true",
        default=True,
        help="Use zero-shot classification",
    )

    # Pipeline command
    pipeline_parser = subparsers.add_parser("pipeline", help="Run full pipeline")
    pipeline_parser.add_argument(
        "--max-tweets", type=int, default=5000, help="Maximum tweets"
    )
    pipeline_parser.add_argument(
        "--zero-shot",
        action="store_true",
        default=True,
        help="Use zero-shot classification",
    )
    pipeline_parser.add_argument(
        "--force", action="store_true", help="Re-hydrate even if cached"
    )

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show statistics")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Dispatch command
    commands = {
        "hydrate": cmd_hydrate,
        "detect": cmd_detect,
        "monitor": cmd_monitor,
        "pipeline": cmd_pipeline,
        "stats": cmd_stats,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
