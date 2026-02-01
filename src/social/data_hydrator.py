"""
Data Hydrator for CrisisNLP Tweet IDs.

Converts tweet IDs from CrisisNLP dataset to full tweet data using
twitterapi.io API, with progress tracking and caching.
"""

import json
import csv
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
from datetime import datetime
from tqdm import tqdm

from .config import Config
from .twitter_client import TwitterClient, NoAvailableKeysError

logger = logging.getLogger(__name__)


class DataHydrator:
    """
    Hydrates CrisisNLP tweet IDs into full tweet data.

    Features:
    - Reads tweet IDs from CrisisNLP CSV files
    - Fetches full tweet data via Twitter API
    - Saves progress incrementally (resume on failure)
    - Caches hydrated tweets to avoid re-downloading
    - Tracks deleted/unavailable tweets

    Example:
        config = Config.from_env()
        hydrator = DataHydrator(config)
        tweets = hydrator.hydrate(max_tweets=5000)
    """

    def __init__(self, config: Config, client: Optional[TwitterClient] = None):
        """
        Initialize the data hydrator.

        Args:
            config: Configuration object
            client: Optional TwitterClient (created from config if not provided)
        """
        self.config = config
        self.client = client or TwitterClient(
            api_keys=config.api_keys,
            max_retries=config.max_retries,
            retry_delay=config.retry_delay,
            request_timeout=config.request_timeout,
            max_qps=config.max_qps,
        )

        # Track progress
        self.progress = self._load_progress()

    def _load_progress(self) -> Dict[str, Any]:
        """Load hydration progress from disk.

        Returns:
            Progress dictionary with processed files and IDs
        """
        progress_file = self.config.get_progress_file_path()
        if progress_file.exists():
            try:
                with open(progress_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load progress: {e}")

        return {
            "processed_ids": [],
            "failed_ids": [],
            "total_hydrated": 0,
            "files_processed": [],
            "last_updated": None,
        }

    def _save_progress(self):
        """Save hydration progress to disk."""
        self.progress["last_updated"] = datetime.now().isoformat()
        progress_file = self.config.get_progress_file_path()

        with open(progress_file, "w") as f:
            json.dump(self.progress, f, indent=2)

    def _get_cached_ids(self) -> Set[str]:
        """Get set of already hydrated tweet IDs.

        Returns:
            Set of tweet IDs that have been cached
        """
        cached_ids = set()

        for hydrated_file in self.config.hydrated_tweets_dir.glob("*_hydrated.jsonl"):
            try:
                with open(hydrated_file, "r", encoding="utf-8") as f:
                    for line in f:
                        tweet = json.loads(line.strip())
                        if "id" in tweet:
                            cached_ids.add(str(tweet["id"]))
            except Exception as e:
                logger.warning(f"Error reading cached file {hydrated_file}: {e}")

        return cached_ids

    def read_crisis_nlp_ids(self, max_ids: Optional[int] = None) -> List[str]:
        """
        Read tweet IDs from CrisisNLP CSV files.

        Args:
            max_ids: Maximum number of IDs to read (None for all)

        Returns:
            List of tweet ID strings
        """
        all_ids = []

        # Find all CSV files
        csv_files = sorted(self.config.crisisnlp_dir.glob("*.csv"))

        if not csv_files:
            logger.error(f"No CSV files found in {self.config.crisisnlp_dir}")
            return []

        logger.info(f"Found {len(csv_files)} CrisisNLP files")

        for csv_file in csv_files:
            try:
                with open(csv_file, "r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    header = next(reader, None)  # Skip header

                    for row in reader:
                        if row and len(row) >= 1:
                            # Tweet ID is first column, may be quoted
                            tweet_id = row[0].strip().strip("'\"")
                            if tweet_id and tweet_id.isdigit():
                                all_ids.append(tweet_id)

                        if max_ids and len(all_ids) >= max_ids:
                            break

                logger.info(f"Read {len(all_ids)} IDs from {csv_file.name}")

                if max_ids and len(all_ids) >= max_ids:
                    break

            except Exception as e:
                logger.error(f"Error reading {csv_file}: {e}")

        # Remove duplicates while preserving order
        seen = set()
        unique_ids = []
        for tid in all_ids:
            if tid not in seen:
                seen.add(tid)
                unique_ids.append(tid)

        logger.info(f"Total unique tweet IDs: {len(unique_ids)}")
        return unique_ids[:max_ids] if max_ids else unique_ids

    def _save_tweets_batch(self, tweets: List[Dict[str, Any]], output_file: Path):
        """
        Append tweets to JSONL file.

        Args:
            tweets: List of tweet dictionaries
            output_file: Path to output file
        """
        with open(output_file, "a", encoding="utf-8") as f:
            for tweet in tweets:
                f.write(json.dumps(tweet, ensure_ascii=False) + "\n")

    def hydrate(
        self,
        max_tweets: Optional[int] = None,
        skip_cached: bool = True,
        output_filename: str = "hydrated_tweets.jsonl",
    ) -> Tuple[int, int]:
        """
        Hydrate tweet IDs to full tweet data.

        Args:
            max_tweets: Maximum tweets to hydrate (default from config)
            skip_cached: Skip already hydrated tweets
            output_filename: Name of output file

        Returns:
            Tuple of (successful_count, failed_count)
        """
        max_tweets = max_tweets or self.config.max_tweets_to_hydrate

        # Read tweet IDs
        logger.info(f"Reading tweet IDs (max: {max_tweets})...")
        tweet_ids = self.read_crisis_nlp_ids(
            max_ids=max_tweets * 2
        )  # Read extra in case of failures

        if not tweet_ids:
            logger.error("No tweet IDs found")
            return 0, 0

        # Filter out cached IDs if requested
        if skip_cached:
            cached_ids = self._get_cached_ids()
            original_count = len(tweet_ids)
            tweet_ids = [tid for tid in tweet_ids if tid not in cached_ids]
            logger.info(
                f"Skipping {original_count - len(tweet_ids)} already cached tweets"
            )

        # Limit to max_tweets
        tweet_ids = tweet_ids[:max_tweets]

        if not tweet_ids:
            logger.info("All requested tweets are already cached")
            return 0, 0

        logger.info(f"Hydrating {len(tweet_ids)} tweets...")

        output_file = self.config.hydrated_tweets_dir / output_filename
        successful = 0
        failed = 0

        # Process in batches with progress bar
        batch_size = self.config.batch_size

        try:
            with tqdm(total=len(tweet_ids), desc="Hydrating tweets") as pbar:
                for batch_tweets in self.client.get_tweets_by_ids_iter(
                    tweet_ids, batch_size=batch_size
                ):
                    if batch_tweets:
                        self._save_tweets_batch(batch_tweets, output_file)
                        successful += len(batch_tweets)

                        # Track processed IDs
                        for tweet in batch_tweets:
                            self.progress["processed_ids"].append(tweet.get("id"))

                    # Update progress
                    batch_processed = batch_size
                    failed += batch_size - len(batch_tweets)
                    pbar.update(batch_processed)

                    # Save progress periodically
                    if successful % self.config.save_interval == 0:
                        self.progress["total_hydrated"] = successful
                        self._save_progress()

        except NoAvailableKeysError:
            logger.error("All API keys exhausted. Progress saved.")
        except KeyboardInterrupt:
            logger.info("Hydration interrupted. Progress saved.")
        finally:
            # Final progress save
            self.progress["total_hydrated"] = successful
            self._save_progress()

        logger.info(
            f"Hydration complete: {successful} successful, {failed} failed/deleted"
        )
        return successful, failed

    def load_hydrated_tweets(
        self, filename: str = "hydrated_tweets.jsonl"
    ) -> List[Dict[str, Any]]:
        """
        Load previously hydrated tweets from disk.

        Args:
            filename: Name of hydrated tweets file

        Returns:
            List of tweet dictionaries
        """
        tweets = []
        hydrated_file = self.config.hydrated_tweets_dir / filename

        if not hydrated_file.exists():
            logger.warning(f"Hydrated file not found: {hydrated_file}")
            return tweets

        with open(hydrated_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        tweets.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse line: {e}")

        logger.info(f"Loaded {len(tweets)} hydrated tweets from {hydrated_file}")
        return tweets

    def get_hydration_stats(self) -> Dict[str, Any]:
        """
        Get statistics about hydration progress.

        Returns:
            Dictionary with hydration statistics
        """
        cached_ids = self._get_cached_ids()

        total_available = len(self.read_crisis_nlp_ids())

        return {
            "total_available_ids": total_available,
            "total_hydrated": len(cached_ids),
            "hydration_percentage": (
                (len(cached_ids) / total_available * 100) if total_available > 0 else 0
            ),
            "progress": self.progress,
            "api_key_stats": self.client.get_key_stats(),
        }
