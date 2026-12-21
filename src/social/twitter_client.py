"""
Twitter API Client with automatic key rotation and fallback.

Uses twitterapi.io API with multiple API keys for resilience.
"""

import time
import logging
from typing import List, Dict, Any, Optional, Iterator
from dataclasses import dataclass
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


@dataclass
class APIKeyState:
    """Tracks state of an API key."""

    key: str
    is_active: bool = True
    failure_count: int = 0
    last_failure_time: float = 0.0
    total_requests: int = 0

    def mark_failure(self):
        """Mark a failure for this key."""
        self.failure_count += 1
        self.last_failure_time = time.time()
        if self.failure_count >= 3:
            self.is_active = False
            logger.warning(
                f"API key ...{self.key[-8:]} deactivated after {self.failure_count} failures"
            )

    def mark_success(self):
        """Mark a successful request."""
        self.failure_count = 0
        self.total_requests += 1

    def try_reactivate(self, cooldown: float = 300.0) -> bool:
        """Try to reactivate key after cooldown period.

        Args:
            cooldown: Seconds to wait before reactivating

        Returns:
            True if key was reactivated
        """
        if not self.is_active and time.time() - self.last_failure_time > cooldown:
            self.is_active = True
            self.failure_count = 0
            logger.info(f"API key ...{self.key[-8:]} reactivated after cooldown")
            return True
        return False


class TwitterAPIError(Exception):
    """Base exception for Twitter API errors."""

    pass


class ServiceDiscontinuedError(TwitterAPIError):
    """A provider shutdown cannot be recovered by rotating keys."""


class RateLimitError(TwitterAPIError):
    """Rate limit exceeded."""

    pass


class AuthenticationError(TwitterAPIError):
    """API key invalid or expired."""

    pass


class NoAvailableKeysError(TwitterAPIError):
    """All API keys exhausted."""

    pass


class TwitterClient:
    """
    Twitter API client using twitterapi.io with automatic key rotation.

    Features:
    - Multiple API keys with automatic fallback
    - Rate limiting with exponential backoff
    - Request retries with configurable delays
    - Progress tracking for batch operations

    Example:
        client = TwitterClient(api_keys=["key1", "key2", "key3"])
        tweets = client.get_tweets_by_ids(["123456789", "987654321"])
    """

    BASE_URL = "https://api.twitterapi.io"

    def __init__(
        self,
        api_keys: List[str],
        max_retries: int = 3,
        retry_delay: float = 1.0,
        request_timeout: int = 30,
        max_qps: int = 200,
    ):
        """
        Initialize Twitter client.

        Args:
            api_keys: List of API keys (will rotate on failure)
            max_retries: Maximum retries per request
            retry_delay: Base delay between retries (exponential backoff)
            request_timeout: Request timeout in seconds
            max_qps: Maximum queries per second
        """
        if not api_keys:
            raise ValueError("At least one API key is required")

        self.key_states = [APIKeyState(key=k) for k in api_keys]
        self.current_key_index = 0
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.request_timeout = request_timeout
        self.min_request_interval = 1.0 / max_qps
        self.last_request_time = 0.0

        # Setup session with retry logic
        self.session = requests.Session()
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=retry_delay,
            status_forcelist=[500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)

        logger.info(f"TwitterClient initialized with {len(api_keys)} API keys")

    def _get_active_key(self) -> APIKeyState:
        """Get the next active API key.

        Returns:
            Active APIKeyState

        Raises:
            NoAvailableKeysError: If all keys are exhausted
        """
        # Try to reactivate keys
        for key_state in self.key_states:
            key_state.try_reactivate()

        # Find active keys
        active_keys = [ks for ks in self.key_states if ks.is_active]

        if not active_keys:
            raise NoAvailableKeysError(
                "All API keys are exhausted. Wait for cooldown or add new keys."
            )

        # Round-robin through active keys
        for _ in range(len(self.key_states)):
            key_state = self.key_states[self.current_key_index]
            self.current_key_index = (self.current_key_index + 1) % len(self.key_states)
            if key_state.is_active:
                return key_state

        return active_keys[0]

    def _rate_limit(self):
        """Apply rate limiting between requests."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self.last_request_time = time.time()

    def _make_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        data: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Make an API request with automatic key rotation.

        Args:
            method: HTTP method (GET, POST)
            endpoint: API endpoint path
            params: Query parameters
            data: Request body data

        Returns:
            JSON response as dictionary

        Raises:
            TwitterAPIError: On unrecoverable API errors
        """
        url = f"{self.BASE_URL}{endpoint}"
        last_error = None

        for attempt in range(self.max_retries * len(self.key_states)):
            try:
                key_state = self._get_active_key()
                self._rate_limit()

                headers = {"x-api-key": key_state.key}

                logger.debug(f"Request to {endpoint} with key ...{key_state.key[-8:]}")

                response = self.session.request(
                    method=method,
                    url=url,
                    headers=headers,
                    params=params,
                    json=data,
                    timeout=self.request_timeout,
                )

                # Handle response codes
                if response.status_code == 200:
                    key_state.mark_success()
                    return response.json()

                if response.status_code == 410:
                    try:
                        body = response.json()
                    except ValueError:
                        body = None
                    if isinstance(body, dict) and body.get("code") == "service_discontinued":
                        raise ServiceDiscontinuedError(
                            "TwitterAPI.io has shut down (HTTP 410). "
                            "Retrying with another key will not restore access."
                        )

                if response.status_code == 401:
                    logger.error(
                        f"Authentication failed for key ...{key_state.key[-8:]}"
                    )
                    key_state.mark_failure()
                    key_state.is_active = False  # Immediately deactivate invalid key
                    continue

                elif response.status_code == 429:
                    logger.warning(f"Rate limit hit for key ...{key_state.key[-8:]}")
                    key_state.mark_failure()
                    # Exponential backoff
                    time.sleep(self.retry_delay * (2 ** (attempt % 3)))
                    continue

                elif response.status_code >= 500:
                    logger.warning(
                        f"Server error {response.status_code}: {response.text}"
                    )
                    time.sleep(self.retry_delay)
                    continue

                else:
                    error_msg = f"API error {response.status_code}: {response.text}"
                    logger.error(error_msg)
                    last_error = TwitterAPIError(error_msg)
                    key_state.mark_failure()

            except requests.exceptions.Timeout:
                logger.warning(f"Request timeout for key ...{key_state.key[-8:]}")
                key_state.mark_failure()
                last_error = TwitterAPIError("Request timeout")

            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed: {e}")
                last_error = TwitterAPIError(str(e))

        raise last_error or TwitterAPIError("Max retries exceeded")

    def get_tweets_by_ids(
        self, tweet_ids: List[str], batch_size: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Fetch tweets by their IDs.

        Args:
            tweet_ids: List of tweet ID strings
            batch_size: Number of IDs per request (max 100)

        Returns:
            List of tweet data dictionaries
        """
        all_tweets = []

        for i in range(0, len(tweet_ids), batch_size):
            batch = tweet_ids[i : i + batch_size]
            ids_param = ",".join(batch)

            try:
                response = self._make_request(
                    method="GET",
                    endpoint="/twitter/tweets",
                    params={"tweet_ids": ids_param},
                )

                tweets = response.get("tweets", [])
                all_tweets.extend(tweets)

                logger.debug(
                    f"Fetched {len(tweets)} tweets (batch {i//batch_size + 1})"
                )

            except ServiceDiscontinuedError:
                raise
            except NoAvailableKeysError:
                logger.error("All API keys exhausted during batch fetch")
                break
            except TwitterAPIError as e:
                logger.error(f"Failed to fetch batch: {e}")
                continue

        return all_tweets

    def get_tweets_by_ids_iter(
        self, tweet_ids: List[str], batch_size: int = 100
    ) -> Iterator[List[Dict[str, Any]]]:
        """
        Iterate over batches of tweets by their IDs.

        Yields batches for progress tracking and incremental saving.

        Args:
            tweet_ids: List of tweet ID strings
            batch_size: Number of IDs per request

        Yields:
            Batches of tweet data dictionaries
        """
        for i in range(0, len(tweet_ids), batch_size):
            batch = tweet_ids[i : i + batch_size]
            ids_param = ",".join(batch)

            try:
                response = self._make_request(
                    method="GET",
                    endpoint="/twitter/tweets",
                    params={"tweet_ids": ids_param},
                )

                tweets = response.get("tweets", [])
                yield tweets

            except ServiceDiscontinuedError:
                raise
            except NoAvailableKeysError:
                logger.error("All API keys exhausted")
                raise
            except TwitterAPIError as e:
                logger.warning(f"Batch failed, yielding empty: {e}")
                yield []

    def search_tweets(
        self,
        query: str,
        query_type: str = "Latest",
        max_results: int = 100,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search for tweets using advanced search.

        Args:
            query: Search query string
            query_type: "Latest" or "Top"
            max_results: Maximum tweets to return
            cursor: Pagination cursor

        Returns:
            Dictionary with tweets and pagination info
        """
        params = {"query": query, "queryType": query_type}
        if cursor:
            params["cursor"] = cursor

        return self._make_request(
            method="GET", endpoint="/twitter/tweet/advanced_search", params=params
        )

    def search_tweets_iter(
        self, query: str, query_type: str = "Latest", max_results: int = 1000
    ) -> Iterator[Dict[str, Any]]:
        """
        Iterate over search results with automatic pagination.

        Args:
            query: Search query string
            query_type: "Latest" or "Top"
            max_results: Maximum total tweets to fetch

        Yields:
            Individual tweet dictionaries
        """
        cursor = None
        total_fetched = 0

        while total_fetched < max_results:
            response = self.search_tweets(query, query_type, cursor=cursor)

            tweets = response.get("tweets", [])
            for tweet in tweets:
                yield tweet
                total_fetched += 1
                if total_fetched >= max_results:
                    return

            if not response.get("has_next_page") or not response.get("next_cursor"):
                break

            cursor = response["next_cursor"]

    def get_key_stats(self) -> List[Dict[str, Any]]:
        """Get statistics for all API keys.

        Returns:
            List of key statistics (masked keys)
        """
        return [
            {
                "key_suffix": f"...{ks.key[-8:]}",
                "is_active": ks.is_active,
                "failure_count": ks.failure_count,
                "total_requests": ks.total_requests,
            }
            for ks in self.key_states
        ]
