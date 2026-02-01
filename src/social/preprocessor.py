"""
Text Preprocessor for Social Media Event Detection.

Handles cleaning, normalization, and tokenization of tweet text
for downstream NLP tasks.
"""

import re
import string
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ProcessedText:
    """Container for processed text with metadata."""

    original: str
    cleaned: str
    tokens: List[str]
    hashtags: List[str]
    mentions: List[str]
    urls: List[str]
    has_location_indicator: bool


class TextPreprocessor:
    """
    Preprocessor for tweet text with traffic event detection focus.

    Features:
    - URL removal/replacement
    - Mention handling
    - Hashtag extraction and normalization
    - Emoji handling
    - Traffic-specific keyword preservation
    - Location indicator detection

    Example:
        preprocessor = TextPreprocessor()
        processed = preprocessor.process("Accident on Main St! #traffic @police")
    """

    # Traffic-related keywords to preserve
    TRAFFIC_KEYWORDS = {
        "accident",
        "crash",
        "collision",
        "wreck",
        "pile-up",
        "pileup",
        "traffic",
        "congestion",
        "jam",
        "gridlock",
        "delay",
        "blocked",
        "road",
        "highway",
        "street",
        "avenue",
        "intersection",
        "lane",
        "closed",
        "closure",
        "shutdown",
        "detour",
        "reroute",
        "protest",
        "rally",
        "demonstration",
        "march",
        "gathering",
        "flood",
        "flooding",
        "water",
        "rain",
        "storm",
        "weather",
        "construction",
        "roadwork",
        "maintenance",
        "repair",
        "ambulance",
        "police",
        "fire",
        "emergency",
        "rescue",
        "injured",
        "injury",
        "dead",
        "death",
        "fatality",
        "slow",
        "stopped",
        "standstill",
        "moving",
        "clear",
    }

    # Location indicators (words that often precede locations)
    LOCATION_INDICATORS = {
        "on",
        "at",
        "near",
        "by",
        "along",
        "between",
        "from",
        "to",
        "towards",
        "heading",
        "bound",
        "northbound",
        "southbound",
        "eastbound",
        "westbound",
        "exit",
        "entrance",
        "ramp",
        "intersection",
        "corner",
        "junction",
        "crossing",
    }

    # Regex patterns
    URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
    MENTION_PATTERN = re.compile(r"@(\w+)")
    HASHTAG_PATTERN = re.compile(r"#(\w+)")
    EMOJI_PATTERN = re.compile(
        "["
        "\U0001f600-\U0001f64f"  # emoticons
        "\U0001f300-\U0001f5ff"  # symbols & pictographs
        "\U0001f680-\U0001f6ff"  # transport & map symbols
        "\U0001f1e0-\U0001f1ff"  # flags
        "\U00002702-\U000027b0"
        "\U000024c2-\U0001f251"
        "]+",
        flags=re.UNICODE,
    )
    RT_PATTERN = re.compile(r"^RT\s+@\w+:\s*", re.IGNORECASE)
    MULTIPLE_SPACES = re.compile(r"\s+")

    def __init__(
        self,
        remove_urls: bool = True,
        remove_mentions: bool = False,
        remove_hashtags: bool = False,
        remove_emojis: bool = True,
        lowercase: bool = True,
        remove_punctuation: bool = False,
        min_token_length: int = 2,
    ):
        """
        Initialize preprocessor with options.

        Args:
            remove_urls: Replace URLs with placeholder
            remove_mentions: Remove @mentions
            remove_hashtags: Remove hashtags (keeps as words if False)
            remove_emojis: Remove emoji characters
            lowercase: Convert to lowercase
            remove_punctuation: Remove punctuation marks
            min_token_length: Minimum token length to keep
        """
        self.remove_urls = remove_urls
        self.remove_mentions = remove_mentions
        self.remove_hashtags = remove_hashtags
        self.remove_emojis = remove_emojis
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.min_token_length = min_token_length

    def extract_hashtags(self, text: str) -> List[str]:
        """Extract hashtags from text.

        Args:
            text: Input text

        Returns:
            List of hashtags (without # symbol)
        """
        return self.HASHTAG_PATTERN.findall(text)

    def extract_mentions(self, text: str) -> List[str]:
        """Extract @mentions from text.

        Args:
            text: Input text

        Returns:
            List of mentions (without @ symbol)
        """
        return self.MENTION_PATTERN.findall(text)

    def extract_urls(self, text: str) -> List[str]:
        """Extract URLs from text.

        Args:
            text: Input text

        Returns:
            List of URLs
        """
        return self.URL_PATTERN.findall(text)

    def has_location_indicator(self, text: str) -> bool:
        """Check if text contains location indicators.

        Args:
            text: Input text

        Returns:
            True if location indicators found
        """
        text_lower = text.lower()
        words = set(text_lower.split())
        return bool(words.intersection(self.LOCATION_INDICATORS))

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Remove RT prefix
        cleaned = self.RT_PATTERN.sub("", text)

        # Handle URLs
        if self.remove_urls:
            cleaned = self.URL_PATTERN.sub(" ", cleaned)

        # Handle mentions
        if self.remove_mentions:
            cleaned = self.MENTION_PATTERN.sub(" ", cleaned)
        else:
            # Keep mention text without @
            cleaned = self.MENTION_PATTERN.sub(r"\1", cleaned)

        # Handle hashtags
        if self.remove_hashtags:
            cleaned = self.HASHTAG_PATTERN.sub(" ", cleaned)
        else:
            # Keep hashtag text without #, split camelCase
            def split_hashtag(match):
                tag = match.group(1)
                # Split camelCase: "RoadClosure" -> "Road Closure"
                split = re.sub(r"([a-z])([A-Z])", r"\1 \2", tag)
                return " " + split + " "

            cleaned = self.HASHTAG_PATTERN.sub(split_hashtag, cleaned)

        # Handle emojis
        if self.remove_emojis:
            cleaned = self.EMOJI_PATTERN.sub(" ", cleaned)

        # Handle punctuation
        if self.remove_punctuation:
            cleaned = cleaned.translate(str.maketrans("", "", string.punctuation))

        # Normalize whitespace
        cleaned = self.MULTIPLE_SPACES.sub(" ", cleaned).strip()

        # Lowercase
        if self.lowercase:
            cleaned = cleaned.lower()

        return cleaned

    def tokenize(self, text: str) -> List[str]:
        """
        Simple word tokenization.

        Args:
            text: Input text

        Returns:
            List of tokens
        """
        # Simple whitespace tokenization
        tokens = text.split()

        # Filter by length
        if self.min_token_length > 0:
            tokens = [t for t in tokens if len(t) >= self.min_token_length]

        return tokens

    def process(self, text: str) -> ProcessedText:
        """
        Full preprocessing pipeline.

        Args:
            text: Input text

        Returns:
            ProcessedText object with all components
        """
        # Extract metadata before cleaning
        hashtags = self.extract_hashtags(text)
        mentions = self.extract_mentions(text)
        urls = self.extract_urls(text)
        has_location = self.has_location_indicator(text)

        # Clean text
        cleaned = self.clean_text(text)

        # Tokenize
        tokens = self.tokenize(cleaned)

        return ProcessedText(
            original=text,
            cleaned=cleaned,
            tokens=tokens,
            hashtags=hashtags,
            mentions=mentions,
            urls=urls,
            has_location_indicator=has_location,
        )

    def process_batch(self, texts: List[str]) -> List[ProcessedText]:
        """
        Process multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of ProcessedText objects
        """
        return [self.process(text) for text in texts]

    def process_tweet(self, tweet: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a tweet dictionary from API response.

        Args:
            tweet: Tweet dictionary with 'text' field

        Returns:
            Tweet dictionary with added processed fields
        """
        text = tweet.get("text", "")
        processed = self.process(text)

        tweet["processed_text"] = processed.cleaned
        tweet["extracted_hashtags"] = processed.hashtags
        tweet["extracted_mentions"] = processed.mentions
        tweet["has_location_indicator"] = processed.has_location_indicator

        return tweet

    def is_traffic_relevant(self, text: str, threshold: int = 1) -> bool:
        """
        Check if text is potentially traffic-relevant.

        Args:
            text: Input text
            threshold: Minimum keyword matches required

        Returns:
            True if text appears traffic-related
        """
        text_lower = text.lower()
        words = set(text_lower.split())

        # Check hashtags too
        hashtags = set(h.lower() for h in self.extract_hashtags(text))
        all_words = words.union(hashtags)

        matches = all_words.intersection(self.TRAFFIC_KEYWORDS)
        return len(matches) >= threshold

    def extract_severity_indicators(self, text: str) -> Dict[str, Any]:
        """
        Extract severity indicators from text.

        Args:
            text: Input text

        Returns:
            Dictionary with severity indicators
        """
        text_lower = text.lower()

        severity_keywords = {
            "high": [
                "fatal",
                "death",
                "dead",
                "serious",
                "major",
                "severe",
                "critical",
                "massive",
            ],
            "medium": ["injured", "injury", "blocked", "closed", "delay", "slow"],
            "low": ["minor", "small", "cleared", "clearing", "light"],
        }

        detected_severity = "unknown"
        matched_keywords = []

        for severity, keywords in severity_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    matched_keywords.append(keyword)
                    if detected_severity == "unknown":
                        detected_severity = severity
                    elif severity == "high":
                        detected_severity = "high"

        return {"severity": detected_severity, "severity_keywords": matched_keywords}
