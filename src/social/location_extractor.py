"""
Location Extractor for Traffic Events.

Extracts and normalizes location information from social media text
using NER and pattern matching.
"""

import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Try to import spaCy
try:
    import spacy

    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning(
        "spaCy not installed. Install with: pip install spacy && python -m spacy download en_core_web_sm"
    )


@dataclass
class ExtractedLocation:
    """Container for extracted location information."""

    text: str
    location_type: str  # road, intersection, landmark, city, region
    confidence: float
    start_pos: int
    end_pos: int
    normalized: Optional[str] = None
    coordinates: Optional[Tuple[float, float]] = None


@dataclass
class LocationExtractionResult:
    """Result of location extraction from text."""

    original_text: str
    locations: List[ExtractedLocation] = field(default_factory=list)
    primary_location: Optional[ExtractedLocation] = None
    affected_area: Optional[str] = None


class LocationExtractor:
    """
    Extracts location information from social media text.

    Uses combination of:
    - Named Entity Recognition (spaCy)
    - Pattern matching for road names, intersections
    - Gazetteer lookup for known locations

    Example:
        extractor = LocationExtractor()
        result = extractor.extract("Accident on I-95 near Exit 42")
        print(result.primary_location)  # I-95
    """

    # Road name patterns
    ROAD_PATTERNS = [
        # US Interstate highways: I-95, I-495
        r"\b(I-?\d+)\b",
        # US Routes: US-1, Route 66
        r"\b(US-?\d+|Route\s+\d+|Rt\.?\s*\d+)\b",
        # State routes: SR-9, State Route 1
        r"\b(SR-?\d+|State\s+Route\s+\d+)\b",
        # Highways: Highway 101, Hwy 1
        r"\b(Highway\s+\d+|Hwy\.?\s*\d+)\b",
        # Named roads: Main Street, Oak Avenue
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Circle|Cir|Court|Ct|Parkway|Pkwy|Highway|Hwy))\b",
        # UK roads: A1, M25, B4510
        r"\b([AMB]\d+)\b",
        # Numbered streets: 5th Street, 42nd Avenue
        r"\b(\d+(?:st|nd|rd|th)\s+(?:Street|St|Avenue|Ave|Road|Rd))\b",
    ]

    # Intersection patterns
    INTERSECTION_PATTERNS = [
        r"(?:intersection\s+of\s+)?([^,]+)\s+(?:and|&|at)\s+([^,]+)",
        r"(?:corner\s+of\s+)?([^,]+)\s+(?:and|&)\s+([^,]+)",
        r"([^,]+)\s*/\s*([^,]+)",  # Road1 / Road2
    ]

    # Direction indicators
    DIRECTION_PATTERNS = [
        r"\b(northbound|southbound|eastbound|westbound|NB|SB|EB|WB)\b",
        r"\b(north|south|east|west)\s+of\b",
        r"\b(heading|toward|towards)\s+(\w+)\b",
    ]

    # Exit/entrance patterns
    EXIT_PATTERNS = [
        r"\b(exit|entrance|ramp|on-ramp|off-ramp)\s*#?\s*(\d+[A-Z]?)\b",
        r"\b(mile\s*marker|MM)\s*(\d+(?:\.\d+)?)\b",
    ]

    # Pakistan-specific patterns (for CrisisNLP data)
    PAKISTAN_PATTERNS = [
        r"\b(Lahore|Karachi|Islamabad|Rawalpindi|Faisalabad|Multan|Peshawar|Quetta)\b",
        r"\b(Punjab|Sindh|KPK|Balochistan|Gilgit-Baltistan)\b",
        r"\b(GT\s*Road|Motorway|M-\d+)\b",
    ]

    def __init__(
        self,
        use_spacy: bool = True,
        spacy_model: str = "en_core_web_sm",
        custom_gazetteer: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize location extractor.

        Args:
            use_spacy: Whether to use spaCy NER
            spacy_model: spaCy model name
            custom_gazetteer: Custom location name mappings
        """
        self.use_spacy = use_spacy and SPACY_AVAILABLE
        self.nlp = None

        if self.use_spacy:
            try:
                self.nlp = spacy.load(spacy_model)
                logger.info(f"Loaded spaCy model: {spacy_model}")
            except OSError:
                logger.warning(
                    f"spaCy model {spacy_model} not found. Run: python -m spacy download {spacy_model}"
                )
                self.use_spacy = False

        # Compile patterns
        self.road_patterns = [re.compile(p, re.IGNORECASE) for p in self.ROAD_PATTERNS]
        self.intersection_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.INTERSECTION_PATTERNS
        ]
        self.direction_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.DIRECTION_PATTERNS
        ]
        self.exit_patterns = [re.compile(p, re.IGNORECASE) for p in self.EXIT_PATTERNS]
        self.pakistan_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.PAKISTAN_PATTERNS
        ]

        # Gazetteer for normalization
        self.gazetteer = custom_gazetteer or {}

    def _extract_with_spacy(self, text: str) -> List[ExtractedLocation]:
        """Extract locations using spaCy NER."""
        locations = []

        if not self.nlp:
            return locations

        doc = self.nlp(text)

        for ent in doc.ents:
            if ent.label_ in ["GPE", "LOC", "FAC"]:  # Geo-political, Location, Facility
                location_type = {"GPE": "city", "LOC": "region", "FAC": "landmark"}.get(
                    ent.label_, "unknown"
                )

                locations.append(
                    ExtractedLocation(
                        text=ent.text,
                        location_type=location_type,
                        confidence=0.8,  # spaCy doesn't provide confidence
                        start_pos=ent.start_char,
                        end_pos=ent.end_char,
                    )
                )

        return locations

    def _extract_with_patterns(self, text: str) -> List[ExtractedLocation]:
        """Extract locations using regex patterns."""
        locations = []

        # Extract road names
        for pattern in self.road_patterns:
            for match in pattern.finditer(text):
                locations.append(
                    ExtractedLocation(
                        text=match.group(0),
                        location_type="road",
                        confidence=0.9,
                        start_pos=match.start(),
                        end_pos=match.end(),
                    )
                )

        # Extract Pakistan-specific locations
        for pattern in self.pakistan_patterns:
            for match in pattern.finditer(text):
                loc_text = match.group(0)
                # Determine type based on match
                if any(
                    city in loc_text
                    for city in [
                        "Lahore",
                        "Karachi",
                        "Islamabad",
                        "Rawalpindi",
                        "Faisalabad",
                        "Multan",
                        "Peshawar",
                        "Quetta",
                    ]
                ):
                    loc_type = "city"
                elif any(
                    prov in loc_text
                    for prov in ["Punjab", "Sindh", "KPK", "Balochistan"]
                ):
                    loc_type = "region"
                else:
                    loc_type = "road"

                locations.append(
                    ExtractedLocation(
                        text=loc_text,
                        location_type=loc_type,
                        confidence=0.95,
                        start_pos=match.start(),
                        end_pos=match.end(),
                    )
                )

        # Extract exits/mile markers
        for pattern in self.exit_patterns:
            for match in pattern.finditer(text):
                locations.append(
                    ExtractedLocation(
                        text=match.group(0),
                        location_type="exit",
                        confidence=0.85,
                        start_pos=match.start(),
                        end_pos=match.end(),
                    )
                )

        return locations

    def _extract_directions(self, text: str) -> List[Dict[str, str]]:
        """Extract direction information."""
        directions = []

        for pattern in self.direction_patterns:
            for match in pattern.finditer(text):
                directions.append(
                    {"text": match.group(0), "direction": match.group(1).lower()}
                )

        return directions

    def _deduplicate_locations(
        self, locations: List[ExtractedLocation]
    ) -> List[ExtractedLocation]:
        """Remove overlapping location extractions."""
        if not locations:
            return []

        # Sort by start position, then by length (longer first)
        sorted_locs = sorted(
            locations, key=lambda x: (x.start_pos, -(x.end_pos - x.start_pos))
        )

        result = []
        last_end = -1

        for loc in sorted_locs:
            # Skip if overlaps with previous
            if loc.start_pos < last_end:
                continue
            result.append(loc)
            last_end = loc.end_pos

        return result

    def _normalize_location(self, location: ExtractedLocation) -> ExtractedLocation:
        """Normalize location text using gazetteer."""
        text_lower = location.text.lower()

        # Check gazetteer
        if text_lower in self.gazetteer:
            location.normalized = self.gazetteer[text_lower]
        else:
            # Basic normalization
            normalized = location.text.strip()
            # Expand common abbreviations
            abbreviations = {
                "st": "Street",
                "st.": "Street",
                "ave": "Avenue",
                "ave.": "Avenue",
                "rd": "Road",
                "rd.": "Road",
                "blvd": "Boulevard",
                "blvd.": "Boulevard",
                "dr": "Drive",
                "dr.": "Drive",
                "ln": "Lane",
                "ln.": "Lane",
                "hwy": "Highway",
                "hwy.": "Highway",
            }
            for abbr, full in abbreviations.items():
                pattern = re.compile(rf"\b{abbr}\b", re.IGNORECASE)
                normalized = pattern.sub(full, normalized)

            location.normalized = normalized

        return location

    def _select_primary_location(
        self, locations: List[ExtractedLocation]
    ) -> Optional[ExtractedLocation]:
        """Select the most relevant primary location."""
        if not locations:
            return None

        # Priority: road > intersection > exit > city > region > landmark
        type_priority = {
            "road": 1,
            "intersection": 2,
            "exit": 3,
            "city": 4,
            "region": 5,
            "landmark": 6,
            "unknown": 7,
        }

        sorted_locs = sorted(
            locations,
            key=lambda x: (type_priority.get(x.location_type, 10), -x.confidence),
        )

        return sorted_locs[0]

    def extract(self, text: str) -> LocationExtractionResult:
        """
        Extract all location information from text.

        Args:
            text: Input text

        Returns:
            LocationExtractionResult with all extracted locations
        """
        all_locations = []

        # Extract with spaCy if available
        if self.use_spacy:
            spacy_locs = self._extract_with_spacy(text)
            all_locations.extend(spacy_locs)

        # Extract with patterns
        pattern_locs = self._extract_with_patterns(text)
        all_locations.extend(pattern_locs)

        # Deduplicate
        unique_locations = self._deduplicate_locations(all_locations)

        # Normalize
        normalized_locations = [
            self._normalize_location(loc) for loc in unique_locations
        ]

        # Select primary location
        primary = self._select_primary_location(normalized_locations)

        # Determine affected area description
        affected_area = None
        if normalized_locations:
            loc_texts = [loc.normalized or loc.text for loc in normalized_locations[:3]]
            affected_area = ", ".join(loc_texts)

        return LocationExtractionResult(
            original_text=text,
            locations=normalized_locations,
            primary_location=primary,
            affected_area=affected_area,
        )

    def extract_batch(self, texts: List[str]) -> List[LocationExtractionResult]:
        """
        Extract locations from multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of LocationExtractionResult objects
        """
        return [self.extract(text) for text in texts]

    def extract_from_tweet(self, tweet: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract location from a tweet dictionary.

        Also considers tweet metadata (user location, geo tags).

        Args:
            tweet: Tweet dictionary from API

        Returns:
            Tweet dictionary with added location fields
        """
        text = tweet.get("text", "")

        # Extract from text
        result = self.extract(text)

        # Also check author location
        author = tweet.get("author", {})
        author_location = author.get("location", "")

        if author_location and not result.primary_location:
            author_result = self.extract(author_location)
            if author_result.primary_location:
                result.locations.append(author_result.primary_location)
                if not result.primary_location:
                    result.primary_location = author_result.primary_location

        # Check for geo coordinates
        geo = tweet.get("geo", {})
        if geo:
            coords = geo.get("coordinates", {})
            if coords:
                if result.primary_location:
                    result.primary_location.coordinates = (
                        coords.get("lat"),
                        coords.get("lon"),
                    )

        # Add to tweet
        tweet["extracted_locations"] = [
            {
                "text": loc.text,
                "type": loc.location_type,
                "confidence": loc.confidence,
                "normalized": loc.normalized,
            }
            for loc in result.locations
        ]

        tweet["primary_location"] = (
            result.primary_location.normalized or result.primary_location.text
            if result.primary_location
            else None
        )

        tweet["affected_area"] = result.affected_area

        return tweet

    def add_to_gazetteer(self, locations: Dict[str, str]):
        """
        Add locations to the gazetteer for normalization.

        Args:
            locations: Dictionary mapping raw text to normalized names
        """
        self.gazetteer.update({k.lower(): v for k, v in locations.items()})

    def save_gazetteer(self, path: Path):
        """Save gazetteer to file."""
        with open(path, "w") as f:
            json.dump(self.gazetteer, f, indent=2)

    def load_gazetteer(self, path: Path):
        """Load gazetteer from file."""
        with open(path, "r") as f:
            self.gazetteer = json.load(f)
