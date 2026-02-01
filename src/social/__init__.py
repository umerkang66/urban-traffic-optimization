"""
Module 4: Social Media Event Detection (NLP Module)

This module detects traffic-related events from social media using BERT-based
classification and NER for location extraction.

Components:
- TwitterClient: API wrapper for twitterapi.io with key rotation
- DataHydrator: Converts CrisisNLP tweet IDs to full tweet data
- TextPreprocessor: Cleans and normalizes tweet text
- EventClassifier: BERT-based multi-class event classification
- LocationExtractor: NER-based location extraction from tweets
- EventDetector: Main pipeline combining all components

Output: social_events.csv with structured event data for Modules 5 & 6
"""

from .config import Config
from .twitter_client import TwitterClient
from .data_hydrator import DataHydrator
from .preprocessor import TextPreprocessor
from .event_classifier import EventClassifier
from .location_extractor import LocationExtractor
from .event_detector import EventDetector

__all__ = [
    "Config",
    "TwitterClient",
    "DataHydrator",
    "TextPreprocessor",
    "EventClassifier",
    "LocationExtractor",
    "EventDetector",
]
