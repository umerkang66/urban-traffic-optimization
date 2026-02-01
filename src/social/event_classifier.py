"""
BERT-based Event Classifier for Traffic Events.

Multi-class classification of social media posts into traffic event types.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

logger = logging.getLogger(__name__)

# Try to import transformers
try:
    from transformers import (
        BertTokenizer,
        BertForSequenceClassification,
        AutoTokenizer,
        AutoModelForSequenceClassification,
        get_linear_schedule_with_warmup,
    )

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning(
        "transformers library not installed. Install with: pip install transformers"
    )


@dataclass
class ClassificationResult:
    """Container for classification results."""

    text: str
    predicted_label: str
    predicted_index: int
    confidence: float
    all_probabilities: Dict[str, float]


class TweetDataset(Dataset):
    """PyTorch Dataset for tweet classification."""

    def __init__(
        self,
        texts: List[str],
        labels: Optional[List[int]] = None,
        tokenizer: Any = None,
        max_length: int = 128,
    ):
        """
        Initialize dataset.

        Args:
            texts: List of tweet texts
            labels: Optional list of label indices
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
        }

        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)

        return item


class EventClassifier:
    """
    BERT-based classifier for traffic event detection.

    Classifies tweets into categories:
    - accident: Traffic accidents, crashes, collisions
    - road_closure: Road closures, lane blockages
    - protest: Protests, demonstrations, rallies
    - weather: Weather-related incidents (floods, storms)
    - congestion: Traffic jams, delays
    - construction: Road construction, maintenance
    - irrelevant: Non-traffic-related content

    Supports:
    - Fine-tuning on labeled data
    - Zero-shot classification (using NLI model)
    - Inference with confidence scores

    Example:
        classifier = EventClassifier()
        results = classifier.predict(["Accident on Highway 5, 2 lanes blocked"])
    """

    EVENT_TYPES = [
        "accident",
        "road_closure",
        "protest",
        "weather",
        "congestion",
        "construction",
        "irrelevant",
    ]

    # Detailed descriptions for zero-shot classification
    EVENT_DESCRIPTIONS = {
        "accident": "traffic accident, car crash, vehicle collision, wreck",
        "road_closure": "road closed, lane blocked, street shutdown, road closure",
        "protest": "protest, demonstration, rally, march, gathering blocking traffic",
        "weather": "flooding, storm damage, rain causing traffic issues, weather emergency",
        "congestion": "traffic jam, heavy traffic, delays, slow moving traffic, gridlock",
        "construction": "road construction, roadwork, maintenance, repairs",
        "irrelevant": "not related to traffic, roads, or transportation",
    }

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 7,
        max_length: int = 128,
        device: Optional[str] = None,
        use_zero_shot: bool = False,
    ):
        """
        Initialize the classifier.

        Args:
            model_name: HuggingFace model name or path
            num_labels: Number of classification labels
            max_length: Maximum sequence length
            device: Device to use (cuda/cpu)
            use_zero_shot: Use zero-shot classification instead of fine-tuned
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers library required. Install with: pip install transformers"
            )

        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.use_zero_shot = use_zero_shot

        # Set device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Using device: {self.device}")

        # Initialize model
        if use_zero_shot:
            self._init_zero_shot_model()
        else:
            self._init_classification_model()

    def _init_classification_model(self):
        """Initialize standard classification model."""
        logger.info(f"Loading classification model: {self.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels
        )
        self.model.to(self.device)

        # Set label mappings
        self.id2label = {i: label for i, label in enumerate(self.EVENT_TYPES)}
        self.label2id = {label: i for i, label in enumerate(self.EVENT_TYPES)}

    def _init_zero_shot_model(self):
        """Initialize zero-shot NLI model."""
        logger.info("Loading zero-shot classification model")

        # Use a model trained for NLI (Natural Language Inference)
        nli_model = "facebook/bart-large-mnli"

        try:
            from transformers import pipeline

            self.zero_shot_pipeline = pipeline(
                "zero-shot-classification",
                model=nli_model,
                device=0 if self.device.type == "cuda" else -1,
            )
            self.tokenizer = None
            self.model = None
        except Exception as e:
            logger.warning(f"Failed to load zero-shot model: {e}")
            logger.info("Falling back to standard classification")
            self.use_zero_shot = False
            self._init_classification_model()

    def predict(
        self, texts: Union[str, List[str]], batch_size: int = 32
    ) -> List[ClassificationResult]:
        """
        Predict event types for texts.

        Args:
            texts: Single text or list of texts
            batch_size: Batch size for inference

        Returns:
            List of ClassificationResult objects
        """
        if isinstance(texts, str):
            texts = [texts]

        if self.use_zero_shot:
            return self._predict_zero_shot(texts)
        else:
            return self._predict_classification(texts, batch_size)

    def _predict_zero_shot(self, texts: List[str]) -> List[ClassificationResult]:
        """Predict using zero-shot classification."""
        results = []

        # Use event descriptions as candidate labels
        candidate_labels = list(self.EVENT_DESCRIPTIONS.values())
        label_names = list(self.EVENT_DESCRIPTIONS.keys())

        for text in texts:
            try:
                output = self.zero_shot_pipeline(
                    text, candidate_labels=candidate_labels, multi_label=False
                )

                # Map back to event type names
                probs = {}
                for label, score in zip(output["labels"], output["scores"]):
                    # Find matching event type
                    for event_type, desc in self.EVENT_DESCRIPTIONS.items():
                        if label == desc:
                            probs[event_type] = score
                            break

                # Get best prediction
                best_label = max(probs, key=probs.get)
                best_prob = probs[best_label]

                results.append(
                    ClassificationResult(
                        text=text,
                        predicted_label=best_label,
                        predicted_index=self.EVENT_TYPES.index(best_label),
                        confidence=best_prob,
                        all_probabilities=probs,
                    )
                )

            except Exception as e:
                logger.error(f"Zero-shot prediction failed: {e}")
                # Return default prediction
                results.append(
                    ClassificationResult(
                        text=text,
                        predicted_label="irrelevant",
                        predicted_index=6,
                        confidence=0.0,
                        all_probabilities={t: 0.0 for t in self.EVENT_TYPES},
                    )
                )

        return results

    def _predict_classification(
        self, texts: List[str], batch_size: int
    ) -> List[ClassificationResult]:
        """Predict using fine-tuned classification model."""
        self.model.eval()
        results = []

        dataset = TweetDataset(
            texts=texts, tokenizer=self.tokenizer, max_length=self.max_length
        )

        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)

                # Get predictions
                predictions = torch.argmax(probabilities, dim=-1)
                confidences = torch.max(probabilities, dim=-1).values

                # Convert to results
                for i in range(len(predictions)):
                    text_idx = batch_idx * batch_size + i
                    pred_idx = predictions[i].item()
                    probs = probabilities[i].cpu().numpy()

                    results.append(
                        ClassificationResult(
                            text=texts[text_idx],
                            predicted_label=self.id2label[pred_idx],
                            predicted_index=pred_idx,
                            confidence=confidences[i].item(),
                            all_probabilities={
                                self.id2label[j]: float(probs[j])
                                for j in range(len(probs))
                            },
                        )
                    )

        return results

    def train(
        self,
        train_texts: List[str],
        train_labels: List[str],
        val_texts: Optional[List[str]] = None,
        val_labels: Optional[List[str]] = None,
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        warmup_steps: int = 0,
    ) -> Dict[str, List[float]]:
        """
        Fine-tune the model on labeled data.

        Args:
            train_texts: Training texts
            train_labels: Training labels (event type strings)
            val_texts: Optional validation texts
            val_labels: Optional validation labels
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            warmup_steps: Number of warmup steps

        Returns:
            Dictionary with training history
        """
        if self.use_zero_shot:
            logger.warning(
                "Cannot train zero-shot model. Initialize with use_zero_shot=False"
            )
            return {}

        # Convert string labels to indices
        train_label_ids = [self.label2id[label] for label in train_labels]

        train_dataset = TweetDataset(
            texts=train_texts,
            labels=train_label_ids,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        # Training history
        history = {"train_loss": [], "val_accuracy": []}

        self.model.train()

        for epoch in range(epochs):
            total_loss = 0

            for batch in train_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()

                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=labels
                )

                loss = outputs.loss
                total_loss += loss.item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            avg_loss = total_loss / len(train_loader)
            history["train_loss"].append(avg_loss)

            # Validation
            if val_texts and val_labels:
                accuracy = self.evaluate(val_texts, val_labels)
                history["val_accuracy"].append(accuracy)
                logger.info(
                    f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Acc: {accuracy:.4f}"
                )
            else:
                logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

        return history

    def evaluate(self, texts: List[str], labels: List[str]) -> float:
        """
        Evaluate model accuracy.

        Args:
            texts: Test texts
            labels: True labels

        Returns:
            Accuracy score
        """
        results = self.predict(texts)
        correct = sum(1 for r, l in zip(results, labels) if r.predicted_label == l)
        return correct / len(labels)

    def save(self, path: Union[str, Path]):
        """
        Save model and config to directory.

        Args:
            path: Directory path to save to
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        if not self.use_zero_shot:
            self.model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)

        # Save config
        config = {
            "model_name": self.model_name,
            "num_labels": self.num_labels,
            "max_length": self.max_length,
            "use_zero_shot": self.use_zero_shot,
            "event_types": self.EVENT_TYPES,
            "id2label": self.id2label if not self.use_zero_shot else None,
            "label2id": self.label2id if not self.use_zero_shot else None,
        }

        with open(path / "classifier_config.json", "w") as f:
            json.dump(config, f, indent=2)

        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "EventClassifier":
        """
        Load model from directory.

        Args:
            path: Directory path to load from

        Returns:
            EventClassifier instance
        """
        path = Path(path)

        with open(path / "classifier_config.json", "r") as f:
            config = json.load(f)

        classifier = cls(
            model_name=str(path),  # Load from saved path
            num_labels=config["num_labels"],
            max_length=config["max_length"],
            use_zero_shot=config["use_zero_shot"],
        )

        logger.info(f"Model loaded from {path}")
        return classifier
