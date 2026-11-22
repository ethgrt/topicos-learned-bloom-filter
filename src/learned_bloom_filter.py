
import numpy as np
import pandas as pd

from src.bloom_filter import BloomFilter
from src.features import FEATURE_NAMES, extract_features


class LearnedBloomFilter:
    """Learned Bloom Filter with a logistic regression model and backup BF."""

    def __init__(self, model, blacklist, tau=0.9, backup_fpr=0.001):
        if not 0 <= tau <= 1:
            raise ValueError("tau must be between 0 and 1.")

        if not 0 < backup_fpr < 1:
            raise ValueError("backup_fpr must be between 0 and 1.")

        self.model = model
        self.tau = tau
        self.backup_fpr = backup_fpr
        self.backup = None
        self.backup_key_count = 0

        # Build the backup from blacklist keys rejected by the model
        blacklist = list(blacklist)
        scores = self.predict_scores(blacklist)

        backup_keys = [
            url for url, score in zip(blacklist, scores)
            if score < self.tau
        ]

        self.backup_key_count = len(backup_keys)

        if backup_keys:
            self.backup = BloomFilter(
                n=len(backup_keys),
                target_fpr=self.backup_fpr
            )

            for url in backup_keys:
                self.backup.add(url)

    def predict_scores(self, urls):
        """Predict membership scores for a batch of URLs."""
        urls = list(urls)

        if not urls:
            return np.array([], dtype=float)

        features = pd.DataFrame(
            [extract_features(url) for url in urls],
            columns=FEATURE_NAMES
        )

        return self.model.predict_proba(features)[:, 1]

    def contains(self, url):
        """Check membership for a single URL."""
        score = self.predict_scores([url])[0]

        if score >= self.tau:
            return True

        if self.backup is None:
            return False

        return self.backup.contains(url)

    def contains_many(self, urls):
        """Check membership for a batch of URLs."""
        urls = list(urls)
        scores = self.predict_scores(urls)

        predictions = scores >= self.tau

        if self.backup is not None:
            for i, url in enumerate(urls):
                if not predictions[i]:
                    predictions[i] = self.backup.contains(url)

        return predictions

    def model_memory_bytes(self):
        """Count numeric model and scaler inference parameters."""
        scaler = self.model.named_steps["scaler"]
        classifier = self.model.named_steps["classifier"]

        arrays = [
            scaler.mean_,
            scaler.scale_,
            classifier.coef_,
            classifier.intercept_
        ]

        return sum(array.nbytes for array in arrays)

    def backup_memory_bytes(self):
        """Return backup bit-array memory in bytes."""
        if self.backup is None:
            return 0

        return self.backup.memory_bytes()

    def total_memory_bytes(self):
        """Return numeric model state plus backup bit-array memory."""
        return self.model_memory_bytes() + self.backup_memory_bytes()
