import numpy as np
from scipy.special import expit

from src.bloom_filter import BloomFilter
from src.features import FEATURE_NAMES, extract_features, feature_frame
from src.model import membership_scores


class LearnedBloomFilter:
    """Learned Bloom Filter with a logistic regression model and backup BF."""

    def __init__(
        self, model, blacklist, tau=0.9, backup_fpr=0.001, *, scores=None
    ):
        """Build the backup using scores aligned with the blacklist order."""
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
        scores = self._resolve_scores(blacklist, scores)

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
        return membership_scores(self.model, feature_frame(urls))

    def _resolve_scores(self, urls, scores):
        if scores is None:
            return self.predict_scores(urls)

        scores = np.asarray(scores)
        if scores.shape != (len(urls),):
            raise ValueError("Provide one score per URL in the same order.")
        return scores

    def contains(self, url):
        """Check membership for a single URL."""
        score = self.predict_scores([url])[0]

        if score >= self.tau:
            return True

        if self.backup is None:
            return False

        return self.backup.contains(url)

    def contains_many(self, urls, *, scores=None):
        """Check a batch, optionally using aligned scores from the fitted model."""
        urls = list(urls)
        scores = self._resolve_scores(urls, scores)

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


class DirectInferenceLBF:
    """Single-query inference over the existing fitted model and backup."""

    def __init__(self, reference):
        fitted = reference.model
        scaler = fitted.named_steps["scaler"]
        classifier = fitted.named_steps["classifier"]
        assert list(fitted.feature_names_in_) == FEATURE_NAMES
        assert list(classifier.classes_) == [0, 1]
        assert classifier.coef_.shape == (1, len(FEATURE_NAMES))
        assert scaler.with_mean and scaler.with_std

        self.feature_names = tuple(FEATURE_NAMES)
        self.mean = scaler.mean_
        self.scale = scaler.scale_
        self.coefficients = classifier.coef_[0]
        self.intercept = classifier.intercept_[0]
        self.tau = reference.tau
        self.backup = reference.backup

    def score(self, url):
        features = extract_features(url)
        values = np.fromiter(
            (features[name] for name in self.feature_names),
            dtype=np.float64, count=len(self.feature_names),
        )
        values -= self.mean
        values /= self.scale
        return expit(values @ self.coefficients + self.intercept)

    def contains(self, url):
        if self.score(url) >= self.tau:
            return True
        return self.backup is not None and self.backup.contains(url)
