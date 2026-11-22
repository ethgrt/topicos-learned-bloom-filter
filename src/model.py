import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_model(random_seed=42):
    """Create a logistic regression classification pipeline."""

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=random_seed
        ))
    ])

    return model


def membership_scores(model, features):
    """Return probabilities for class 1, the stored blacklist."""
    if len(features) == 0:
        return np.array([], dtype=float)

    positive_column = np.flatnonzero(model.classes_ == 1).item()
    return model.predict_proba(features)[:, positive_column]
