import pandas as pd


def load_urls(path):
    """Read processed URL strings without interpreting NA-like text."""
    return pd.read_csv(path, dtype={"URL": str}, keep_default_na=False)["URL"].tolist()
