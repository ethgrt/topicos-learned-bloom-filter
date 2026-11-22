import ipaddress
import string
from urllib.parse import urlsplit

import pandas as pd


FEATURE_NAMES = [
    "url_length",
    "domain_length",
    "path_length",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "dot_count",
    "hyphen_count",
    "slash_count",
    "subdomain_count",
    "has_ip_address",
    "has_query_params",
]


def extract_features(url):
    """Extract lexical features from a URL."""

    url = str(url)

    # Parse the URL into its components
    parsed = urlsplit(url)
    domain = parsed.hostname or ""
    path = parsed.path

    # Count digits and special characters
    digit_count = sum(char.isdigit() for char in url)

    special_char_count = sum(
        char in string.punctuation for char in url
    )

    # Check whether the hostname is an IP address
    try:
        ipaddress.ip_address(domain)
        has_ip_address = 1
    except ValueError:
        has_ip_address = 0

    # Estimate the number of subdomains
    domain_parts = domain.strip(".").split(".")
    subdomain_count = max(0, len(domain_parts) - 2)

    if has_ip_address or not domain:
        subdomain_count = 0

    # Build the feature vector
    features = {
        "url_length": len(url),
        "domain_length": len(domain),
        "path_length": len(path),
        "digit_count": digit_count,
        "digit_ratio": digit_count / max(len(url), 1),
        "special_char_count": special_char_count,
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "slash_count": url.count("/"),
        "subdomain_count": subdomain_count,
        "has_ip_address": has_ip_address,
        "has_query_params": int(bool(parsed.query)),
    }

    return features


def feature_frame(urls):
    """Extract features in the order required by the model."""
    return pd.DataFrame(
        [extract_features(url) for url in urls], columns=FEATURE_NAMES
    )
