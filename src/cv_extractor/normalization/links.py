"""Classify profile URLs without discarding other links."""

from urllib.parse import urlsplit

from cv_extractor.schemas import Link, SocialLinks


def classify_links(urls: list[str]) -> SocialLinks:
    """Identify profile hosts and preserve unclassified or additional URLs."""
    profiles = SocialLinks()
    for url in dict.fromkeys(urls):
        try:
            parts = urlsplit(url if "://" in url else "//" + url)
            host = (parts.hostname or "").removeprefix("www.")
        except ValueError:
            host = ""
        if host == "linkedin.com" and not profiles.linkedin:
            profiles.linkedin = url
        elif host == "github.com" and not profiles.github:
            profiles.github = url
        else:
            profiles.other.append(Link(url=url))
    return profiles
