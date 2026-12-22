import os

DEFAULT_TYPES = "flatrate,rent,buy"
# Accepted WATCH_PROVIDER_TYPES tokens and source-type spellings (TMDB flatrate, Watchmode sub) mapped to display types.
# Other source types such as free, ads or tve are left unchanged, so filter_providers drops them.
TYPE_ALIASES = {
    "flatrate": "subscription", "subscription": "subscription", "stream": "subscription", "sub": "subscription",
    "rent": "rent", "buy": "buy",
}


def display_type(source_type):
    return TYPE_ALIASES.get(source_type, source_type)


def parse_types(value):
    """Return the enabled display types from a comma-separated WATCH_PROVIDER_TYPES value."""
    types = set()
    for token in (value or "").split(","):
        token = token.strip().lower()
        if not token:
            continue
        if token not in TYPE_ALIASES:
            raise ValueError(f"Unknown WATCH_PROVIDER_TYPES value {token!r}; use flatrate, rent and/or buy.")
        types.add(TYPE_ALIASES[token])
    return frozenset(types) or parse_types(DEFAULT_TYPES)


# Read once at startup; a missing or invalid value stops the app before any lookups run.
ENABLED_TYPES = parse_types(os.environ.get("WATCH_PROVIDER_TYPES"))


def filter_providers(services):
    """Keep providers whose availability type is enabled, labelled with its display type."""
    filtered = []
    for service in services or []:
        kind = display_type(service.get("type"))
        if kind in ENABLED_TYPES:
            filtered.append({**service, "type": kind})
    return filtered
