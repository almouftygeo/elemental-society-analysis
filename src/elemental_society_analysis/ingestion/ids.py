import uuid

_NAMESPACE = uuid.UUID("6f1f2c1e-0a54-4b5e-9c3f-2b0f6f2e7a11")


def deterministic_id(*parts) -> str:
    """Same source record -> same ID, so repeated ingestion is ignored."""
    return str(uuid.uuid5(_NAMESPACE, "|".join(str(p) for p in parts)))
