"""Document reading and text normalization before the LLM."""

from rolefit_ai.ingestion.normalize import normalize_text
from rolefit_ai.ingestion.readers import load_document

__all__ = ["load_document", "normalize_text"]
