"""Text normalisation for text extracted from PDFs."""

from __future__ import annotations

import re
import unicodedata

# Control, format, surrogate, private use and unassigned code points. PDF
# extraction leaves these behind and they break both tokenisers and JSON.
_DROP_CATEGORIES = {"Cc", "Cf", "Cs", "Co", "Cn"}
_WHITESPACE = re.compile(r"\s+")


def clean_text(value: object) -> str:
    if not isinstance(value, str):
        value = str(value)

    # Lone surrogates must go first, unicodedata raises on them.
    value = value.encode("utf-8", "ignore").decode("utf-8", "ignore")
    value = unicodedata.normalize("NFKC", value)
    value = "".join(c for c in value if unicodedata.category(c) not in _DROP_CATEGORIES or c in "\n\t")
    return _WHITESPACE.sub(" ", value).strip()
