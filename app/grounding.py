"""
Checks that keep answers honest.

- Which OSHA standard numbers (29 CFR 1910.x / 1926.x) does a piece of text mention?
- Does every standard number in an answer also appear in the retrieved sources?
- Do the [file.pdf p.N] citations in an answer point at pages that were really retrieved?

These are plain functions with no model or database behind them, so they are fast and easy to test.
"""
import re

# A standard number such as 1910.135, 1926.100 or 1910.1200. The look-arounds stop "1910.1200"
# from also matching as "1910.120", and still work next to underscores in file names.
CFR_NUMBER = re.compile(r"(?<![\d.])(19(?:10|26)\.\d{1,4})(?![\d])")

# A citation in the format the prompts ask for, for example [OSHA3151.pdf p.12]
CITATION = re.compile(r"\[\s*([^\[\]]+?\.pdf)\s+p\.\s*(\d+)\s*\]", re.IGNORECASE)


def cfr_numbers(text: str) -> set[str]:
    """Return every distinct standard number mentioned in the text."""
    return set(CFR_NUMBER.findall(text or ""))


def unsupported_cfr_numbers(answer: str, source_texts: list[str]) -> list[str]:
    """Standard numbers that the answer mentions but none of the sources contain."""
    supported: set[str] = set()
    for text in source_texts:
        supported |= cfr_numbers(text)
    return sorted(cfr_numbers(answer) - supported)


def check_citations(answer: str, sources: list[dict]) -> dict:
    """
    Compare the [file p.N] citations in an answer with the pages that were retrieved.

    `sources` is a list of {"source": file name, "page": page number}.
    Returns the valid and invalid citations as "file p.N" strings.
    """
    retrieved = {(s["source"].lower(), int(s["page"])) for s in sources}
    valid, invalid = [], []
    for file_name, page in CITATION.findall(answer or ""):
        label = f"{file_name.strip()} p.{page}"
        if (file_name.strip().lower(), int(page)) in retrieved:
            valid.append(label)
        else:
            invalid.append(label)
    return {"valid": valid, "invalid": invalid}
