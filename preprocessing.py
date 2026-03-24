"""
Text Preprocessing Module
--------------------------
Cleans raw text before vectorization.
"""

import re


def clean_text(text: str) -> str:
    """
    Clean a single document:
      1. Lowercase
      2. Remove email addresses
      3. Remove URLs
      4. Remove digits
      5. Remove punctuation (keep spaces)
      6. Collapse whitespace

    Parameters
    ----------
    text : str — raw document

    Returns
    -------
    str — cleaned text
    """
    text = text.lower()
    text = re.sub(r"\S+@\S+", " ", text)                      # emails
    text = re.sub(r"http\S+|www\.\S+", " ", text)              # URLs
    text = re.sub(r"\d+", " ", text)                           # digits
    text = re.sub(r"[^\w\s]", " ", text)                       # punctuation
    text = re.sub(r"\s+", " ", text).strip()                   # extra spaces
    return text


def preprocess_corpus(texts: list) -> list:
    """
    Apply clean_text to every document in the corpus.

    Parameters
    ----------
    texts : list[str]

    Returns
    -------
    list[str] — cleaned corpus
    """
    print("🧹 Preprocessing text corpus ...")
    cleaned = [clean_text(doc) for doc in texts]
    print(f"   ✅ Cleaned {len(cleaned):,} documents\n")
    return cleaned
