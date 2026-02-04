import os
import re
import time
import json
from typing import List, Set

from nltk.stem import PorterStemmer
from utils import progress_bar

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

# Put your stopwords HTML file in the same directory as this script
# (or set an absolute path here).
STOPWORDS_HTML_PATH = os.path.join(os.path.dirname(__file__), "List of Stopwords.html")

# Toggle stemming (recommended: True for better recall/robustness)
USE_STEMMING = True

# Keep only alphabetic tokens of length >= 2 (helps remove noise)
MIN_TOKEN_LEN = 2

stemmer = PorterStemmer()

# Cache stopwords so we load only once
_STOPWORDS_CACHE: Set[str] | None = None


# -------------------------------------------------------------------
# Stopwords loader (from provided HTML file)
# -------------------------------------------------------------------
def load_stopwords_from_html(html_path: str) -> Set[str]:
    """
    Loads stopwords from the provided HTML file that contains a <pre> block
    with one stopword per line.
    """
    if not os.path.exists(html_path):
        raise FileNotFoundError(
            f"Stopwords file not found at: {html_path}\n"
            f"Put 'List of Stopwords.html' next to preprocessing.py or update STOPWORDS_HTML_PATH."
        )

    with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # Extract content inside <pre>...</pre>
    match = re.search(r"<pre>(.*?)</pre>", content, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        # fallback: if file is plain text or pre not found, just strip tags and split lines
        text = re.sub(r"<[^>]+>", " ", content)
        lines = text.splitlines()
    else:
        pre_text = match.group(1)
        # Unescape minimal HTML entities if any (common)
        pre_text = pre_text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        lines = pre_text.splitlines()

    stopset = set()
    for line in lines:
        w = line.strip().lower()
        if w:
            stopset.add(w)

    return stopset


def get_stopwords() -> Set[str]:
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is None:
        _STOPWORDS_CACHE = load_stopwords_from_html(STOPWORDS_HTML_PATH)
    return _STOPWORDS_CACHE


# -------------------------------------------------------------------
# Core preprocessing
# -------------------------------------------------------------------
def strip_markup(text: str) -> str:
    """Remove HTML/XML tags (simple regex-based stripping)."""
    return re.sub(r"<[^>]+>", " ", text)


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into alphabetic tokens only (removes punctuation/numbers automatically).
    Example: "AI-based 2026!" -> ["ai", "based"]
    """
    text = text.lower()
    text = strip_markup(text)

    # Keep alphabetic sequences (optionally keep apostrophes inside words)
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    return tokens


def remove_stopwords(tokens: List[str]) -> List[str]:
    stopset = get_stopwords()
    return [t for t in tokens if t not in stopset]


def remove_short_tokens(tokens: List[str], min_len: int = MIN_TOKEN_LEN) -> List[str]:
    return [t for t in tokens if len(t) >= min_len]


def stem_tokens(tokens: List[str]) -> List[str]:
    if not USE_STEMMING:
        return tokens
    return [stemmer.stem(t) for t in tokens]


def preprocess_text(text: str) -> List[str]:
    """
    Full preprocessing pipeline required by the assignment:
    - lowercase
    - remove markup
    - tokenize (removes punctuation & numbers by design)
    - stopword removal (from provided HTML list)
    - optional stemming
    """
    if text is None:
        return []

    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = remove_short_tokens(tokens)
    tokens = stem_tokens(tokens)

    return tokens


# -------------------------------------------------------------------
# Dataset-level helpers (kept compatible with your main.py pipeline)
# -------------------------------------------------------------------
def preprocess_documents(documents):
    """
    Preprocess documents list in-place.
    Your parser currently uses fields like DOCNO, TEXT, HEAD.
    This function will handle missing fields safely.
    """
    previousId = "t"
    count = 1
    start_time = time.time()

    for doc in documents:
        # Progress display (safe if DOCNO missing)
        fileId = str(doc.get("DOCNO", "")).split(" ")[0]
        if fileId and fileId != previousId:
            progress_bar(count, len(documents))
            previousId = fileId
            count += 1

        # Preprocess known fields if present
        if "TEXT" in doc:
            doc["TEXT"] = preprocess_text(doc["TEXT"])
        if "HEAD" in doc:
            doc["HEAD"] = preprocess_text(doc["HEAD"])

        # If your dataset includes other text fields, you can add them here:
        # if "TITLE" in doc: doc["TITLE"] = preprocess_text(doc["TITLE"])

    end_time = time.time()
    print(f"\nTime taken to preprocess documents: {end_time - start_time:.2f} seconds")
    return documents


def preprocess_queries(queries):
    """
    Preprocess queries list in-place.
    Your parser currently uses fields like title/query/narrative sometimes.
    SciFact-style queries typically only have 'title' or 'text' mapped to 'title'.
    We'll handle multiple possible keys safely.
    """
    for query in queries:
        if "title" in query:
            query["title"] = preprocess_text(query["title"])
        if "query" in query:
            query["query"] = preprocess_text(query["query"])
        if "narrative" in query:
            query["narrative"] = preprocess_text(query["narrative"])
        # If your parser stores query text under another key, add it:
        if "TEXT" in query:
            query["TEXT"] = preprocess_text(query["TEXT"])
    return queries


# -------------------------------------------------------------------
# Optional: save/load preprocessed data
# -------------------------------------------------------------------
def save_preprocessed_data(data, file_path):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def load_preprocessed_data(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data
