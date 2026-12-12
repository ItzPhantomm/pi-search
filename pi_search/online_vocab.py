"""
online_vocab.py — Zero-disk ephemeral vocabulary retrieval via free public APIs.

Fetches semantically related English words and lexical definitions strictly in RAM
(never writes cache files to disk — ideal for Termux / mobile / low-storage environments).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import List


@dataclass
class EphemeralVocab:
    words: List[str] = field(default_factory=list)
    dictionary_defs: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    disk_bytes_used: int = 0  # Always 0


def _fetch_json(url: str, timeout: float = 2.5):
    req = urllib.request.Request(url, headers={"User-Agent": "pi-search/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def fetch_ephemeral_vocab(entity_display: str, max_words: int = 40) -> EphemeralVocab:
    """
    Query Datamuse & Free Dictionary API in memory for any English word/entity.
    Returns EphemeralVocab with 0 bytes stored on disk.
    """
    vocab = EphemeralVocab()
    seen: set[str] = set()
    clean_q = re.sub(r"[^A-Za-z0-9\s\-]", "", entity_display).strip()
    if not clean_q:
        return vocab

    # 1. Datamuse API: semantically related terms ("means like")
    dm_url = (
        "https://api.datamuse.com/words?ml="
        + urllib.parse.quote(clean_q)
        + f"&max={max_words}"
    )
    dm_data = _fetch_json(dm_url)
    if isinstance(dm_data, list) and dm_data:
        vocab.sources.append("Datamuse API (api.datamuse.com)")
        for item in dm_data:
            w = item.get("word") if isinstance(item, dict) else None
            if isinstance(w, str):
                w_low = w.strip().lower()
                if w_low and w_low not in seen and re.fullmatch(r"[a-z]{2,14}", w_low):
                    seen.add(w_low)
                    vocab.words.append(w_low)

    # 2. Free Dictionary API for single-word English lexical lookups
    if " " not in clean_q:
        dict_url = "https://api.dictionaryapi.dev/api/v2/entries/en/" + urllib.parse.quote(clean_q.lower())
        dict_data = _fetch_json(dict_url)
        if isinstance(dict_data, list) and dict_data:
            vocab.sources.append("Free Dictionary API (dictionaryapi.dev)")
            for entry in dict_data[:1]:
                for meaning in entry.get("meanings", [])[:2]:
                    for d in meaning.get("definitions", [])[:2]:
                        defn = d.get("definition")
                        if isinstance(defn, str) and defn.strip():
                            vocab.dictionary_defs.append(defn.strip())
                            for tok in re.findall(r"[a-z]{3,12}", defn.lower()):
                                if tok not in seen and len(vocab.words) < max_words + 15:
                                    seen.add(tok)
                                    vocab.words.append(tok)

    return vocab
