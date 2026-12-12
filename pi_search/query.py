"""
Natural-language question parser decomposing input text into the canonical form:
    Q = (Intent, Entity, Context, Output)

Example:
    "Where is Washington DC?" -> Q(LOCATION, "WashingtonDC", "USA", "Description")
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class StructuredQuery:
    raw_question: str
    intent: str
    entity: str              # Canonical identifier, e.g. "WashingtonDC"
    entity_display: str      # Human display form, e.g. "Washington, D.C."
    context: str             # Disambiguation / domain context, e.g. "USA"
    output: str              # Desired output shape, e.g. "Description"
    aspect: Optional[str] = None          # Optional attribute target, e.g. "boiling_point"
    keywords: List[str] = field(default_factory=list)
    expected_relations: List[str] = field(default_factory=list)

    def as_tuple_str(self) -> str:
        return f"Q=({self.intent}, {self.entity}, {self.context}, {self.output})"


# Canonical entity normalization & non-answer disambiguation context
_ENTITY_ALIASES: Dict[str, Tuple[str, str, str]] = {
    "washington dc": ("WashingtonDC", "Washington, D.C.", "USA"),
    "washington d.c": ("WashingtonDC", "Washington, D.C.", "USA"),
    "washington, d.c.": ("WashingtonDC", "Washington, D.C.", "USA"),
    "washington, dc": ("WashingtonDC", "Washington, D.C.", "USA"),
    "washington d.c.": ("WashingtonDC", "Washington, D.C.", "USA"),
    "dc": ("WashingtonDC", "Washington, D.C.", "USA"),
    "united states": ("UnitedStates", "United States", "NorthAmerica"),
    "usa": ("UnitedStates", "United States", "NorthAmerica"),
    "us": ("UnitedStates", "United States", "NorthAmerica"),
    "france": ("France", "France", "Europe"),
    "paris": ("Paris", "Paris", "Europe"),
    "japan": ("Japan", "Japan", "Asia"),
    "tokyo": ("Tokyo", "Tokyo", "Asia"),
    "united kingdom": ("UnitedKingdom", "United Kingdom", "Europe"),
    "uk": ("UnitedKingdom", "United Kingdom", "Europe"),
    "london": ("London", "London", "Europe"),
    "germany": ("Germany", "Germany", "Europe"),
    "berlin": ("Berlin", "Berlin", "Europe"),
    "italy": ("Italy", "Italy", "Europe"),
    "rome": ("Rome", "Rome", "Europe"),
    "canada": ("Canada", "Canada", "NorthAmerica"),
    "ottawa": ("Ottawa", "Ottawa", "NorthAmerica"),
    "python": ("Python", "Python", "Computing"),
    "hamlet": ("Hamlet", "Hamlet", "Literature"),
    "1984": ("NineteenEightyFour", "1984", "Literature"),
    "water": ("Water", "Water", "Chemistry"),
    "speed of light": ("SpeedOfLight", "Speed of Light", "Physics"),
    "light": ("Light", "Light", "Physics"),
    "earth": ("Earth", "Earth", "Astronomy"),
    "moon": ("Moon", "Moon", "Astronomy"),
    "mars": ("Mars", "Mars", "Astronomy"),
    "sun": ("Sun", "Sun", "Astronomy"),
    "pi": ("Pi", "Pi", "Mathematics"),
    "eiffel tower": ("EiffelTower", "Eiffel Tower", "Europe"),
    "amazon river": ("AmazonRiver", "Amazon River", "SouthAmerica"),
    "mount everest": ("MountEverest", "Mount Everest", "Asia"),
    "everest": ("MountEverest", "Mount Everest", "Asia"),
    "gold": ("Gold", "Gold", "Chemistry"),
    "oxygen": ("Oxygen", "Oxygen", "Chemistry"),
    "photosynthesis": ("Photosynthesis", "Photosynthesis", "Biology"),
    "dna": ("DNA", "DNA", "Biology"),
    "sky": ("Sky", "Sky", "Physics"),
    "maryland": ("Maryland", "Maryland", "USA"),
    "virginia": ("Virginia", "Virginia", "USA"),
    "penicillin": ("Penicillin", "Penicillin", "Medicine"),
    "relativity": ("Relativity", "Theory of Relativity", "Physics"),
    "world wide web": ("WorldWideWeb", "World Wide Web", "Computing"),
    "india": ("India", "India", "Asia"),
    "delhi": ("Delhi", "Delhi", "India"),
    "new delhi": ("NewDelhi", "New Delhi", "India"),
    "newdelhi": ("NewDelhi", "New Delhi", "India"),
    "china": ("China", "China", "Asia"),
    "beijing": ("Beijing", "Beijing", "Asia"),
    "egypt": ("Egypt", "Egypt", "Africa"),
    "cairo": ("Cairo", "Cairo", "Africa"),
    "russia": ("Russia", "Russia", "Europe"),
    "moscow": ("Moscow", "Moscow", "Europe"),
    "greece": ("Greece", "Greece", "Europe"),
    "athens": ("Athens", "Athens", "Europe"),
    "spain": ("Spain", "Spain", "Europe"),
    "madrid": ("Madrid", "Madrid", "Europe"),
    "south korea": ("SouthKorea", "South Korea", "Asia"),
    "seoul": ("Seoul", "Seoul", "Asia"),
    "switzerland": ("Switzerland", "Switzerland", "Europe"),
    "bern": ("Bern", "Bern", "Europe"),
    "australia": ("Australia", "Australia", "Oceania"),
    "canberra": ("Canberra", "Canberra", "Oceania"),
    "brazil": ("Brazil", "Brazil", "SouthAmerica"),
    "brasilia": ("Brasilia", "Brasilia", "SouthAmerica"),
    "mexico": ("Mexico", "Mexico", "NorthAmerica"),
    "mexico city": ("MexicoCity", "Mexico City", "NorthAmerica"),
    "new york": ("NewYorkCity", "New York City", "USA"),
    "new york city": ("NewYorkCity", "New York City", "USA"),
    "alan turing": ("AlanTuring", "Alan Turing", "Computing"),
    "marie curie": ("MarieCurie", "Marie Curie", "Physics"),
    "albert einstein": ("AlbertEinstein", "Albert Einstein", "Physics"),
    "isaac newton": ("IsaacNewton", "Isaac Newton", "Physics"),
    "ada lovelace": ("AdaLovelace", "Ada Lovelace", "Computing"),
    "nikola tesla": ("NikolaTesla", "Nikola Tesla", "Physics"),
    "atlantis": ("Atlantis", "Atlantis", "Mythology"),
}

_INTENT_TO_RELATIONS: Dict[str, List[str]] = {
    "LOCATION": ["LOCATED_IN", "BORDERS", "PART_OF", "CAPITAL_OF", "COUNTRY"],
    "CAPITAL": ["CAPITAL_OF", "CAPITAL_IS"],
    "CREATOR": ["CREATED_BY", "AUTHOR_OF", "DISCOVERED_BY", "INVENTED_BY"],
    "TIME": ["OCCURRED_IN", "CREATED_IN", "FOUNDED_IN"],
    "PROPERTY": ["HAS_PROPERTY", "MEASURED_IN", "COMPOSED_OF", "SYMBOL_IS"],
    "DEFINITION": ["DEFINED_AS", "IS_A", "COMPOSED_OF", "KNOWN_FOR"],
    "EXPLANATION": ["CAUSED_BY", "DEFINED_AS", "HAS_PROPERTY"],
    "RELATION": ["BORDERS", "PART_OF", "LOCATED_IN", "RELATED_TO"],
    "GENERAL": ["DEFINED_AS", "LOCATED_IN", "CAPITAL_OF", "HAS_PROPERTY"],
}

_STOPWORDS = {
    "where", "what", "who", "when", "why", "how", "which", "is", "are", "was",
    "were", "the", "a", "an", "of", "in", "on", "at", "located", "situated",
    "tell", "me", "about", "define", "explain", "does", "do", "did", "can",
    "you", "find", "describe", "its", "their",
}


class QueryParser:
    """Rule- and pattern-based parser converting natural-language questions to Q."""

    def parse(self, question: str) -> StructuredQuery:
        raw = question.strip()
        if not raw:
            raise ValueError("Question must not be empty")

        norm = re.sub(r"[?!]+$", "", raw).strip()
        low = norm.lower()

        intent, output, aspect, span, explicit_ctx = self._extract_intent_and_span(norm, low)
        entity_id, display, inferred_ctx = self._canonicalize_entity(span)
        context = explicit_ctx or inferred_ctx or self._infer_domain_context(low, intent)
        keywords = [
            w for w in re.findall(r"[a-z0-9]+", low)
            if w not in _STOPWORDS and len(w) > 1
        ]
        expected_rels = list(_INTENT_TO_RELATIONS.get(intent, _INTENT_TO_RELATIONS["GENERAL"]))

        return StructuredQuery(
            raw_question=raw,
            intent=intent,
            entity=entity_id,
            entity_display=display,
            context=context,
            output=output,
            aspect=aspect,
            keywords=keywords,
            expected_relations=expected_rels,
        )

    def _extract_intent_and_span(
        self, norm: str, low: str
    ) -> Tuple[str, str, Optional[str], str, Optional[str]]:
        explicit_ctx: Optional[str] = None
        ctx_match = re.search(r"\b(?:in|under|within)\s+(the\s+)?([A-Za-z0-9\s\-]{2,30})$", norm)
        # Only treat trailing "in X" as explicit context for non-"where is" queries
        if ctx_match and not low.startswith("where "):
            cand_ctx = ctx_match.group(2).strip()
            if cand_ctx.lower() not in {"world", "history", "general"}:
                explicit_ctx = self._to_pascal(cand_ctx)

        # 1. LOCATION
        m = re.match(
            r"^(?:where\s+(?:is|are|was|were)|in\s+what\s+(?:country|region|state|city|continent)\s+is)\s+(.+?)(?:\s+(?:located|situated|found))?$",
            low,
        )
        if m:
            span = self._slice_original(norm, m.group(1))
            return "LOCATION", "Description", "location", span, explicit_ctx

        # 2. CAPITAL
        m = re.match(
            r"^(?:what|which\s+city)\s+is\s+the\s+capital\s+(?:city\s+)?of\s+(?:the\s+)?(.+)$",
            low,
        )
        if m:
            span = self._slice_original(norm, m.group(1))
            return "CAPITAL", "EntityName", "capital", span, explicit_ctx

        # 3. CREATOR / AUTHOR / INVENTOR
        m = re.match(
            r"^who\s+(?:wrote|created|invented|discovered|composed|painted|built|founded)\s+(?:the\s+)?(.+)$",
            low,
        )
        if m:
            verb = low.split()[1]
            span = self._slice_original(norm, m.group(1))
            return "CREATOR", "Person", verb, span, explicit_ctx

        # 4. TIME
        m = re.match(
            r"^(?:when|in\s+what\s+year)\s+(?:was|were|did)\s+(.+?)(?:\s+(?:created|founded|born|built|discovered|released|established|occur|happen))?$",
            low,
        )
        if m:
            span = self._slice_original(norm, m.group(1))
            return "TIME", "Date", "date", span, explicit_ctx

        # 5. PROPERTY / QUANTITY ("what is the <prop> of <entity>?")
        m = re.match(
            r"^what\s+is\s+the\s+([a-z\s]{2,30}?)\s+of\s+(?:the\s+)?(.+)$",
            low,
        )
        if m:
            aspect_raw = m.group(1).strip().replace(" ", "_")
            span = self._slice_original(norm, m.group(2))
            if aspect_raw in {
                "boiling_point", "freezing_point", "melting_point", "atomic_number",
                "symbol", "chemical_symbol", "speed", "value", "population", "height",
                "mass", "density", "radius", "age", "currency", "language", "official_language",
            }:
                out = "NumericValue" if any(
                    k in aspect_raw for k in ("point", "number", "speed", "value", "population", "height", "mass", "age")
                ) else "EntityName"
                return "PROPERTY", out, aspect_raw, span, explicit_ctx

        # 6. HOW MANY / MUCH / FAST / TALL
        m = re.match(
            r"^how\s+(?:many|much|far|tall|high|long|old|fast|hot)\s+(?:is|are|was|does)?\s*(?:the\s+)?(.+)$",
            low,
        )
        if m:
            span = self._slice_original(norm, m.group(1))
            return "PROPERTY", "NumericValue", "quantity", span, explicit_ctx

        # 7. EXPLANATION ("why ..." / "how does ...")
        m = re.match(
            r"^(?:why|how)\s+(?:is|are|was|were|does|do|did)\s+(?:the\s+|a\s+|an\s+)?(.+)$",
            low,
        )
        if m:
            raw_phrase = m.group(1).strip()
            # Try stripping trailing predicate adjective / verb phrases ("sky blue" -> "sky")
            tokens = [t for t in raw_phrase.split() if t not in {"appear", "look", "seem", "turn", "become", "stay", "blue", "red", "green", "work", "happen"}]
            cand_span = " ".join(tokens) if tokens else raw_phrase
            span = self._slice_original(norm, cand_span)
            return "EXPLANATION", "Description", "explanation", span, explicit_ctx

        # 8. RELATION ("what borders ...")
        m = re.match(r"^(?:what|which\s+\w+)\s+borders\s+(?:the\s+)?(.+)$", low)
        if m:
            span = self._slice_original(norm, m.group(1))
            return "RELATION", "List", "borders", span, explicit_ctx

        # 9. DEFINITION ("what does X mean", "meaning of X", "what is ...", "define ...")
        m = re.match(
            r"^(?:what\s+(?:does|do)\s+(.+?)\s+mean|what\s+is\s+the\s+meaning\s+of\s+(.+?)|(?:the\s+)?meaning\s+of\s+(.+?))$",
            low,
        )
        if m:
            matched = next(g for g in m.groups() if g is not None).strip()
            matched = re.sub(r"^(?:the\s+word\s+|the\s+term\s+|a\s+|an\s+|the\s+)", "", matched).strip(" \"'")
            span = self._slice_original(norm, matched)
            return "DEFINITION", "Description", "definition", span, explicit_ctx or "Language"

        m = re.match(r"^(?:what\s+is|what\s+are|who\s+is|define|explain|describe)\s+(?:the\s+|a\s+|an\s+)?(.+)$", low)
        if m:
            span = self._slice_original(norm, m.group(1))
            return "DEFINITION", "Description", "definition", span, explicit_ctx

        # Fallback: extract non-stopword tokens
        tokens = [w for w in re.findall(r"[A-Za-z0-9\-]+", norm) if w.lower() not in _STOPWORDS]
        span = " ".join(tokens) if tokens else norm
        return "GENERAL", "Description", None, span, explicit_ctx

    @staticmethod
    def _slice_original(norm: str, lowered_span: str) -> str:
        idx = norm.lower().find(lowered_span)
        if idx >= 0:
            return norm[idx : idx + len(lowered_span)].strip(" ,.")
        return lowered_span.strip(" ,.")

    @staticmethod
    def _to_pascal(text: str) -> str:
        parts = re.findall(r"[A-Za-z0-9]+", text)
        if not parts:
            return "Unknown"
        return "".join(p[0].upper() + p[1:] if len(p) > 1 else p.upper() for p in parts)

    def _canonicalize_entity(self, span: str) -> Tuple[str, str, Optional[str]]:
        key = re.sub(r"\s+", " ", span.lower().strip(" ,."))
        if key in _ENTITY_ALIASES:
            return _ENTITY_ALIASES[key]
        # Strip trailing dots for things like "d.c."
        key_nodot = key.replace(".", "")
        if key_nodot in _ENTITY_ALIASES:
            return _ENTITY_ALIASES[key_nodot]
        if len(key) >= 5:
            close = difflib.get_close_matches(key, list(_ENTITY_ALIASES.keys()), n=1, cutoff=0.86)
            if close:
                return _ENTITY_ALIASES[close[0]]
        return self._to_pascal(span), span.strip(), None

    @staticmethod
    def _infer_domain_context(low: str, intent: str) -> str:
        if any(w in low for w in ("capital", "country", "border", "continent", "river", "ocean", "city")):
            return "Geography"
        if any(w in low for w in ("boiling", "melting", "chemical", "element", "atom", "molecule")):
            return "Chemistry"
        if any(w in low for w in ("light", "gravity", "relativity", "sky", "energy", "mass")):
            return "Physics"
        if any(w in low for w in ("wrote", "book", "novel", "play", "author")):
            return "Literature"
        if any(w in low for w in ("code", "programming", "software", "web", "computer")):
            return "Computing"
        if intent == "LOCATION":
            return "Geography"
        return "General"
