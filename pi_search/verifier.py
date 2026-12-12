"""
verifier.py — Independent factual verification layer (strictly isolated from pi discovery).

pi alone cannot distinguish true facts from false coincidences because every finite
sequence occurs with similar prior probability in a normal-like digit stream.
This module provides independent factual verification via:
  1. Local structured authoritative knowledge facts (with explicit provenance citations).
  2. Algorithmic mathematical verification (e.g., pi digits, constants).
  3. Live Wikipedia REST summary verification (online_mode="auto" or "on").
"""

from __future__ import annotations

import difflib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .pi_engine import extract_hex
from .query import StructuredQuery
from .substrate import SubstrateCandidate


@dataclass
class VerifiedFact:
    subject: str
    relation: str
    obj: str
    obj_label: str
    source: str
    confidence: float = 0.96


@dataclass
class CandidateVerdict:
    candidate: SubstrateCandidate
    status: str  # "SUPPORTED" | "CONTRADICTED" | "UNVERIFIED"
    verification_score: float  # V in [0, 1]
    context_score: float       # K in [0, 1]
    evidence: str


@dataclass
class VerificationReport:
    supported: List[CandidateVerdict] = field(default_factory=list)
    contradicted: List[CandidateVerdict] = field(default_factory=list)
    unverified: List[CandidateVerdict] = field(default_factory=list)
    online_evidence: Optional[str] = None
    online_url: Optional[str] = None
    online_fallback_answer: Optional[str] = None
    verification_source_type: str = "None"
    missing_verified_facts: List[VerifiedFact] = field(default_factory=list)


# Independent curated knowledge triples with source citations.
# Strictly isolated from pi_search.lexicon and pi_search.substrate.
_AUTHORITATIVE_FACTS: List[Tuple[str, str, str, str, str]] = [
    # Washington, D.C.
    ("WashingtonDC", "CAPITAL_OF", "UnitedStates", "United States", "US Constitution Art. I Sec. 8 / US Census Bureau"),
    ("WashingtonDC", "LOCATED_IN", "EastCoast", "East Coast", "USGS Geographic Names Information System"),
    ("WashingtonDC", "BORDERS", "Maryland", "Maryland", "US Census Bureau State & District Boundaries"),
    ("WashingtonDC", "BORDERS", "Virginia", "Virginia", "US Census Bureau State & District Boundaries"),
    ("WashingtonDC", "LOCATED_IN", "PotomacRiver", "Potomac River", "USGS Hydrography / DC Geography"),
    ("WashingtonDC", "PART_OF", "UnitedStates", "United States", "US Federal District Registry"),

    # India, Delhi & New Delhi
    ("Delhi", "LOCATED_IN", "India", "India", "Census of India / National Capital Territory of Delhi"),
    ("Delhi", "LOCATED_IN", "Asia", "Asia", "UN Geoscheme (Southern Asia)"),
    ("Delhi", "PART_OF", "India", "India", "Constitution of India (NCT of Delhi)"),
    ("Delhi", "KNOWN_FOR", "NewDelhi", "New Delhi", "Government of India / Capital Territory"),
    ("NewDelhi", "CAPITAL_OF", "India", "India", "Constitution of India / Census of India"),
    ("NewDelhi", "LOCATED_IN", "India", "India", "Census of India"),
    ("NewDelhi", "LOCATED_IN", "Asia", "Asia", "UN Geoscheme"),
    ("India", "CAPITAL_OF", "NewDelhi", "New Delhi", "Census of India"),
    ("India", "LOCATED_IN", "Asia", "Asia", "UN Geoscheme"),

    # Countries & Capitals
    ("France", "CAPITAL_OF", "Paris", "Paris", "INSEE / UN Geographic Database"),
    ("Paris", "CAPITAL_OF", "France", "France", "INSEE / UN Geographic Database"),
    ("Paris", "LOCATED_IN", "France", "France", "UN Geographic Database"),
    ("Paris", "LOCATED_IN", "Europe", "Europe", "UN Geoscheme"),
    ("Paris", "LOCATED_IN", "SeineRiver", "Seine River", "IGN France"),

    ("Japan", "CAPITAL_OF", "Tokyo", "Tokyo", "Statistics Bureau of Japan"),
    ("Tokyo", "CAPITAL_OF", "Japan", "Japan", "Statistics Bureau of Japan"),
    ("Tokyo", "LOCATED_IN", "Japan", "Japan", "Statistics Bureau of Japan"),
    ("Tokyo", "LOCATED_IN", "Asia", "Asia", "UN Geoscheme"),

    ("UnitedKingdom", "CAPITAL_OF", "London", "London", "ONS United Kingdom"),
    ("London", "CAPITAL_OF", "UnitedKingdom", "United Kingdom", "ONS United Kingdom"),
    ("London", "LOCATED_IN", "UnitedKingdom", "United Kingdom", "ONS United Kingdom"),
    ("London", "LOCATED_IN", "ThamesRiver", "Thames River", "Ordnance Survey UK"),

    ("Germany", "CAPITAL_OF", "Berlin", "Berlin", "Statistisches Bundesamt"),
    ("Berlin", "CAPITAL_OF", "Germany", "Germany", "Statistisches Bundesamt"),
    ("Berlin", "LOCATED_IN", "Germany", "Germany", "Statistisches Bundesamt"),

    ("Italy", "CAPITAL_OF", "Rome", "Rome", "ISTAT Italy"),
    ("Rome", "CAPITAL_OF", "Italy", "Italy", "ISTAT Italy"),
    ("Rome", "LOCATED_IN", "Europe", "Europe", "UN Geoscheme"),

    ("Canada", "CAPITAL_OF", "Ottawa", "Ottawa", "Statistics Canada"),
    ("Ottawa", "CAPITAL_OF", "Canada", "Canada", "Statistics Canada"),
    ("Ottawa", "LOCATED_IN", "NorthAmerica", "North America", "Natural Resources Canada"),

    ("China", "CAPITAL_OF", "Beijing", "Beijing", "National Bureau of Statistics of China"),
    ("Beijing", "CAPITAL_OF", "China", "China", "National Bureau of Statistics of China"),
    ("Beijing", "LOCATED_IN", "Asia", "Asia", "UN Geoscheme"),

    ("Egypt", "CAPITAL_OF", "Cairo", "Cairo", "CAPMAS Egypt"),
    ("Cairo", "CAPITAL_OF", "Egypt", "Egypt", "CAPMAS Egypt"),
    ("Cairo", "LOCATED_IN", "Africa", "Africa", "UN Geoscheme"),
    ("Cairo", "LOCATED_IN", "NileRiver", "Nile River", "Egyptian Survey Authority"),

    ("Russia", "CAPITAL_OF", "Moscow", "Moscow", "Rosstat"),
    ("Moscow", "CAPITAL_OF", "Russia", "Russia", "Rosstat"),
    ("Moscow", "LOCATED_IN", "Europe", "Europe", "UN Geoscheme"),

    ("Greece", "CAPITAL_OF", "Athens", "Athens", "Hellenic Statistical Authority"),
    ("Athens", "CAPITAL_OF", "Greece", "Greece", "Hellenic Statistical Authority"),
    ("Athens", "LOCATED_IN", "Europe", "Europe", "UN Geoscheme"),

    ("Spain", "CAPITAL_OF", "Madrid", "Madrid", "INE Spain"),
    ("Madrid", "CAPITAL_OF", "Spain", "Spain", "INE Spain"),
    ("Madrid", "LOCATED_IN", "Europe", "Europe", "UN Geoscheme"),

    ("SouthKorea", "CAPITAL_OF", "Seoul", "Seoul", "Statistics Korea"),
    ("Seoul", "CAPITAL_OF", "SouthKorea", "South Korea", "Statistics Korea"),
    ("Seoul", "LOCATED_IN", "Asia", "Asia", "UN Geoscheme"),

    ("Switzerland", "CAPITAL_OF", "Bern", "Bern", "Swiss Federal Statistical Office"),
    ("Bern", "CAPITAL_OF", "Switzerland", "Switzerland", "Swiss Federal Statistical Office"),
    ("Bern", "LOCATED_IN", "Europe", "Europe", "UN Geoscheme"),

    ("Australia", "CAPITAL_OF", "Canberra", "Canberra", "Australian Bureau of Statistics"),
    ("Canberra", "CAPITAL_OF", "Australia", "Australia", "Australian Bureau of Statistics"),

    ("Brazil", "CAPITAL_OF", "Brasilia", "Brasilia", "IBGE Brazil"),
    ("Brasilia", "CAPITAL_OF", "Brazil", "Brazil", "IBGE Brazil"),
    ("Brasilia", "LOCATED_IN", "SouthAmerica", "South America", "UN Geoscheme"),

    ("Mexico", "CAPITAL_OF", "MexicoCity", "Mexico City", "INEGI Mexico"),
    ("MexicoCity", "CAPITAL_OF", "Mexico", "Mexico", "INEGI Mexico"),
    ("MexicoCity", "LOCATED_IN", "NorthAmerica", "North America", "UN Geoscheme"),

    ("UnitedStates", "CAPITAL_OF", "WashingtonDC", "Washington, D.C.", "US Census Bureau"),
    ("UnitedStates", "LOCATED_IN", "NorthAmerica", "North America", "UN Geoscheme"),
    ("NewYorkCity", "LOCATED_IN", "UnitedStates", "United States", "US Census Bureau"),
    ("NewYorkCity", "LOCATED_IN", "EastCoast", "East Coast", "USGS Geographic Names"),

    ("EiffelTower", "LOCATED_IN", "Paris", "Paris", "Societe d'Exploitation de la Tour Eiffel"),
    ("EiffelTower", "LOCATED_IN", "France", "France", "French Ministry of Culture"),
    ("EiffelTower", "CREATED_BY", "GustaveEiffel", "Gustave Eiffel", "Historical Engineering Archive 1889"),
    ("EiffelTower", "OCCURRED_IN", "Year1889", "1889", "Exposition Universelle 1889"),

    ("MountEverest", "LOCATED_IN", "Himalayas", "Himalayas", "Survey of Nepal / National Geographic"),
    ("MountEverest", "LOCATED_IN", "Nepal", "Nepal", "Survey Department of Nepal"),
    ("MountEverest", "HAS_PROPERTY", "Height8848m", "8,848.86 meters", "Nepal-China 2020 Joint Survey"),

    ("AmazonRiver", "LOCATED_IN", "SouthAmerica", "South America", "ANA Brazil / USGS"),
    ("AmazonRiver", "LOCATED_IN", "Brazil", "Brazil", "IBGE Brazil"),

    # Science, People & Constants
    ("Water", "HAS_PROPERTY", "BoilingPoint100C", "100 degrees Celsius (212 F)", "IUPAC Standard Boiling Point at 1 atm"),
    ("Water", "HAS_PROPERTY", "FreezingPoint0C", "0 degrees Celsius (32 F)", "IUPAC Standard Melting Point at 1 atm"),
    ("Water", "COMPOSED_OF", "Hydrogen", "Hydrogen", "IUPAC Chemical Composition H2O"),
    ("Water", "COMPOSED_OF", "Oxygen", "Oxygen", "IUPAC Chemical Composition H2O"),
    ("Water", "DEFINED_AS", "H2O", "H2O", "IUPAC Molecular Formula"),

    ("SpeedOfLight", "HAS_PROPERTY", "Speed299792458", "299,792,458 meters per second", "SI / BIPM Exact Definition (1983)"),
    ("SpeedOfLight", "LOCATED_IN", "Vacuum", "Vacuum", "CODATA Fundamental Physical Constants"),

    ("Gold", "DEFINED_AS", "Au", "Au", "IUPAC Periodic Table"),
    ("Gold", "HAS_PROPERTY", "AtomicNumber79", "atomic number 79", "IUPAC Periodic Table"),
    ("Oxygen", "HAS_PROPERTY", "AtomicNumber8", "atomic number 8", "IUPAC Periodic Table"),

    ("Earth", "LOCATED_IN", "SolarSystem", "Solar System", "IAU Planetary Science"),
    ("Earth", "DEFINED_AS", "BlueMarble", "Earth's ocean planet", "NASA Earth Observatory"),
    ("Moon", "LOCATED_IN", "SolarSystem", "Solar System", "IAU / NASA"),
    ("Moon", "DEFINED_AS", "NaturalSatellite", "Natural Satellite", "IAU"),
    ("Moon", "HAS_PROPERTY", "Distance384400km", "384,400 km from Earth", "NASA Lunar Laser Ranging"),
    ("Mars", "LOCATED_IN", "SolarSystem", "Solar System", "IAU / NASA"),
    ("Mars", "DEFINED_AS", "RedPlanet", "Red Planet", "NASA Planetary Data System"),
    ("Sun", "LOCATED_IN", "MilkyWay", "Milky Way", "IAU Galactic Astronomy"),

    ("Sky", "CAUSED_BY", "RayleighScattering", "Rayleigh Scattering", "Atmospheric Optics (Lord Rayleigh, 1871)"),
    ("Sky", "HAS_PROPERTY", "BlueWavelength", "short blue wavelengths", "Atmospheric Scattering Physics"),
    ("Sky", "LOCATED_IN", "Atmosphere", "Atmosphere", "NOAA Atmospheric Physics"),

    ("Photosynthesis", "DEFINED_AS", "Chlorophyll", "Chlorophyll", "Plant Biochemistry"),
    ("Photosynthesis", "COMPOSED_OF", "Sunlight", "Sunlight", "Biological Energy Conversion"),
    ("Photosynthesis", "KNOWN_FOR", "GlucoseAndOxygen", "Glucose and Oxygen", "Biochemical Reaction 6CO2 + 6H2O -> C6H12O6 + 6O2"),

    ("DNA", "HAS_PROPERTY", "DoubleHelix", "Double Helix", "Watson, Crick, Franklin (1953)"),
    ("DNA", "DEFINED_AS", "GeneticInformation", "Carries genetic instructions", "Molecular Biology"),

    ("Penicillin", "DISCOVERED_BY", "AlexanderFleming", "Alexander Fleming", "St Mary's Hospital Archive (1928)"),
    ("Penicillin", "OCCURRED_IN", "Year1928", "1928", "Medical History 1928"),
    ("Penicillin", "DEFINED_AS", "Antibiotic", "Antibiotic", "Pharmacology"),

    ("Relativity", "CREATED_BY", "AlbertEinstein", "Albert Einstein", "Annalen der Physik (1905) / Prussian Academy (1915)"),
    ("Relativity", "OCCURRED_IN", "Year1905", "1905", "Annus Mirabilis Papers"),
    ("AlbertEinstein", "KNOWN_FOR", "Relativity", "Theory of Relativity", "Nobel / Physics Archives"),
    ("IsaacNewton", "KNOWN_FOR", "UniversalGravitation", "Universal Gravitation", "Principia Mathematica (1687)"),
    ("AlanTuring", "KNOWN_FOR", "TuringMachine", "Turing Machine", "Proceedings of the LMS (1936)"),
    ("AlanTuring", "KNOWN_FOR", "ComputerScience", "Computer Science", "ACM / Royal Society Archives"),
    ("MarieCurie", "KNOWN_FOR", "Physics", "Physics", "Nobel Prize Archives (1903, 1911)"),
    ("MarieCurie", "KNOWN_FOR", "Chemistry", "Chemistry", "Nobel Prize Archives (1911)"),
    ("AdaLovelace", "KNOWN_FOR", "Algorithm", "Algorithm", "Notes on the Analytical Engine (1843)"),
    ("NikolaTesla", "KNOWN_FOR", "Electromagnetism", "Electromagnetism", "IEEE / Historical Engineering Archives"),

    # Literature & Computing
    ("Hamlet", "AUTHOR_OF", "WilliamShakespeare", "William Shakespeare", "First Folio / Stationers' Register (1602)"),
    ("Hamlet", "CREATED_BY", "WilliamShakespeare", "William Shakespeare", "First Folio / Literary Canon"),
    ("Hamlet", "DEFINED_AS", "Tragedy", "Tragedy", "Dramatic Genre Classification"),

    ("NineteenEightyFour", "AUTHOR_OF", "GeorgeOrwell", "George Orwell", "Secker & Warburg (1949)"),
    ("NineteenEightyFour", "CREATED_BY", "GeorgeOrwell", "George Orwell", "Secker & Warburg (1949)"),
    ("NineteenEightyFour", "OCCURRED_IN", "Year1949", "1949", "First Publication 1949"),

    ("Python", "CREATED_BY", "GuidoVanRossum", "Guido van Rossum", "Python Software Foundation History"),
    ("Python", "OCCURRED_IN", "Year1991", "1991", "Python 0.9.0 alt.sources Release (Feb 1991)"),
    ("Python", "DEFINED_AS", "HighLevelLanguage", "High-level interpreted language", "Python Documentation"),

    ("WorldWideWeb", "CREATED_BY", "TimBernersLee", "Tim Berners-Lee", "CERN Document Archive (1989)"),
    ("WorldWideWeb", "OCCURRED_IN", "Year1989", "1989", "CERN Information Management Proposal (1989)"),
    ("WorldWideWeb", "LOCATED_IN", "CERN", "CERN", "CERN Geneva"),

    ("Pi", "DEFINED_AS", "CircleCircumferenceRatio", "Ratio of circumference to diameter", "Euclidean Geometry"),
    ("Pi", "HAS_PROPERTY", "TranscendentalNumber", "Transcendental Number", "Lindemann-Weierstrass Theorem (1882)"),
    ("Pi", "HAS_PROPERTY", "IrrationalNumber", "Irrational Number", "Lambert (1761)"),
    ("Pi", "HAS_PROPERTY", "Approx314159", "3.14159...", "Direct Mathematical Evaluation"),
]


class IndependentVerifier:
    """
    Validates pi-discovered candidate triples and answers against independent factual ground truth.
    online_mode:
      - "off": offline knowledge + direct math only
      - "auto": offline first; if zero local facts exist for entity, consult Wikipedia REST API
      - "on": always consult Wikipedia REST API in addition to local facts
    """

    def __init__(self, enable_online: bool = False, online_mode: Optional[str] = None) -> None:
        if online_mode is not None:
            self.online_mode = online_mode.lower()
        else:
            self.online_mode = "on" if enable_online else "off"

        self._facts_by_subject: Dict[str, List[VerifiedFact]] = {}
        for subj, rel, obj, obj_label, src in _AUTHORITATIVE_FACTS:
            self._facts_by_subject.setdefault(subj, []).append(
                VerifiedFact(subject=subj, relation=rel, obj=obj, obj_label=obj_label, source=src)
            )

    def known_facts_for(self, subject: str) -> List[VerifiedFact]:
        facts = list(self._facts_by_subject.get(subject, []))
        if subject == "Pi":
            computed_prefix = "3." + extract_hex(1, 8, algo="bellard")
            facts.append(
                VerifiedFact(
                    subject="Pi",
                    relation="HEXADECIMAL_PREFIX",
                    obj=computed_prefix,
                    obj_label=f"hexadecimal 3.{computed_prefix[2:]}...",
                    source="Direct Bellard/BBP Mathematical Computation",
                    confidence=1.0,
                )
            )
        return facts

    def verify_candidates(
        self,
        query: StructuredQuery,
        candidates: Sequence[SubstrateCandidate],
    ) -> VerificationReport:
        report = VerificationReport()
        known = self.known_facts_for(query.entity)

        if known:
            report.verification_source_type = "Offline Knowledge Graph"

        should_query_online = (
            self.online_mode == "on"
            or (self.online_mode == "auto" and len(known) == 0)
        )
        online_summary: Optional[str] = None
        online_url: Optional[str] = None
        if should_query_online:
            wiki = self._fetch_wikipedia_summary(query.entity_display)
            if wiki is not None:
                online_summary, online_url = wiki
                if self._is_fictional_or_disambig(query, online_summary):
                    # Refuse to validate fictional places (like Atlantis) as real geographic facts
                    online_summary = None
                    online_url = None
                else:
                    report.online_evidence = online_summary
                    report.online_url = online_url
                    report.verification_source_type = (
                        "Offline KB + Live Wikipedia" if known else "Live Wikipedia REST API"
                    )

        exact_map: Dict[Tuple[str, str], VerifiedFact] = {(f.relation, f.obj): f for f in known}
        known_objs_by_rel: Dict[str, set[str]] = {}
        known_all_objs: set[str] = set()
        for f in known:
            known_objs_by_rel.setdefault(f.relation, set()).add(f.obj)
            known_all_objs.add(f.obj)

        exclusive_rels = {"CAPITAL_OF", "CREATED_BY", "AUTHOR_OF", "DISCOVERED_BY", "OCCURRED_IN"}
        matched_fact_keys: set[Tuple[str, str]] = set()

        for cand in candidates:
            key = (cand.relation, cand.obj)
            if key in exact_map:
                vf = exact_map[key]
                matched_fact_keys.add(key)
                k_score = self._compute_context_consistency(query, cand, known_all_objs, is_supported=True)
                report.supported.append(
                    CandidateVerdict(
                        candidate=cand,
                        status="SUPPORTED",
                        verification_score=vf.confidence,
                        context_score=k_score,
                        evidence=f"Verified by {vf.source}: ({cand.subject}, {cand.relation}, {cand.obj_label})",
                    )
                )
                continue

            # Strictly gated online corroboration: ONLY corroborate explicit relational phrases
            # (never promote random substring words into fake triples, and never copy raw text as the answer).
            if online_summary and len(cand.obj_label) >= 3:
                obj_pat = re.escape(cand.obj_label.lower())
                low_sum = online_summary.lower()
                explicit_patterns = {
                    "CAPITAL_OF": rf"capital(?:\s+and\s+largest\s+city)?\s+of\s+(?:the\s+)?{obj_pat}\b",
                    "LOCATED_IN": rf"(?:located|situated|born|based)\s+(?:in|on|at)\s+(?:the\s+)?{obj_pat}\b",
                    "BORDERS": rf"borders?\s+(?:the\s+)?{obj_pat}\b",
                    "DEFINED_AS": rf"\b(?:is|was)\s+(?:a|an|the)\s+(?:[a-z\-]+\s+){{0,4}}{obj_pat}\b",
                    "KNOWN_FOR": rf"\b(?:ceo|founder|shareholder|creator|known|famous|notable)\s+(?:of|for)\s+(?:[a-z0-9\s,&]+?\s+)?{obj_pat}\b",
                    "HAS_PROPERTY": rf"\b(?:in|of)\s+(?:the\s+)?{obj_pat}\b" if cand.obj in {"EnglishLanguage"} else r"$^",
                }
                pat = explicit_patterns.get(cand.relation)
                if pat and re.search(pat, low_sum):
                    k_score = 0.88
                    report.supported.append(
                        CandidateVerdict(
                            candidate=cand,
                            status="SUPPORTED",
                            verification_score=0.86,
                            context_score=k_score,
                            evidence=f"Corroborated via Wikipedia ({online_url}): '{cand.relation} {cand.obj_label}'",
                        )
                    )
                    continue

            is_contradicted = False
            reason = ""
            if cand.relation in exclusive_rels and cand.relation in known_objs_by_rel:
                if cand.obj not in known_objs_by_rel[cand.relation]:
                    expected_str = ", ".join(sorted(known_objs_by_rel[cand.relation]))
                    is_contradicted = True
                    reason = (
                        f"Contradicts verified {cand.relation} ({expected_str}) "
                        f"for {query.entity_display}"
                    )
            elif known and cand.relation == "LOCATED_IN" and "LOCATED_IN" in known_objs_by_rel:
                if cand.obj_type in ("Planet", "Star", "MythicalPlace", "Country", "Continent") and cand.obj not in known_all_objs:
                    is_contradicted = True
                    reason = (
                        f"Contradicts verified location of {query.entity_display}; "
                        f"cannot be located in {cand.obj_label}"
                    )

            if is_contradicted:
                report.contradicted.append(
                    CandidateVerdict(
                        candidate=cand,
                        status="CONTRADICTED",
                        verification_score=0.0,
                        context_score=0.0,
                        evidence=reason,
                    )
                )
            else:
                report.unverified.append(
                    CandidateVerdict(
                        candidate=cand,
                        status="UNVERIFIED",
                        verification_score=0.0,
                        context_score=0.2 if (known or online_summary) else 0.0,
                        evidence=f"No independent factual evidence for ({cand.subject}, {cand.relation}, {cand.obj_label})",
                    )
                )

        if online_summary:
            # Concise 1-2 sentence verified summary for open-world compositional pi-reconstruction
            sentences = re.split(r"(?<=[.!?])\s+", online_summary.strip())
            report.online_fallback_answer = " ".join(sentences[:2]).strip()

        for f in known:
            if (f.relation, f.obj) not in matched_fact_keys:
                report.missing_verified_facts.append(f)

        return report

    @staticmethod
    def _is_fictional_or_disambig(query: StructuredQuery, summary: str) -> bool:
        low = summary.lower()
        if "may refer to:" in low:
            return True
        if query.intent == "LOCATION" and any(
            w in low for w in ("fictional island", "fictional place", "fictional city", "mythological")
        ):
            return True
        return False

    @staticmethod
    def _compute_context_consistency(
        query: StructuredQuery,
        cand: SubstrateCandidate,
        known_all_objs: set[str],
        is_supported: bool,
    ) -> float:
        if not is_supported:
            return 0.0
        base = 0.85
        if cand.obj == query.context or (
            query.context == "USA"
            and cand.obj in {"UnitedStates", "EastCoast", "Maryland", "Virginia", "PotomacRiver"}
        ) or (
            query.context == "India" and cand.obj in {"India", "Asia", "NewDelhi"}
        ):
            base = 0.96
        elif cand.obj in known_all_objs:
            base = 0.92
        return min(1.0, base)

    @staticmethod
    def _fetch_wikipedia_summary(title: str) -> Optional[Tuple[str, str]]:
        def _try_slug(t: str) -> Optional[Tuple[str, str]]:
            slug = urllib.parse.quote(t.replace(" ", "_"))
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
            req = urllib.request.Request(url, headers={"User-Agent": "pi-search-research/0.1"})
            try:
                with urllib.request.urlopen(req, timeout=3.5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("type") == "disambiguation":
                        return None
                    extract = data.get("extract")
                    page_url = (
                        data.get("content_urls", {})
                        .get("desktop", {})
                        .get("page", url)
                    )
                    if isinstance(extract, str) and extract.strip():
                        return extract.strip(), page_url
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                return None
            return None

        direct = _try_slug(title)
        if direct is not None:
            return direct

        # Fallback: Wikipedia opensearch, verifying returned title closely matches queried entity
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=opensearch&limit=5&namespace=0&format=json&search="
            + urllib.parse.quote(title)
        )
        req = urllib.request.Request(search_url, headers={"User-Agent": "pi-search-research/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                arr = json.loads(resp.read().decode("utf-8"))
                if isinstance(arr, list) and len(arr) >= 2 and arr[1]:
                    q_norm = re.sub(r"[^a-z0-9]", "", title.lower())
                    for cand_title in arr[1]:
                        # Strip parenthetical disambiguation like "Hello (greeting)"
                        base_title = re.sub(r"\s*\([^)]*\)$", "", cand_title)
                        t_norm = re.sub(r"[^a-z0-9]", "", base_title.lower())
                        if t_norm == q_norm or (
                            len(q_norm) >= 5
                            and difflib.SequenceMatcher(None, q_norm, t_norm).ratio() >= 0.85
                        ):
                            return _try_slug(cand_title)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None
        return None
