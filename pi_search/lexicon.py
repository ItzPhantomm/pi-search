"""
General-purpose semantic concept and relation lexicon (NO Q&A pairs or fact edges).

Provides a flat 256-entry concept vocabulary (mapped bijectively to 8-bit IDs 0x00..0xFF)
and a 16-entry relation predicate vocabulary (4-bit IDs 0x0..0xF).
Crucially, this module contains ZERO factual associations between concepts; it defines
only the symbol alphabet over which pi_16 acts as an information substrate.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


RELATIONS: Tuple[str, ...] = (
    "LOCATED_IN",     # 0x0
    "CAPITAL_OF",     # 0x1
    "BORDERS",        # 0x2
    "PART_OF",        # 0x3
    "CREATED_BY",     # 0x4
    "AUTHOR_OF",      # 0x5
    "DISCOVERED_BY",  # 0x6
    "OCCURRED_IN",    # 0x7
    "HAS_PROPERTY",   # 0x8
    "MEASURED_IN",    # 0x9
    "DEFINED_AS",     # 0xA
    "COMPOSED_OF",    # 0xB
    "KNOWN_FOR",      # 0xC
    "LANGUAGE_OF",    # 0xD
    "CURRENCY_OF",    # 0xE
    "RELATED_TO",     # 0xF
)

REL_TO_ID: Dict[str, int] = {r: i for i, r in enumerate(RELATIONS)}
ID_TO_REL: Dict[int, str] = {i: r for i, r in enumerate(RELATIONS)}


# 256 general concepts spanning geography, science, literature, history, computing,
# quantities, and distractors. Stored as an unlinked symbol table (NO factual links).
CONCEPTS: Tuple[Tuple[str, str, str], ...] = (
    # (canonical_id, human_label, coarse_type)
    # 0x00 - 0x3F: Places, countries, cities, regions
    ("WashingtonDC", "Washington, D.C.", "City"),
    ("UnitedStates", "United States", "Country"),
    ("EastCoast", "East Coast", "Region"),
    ("Maryland", "Maryland", "Region"),
    ("Virginia", "Virginia", "Region"),
    ("PotomacRiver", "Potomac River", "GeographicFeature"),
    ("NorthAmerica", "North America", "Continent"),
    ("France", "France", "Country"),
    ("Paris", "Paris", "City"),
    ("Europe", "Europe", "Continent"),
    ("SeineRiver", "Seine River", "GeographicFeature"),
    ("UnitedKingdom", "United Kingdom", "Country"),
    ("London", "London", "City"),
    ("ThamesRiver", "Thames River", "GeographicFeature"),
    ("Germany", "Germany", "Country"),
    ("Berlin", "Berlin", "City"),
    ("Italy", "Italy", "Country"),
    ("Rome", "Rome", "City"),
    ("Spain", "Spain", "Country"),
    ("Madrid", "Madrid", "City"),
    ("Japan", "Japan", "Country"),
    ("Tokyo", "Tokyo", "City"),
    ("Asia", "Asia", "Continent"),
    ("China", "China", "Country"),
    ("Beijing", "Beijing", "City"),
    ("Canada", "Canada", "Country"),
    ("Ottawa", "Ottawa", "City"),
    ("Brazil", "Brazil", "Country"),
    ("Brasilia", "Brasilia", "City"),
    ("SouthAmerica", "South America", "Continent"),
    ("Australia", "Australia", "Country"),
    ("Canberra", "Canberra", "City"),
    ("India", "India", "Country"),
    ("NewDelhi", "New Delhi", "City"),
    ("Egypt", "Egypt", "Country"),
    ("Cairo", "Cairo", "City"),
    ("Africa", "Africa", "Continent"),
    ("Antarctica", "Antarctica", "Continent"),
    ("NewYorkCity", "New York City", "City"),
    ("California", "California", "Region"),
    ("Texas", "Texas", "Region"),
    ("Alaska", "Alaska", "Region"),
    ("Hawaii", "Hawaii", "Region"),
    ("PacificOcean", "Pacific Ocean", "GeographicFeature"),
    ("AtlanticOcean", "Atlantic Ocean", "GeographicFeature"),
    ("IndianOcean", "Indian Ocean", "GeographicFeature"),
    ("AmazonRiver", "Amazon River", "GeographicFeature"),
    ("NileRiver", "Nile River", "GeographicFeature"),
    ("MountEverest", "Mount Everest", "GeographicFeature"),
    ("Himalayas", "Himalayas", "Region"),
    ("Nepal", "Nepal", "Country"),
    ("EiffelTower", "Eiffel Tower", "Landmark"),
    ("ChampDeMars", "Champ de Mars", "Region"),
    ("Greece", "Greece", "Country"),
    ("Athens", "Athens", "City"),
    ("Russia", "Russia", "Country"),
    ("Moscow", "Moscow", "City"),
    ("Mexico", "Mexico", "Country"),
    ("MexicoCity", "Mexico City", "City"),
    ("SouthKorea", "South Korea", "Country"),
    ("Seoul", "Seoul", "City"),
    ("Switzerland", "Switzerland", "Country"),
    ("Bern", "Bern", "City"),
    ("Atlantis", "Atlantis", "MythicalPlace"),

    # 0x40 - 0x7F: Astronomy, physics, chemistry, biology
    ("Earth", "Earth", "Planet"),
    ("Moon", "Moon", "CelestialBody"),
    ("Mars", "Mars", "Planet"),
    ("Jupiter", "Jupiter", "Planet"),
    ("Sun", "Sun", "Star"),
    ("SolarSystem", "Solar System", "AstronomicalSystem"),
    ("MilkyWay", "Milky Way", "Galaxy"),
    ("Water", "Water", "Substance"),
    ("Hydrogen", "Hydrogen", "Element"),
    ("Oxygen", "Oxygen", "Element"),
    ("Carbon", "Carbon", "Element"),
    ("Gold", "Gold", "Element"),
    ("Iron", "Iron", "Element"),
    ("Helium", "Helium", "Element"),
    ("Nitrogen", "Nitrogen", "Element"),
    ("Sodium", "Sodium", "Element"),
    ("Chlorine", "Chlorine", "Element"),
    ("H2O", "H2O", "Formula"),
    ("CO2", "CO2", "Formula"),
    ("Au", "Au", "Symbol"),
    ("Fe", "Fe", "Symbol"),
    ("SpeedOfLight", "Speed of Light", "Constant"),
    ("Light", "Light", "Phenomenon"),
    ("Gravity", "Gravity", "Phenomenon"),
    ("Relativity", "Theory of Relativity", "Theory"),
    ("QuantumMechanics", "Quantum Mechanics", "Theory"),
    ("Thermodynamics", "Thermodynamics", "ScienceField"),
    ("Photosynthesis", "Photosynthesis", "Process"),
    ("Chlorophyll", "Chlorophyll", "Molecule"),
    ("Sunlight", "Sunlight", "Energy"),
    ("Plants", "Plants", "Organism"),
    ("DNA", "DNA", "Molecule"),
    ("DoubleHelix", "Double Helix", "Structure"),
    ("Cell", "Cell", "BiologicalUnit"),
    ("Sky", "Sky", "Phenomenon"),
    ("RayleighScattering", "Rayleigh Scattering", "Phenomenon"),
    ("Atmosphere", "Atmosphere", "Layer"),
    ("BlueWavelength", "short blue wavelengths", "Property"),
    ("Penicillin", "Penicillin", "Medicine"),
    ("Antibiotic", "Antibiotic", "Category"),
    ("BoilingPoint100C", "100 degrees Celsius (212 F)", "Quantity"),
    ("FreezingPoint0C", "0 degrees Celsius (32 F)", "Quantity"),
    ("Speed299792458", "299,792,458 meters per second", "Quantity"),
    ("Vacuum", "Vacuum", "Medium"),
    ("AtomicNumber79", "atomic number 79", "Quantity"),
    ("AtomicNumber8", "atomic number 8", "Quantity"),
    ("AtomicNumber1", "atomic number 1", "Quantity"),
    ("AtomicNumber6", "atomic number 6", "Quantity"),
    ("Energy", "Energy", "Concept"),
    ("Mass", "Mass", "Concept"),
    ("Momentum", "Momentum", "Concept"),
    ("Electromagnetism", "Electromagnetism", "Phenomenon"),
    ("Evolution", "Evolution", "Theory"),
    ("NaturalSelection", "Natural Selection", "Mechanism"),
    ("Neuron", "Neuron", "BiologicalUnit"),
    ("Mitochondria", "Mitochondria", "BiologicalUnit"),
    ("ATP", "ATP", "Molecule"),
    ("Acid", "Acid", "Category"),
    ("Base", "Base", "Category"),
    ("Electron", "Electron", "Particle"),
    ("Proton", "Proton", "Particle"),
    ("Neutron", "Neutron", "Particle"),
    ("Photon", "Photon", "Particle"),
    ("Pi", "Pi", "Constant"),

    # 0x80 - 0xBF: People, authors, scientists, works, computing
    ("WilliamShakespeare", "William Shakespeare", "Person"),
    ("Hamlet", "Hamlet", "Work"),
    ("Macbeth", "Macbeth", "Work"),
    ("GeorgeOrwell", "George Orwell", "Person"),
    ("NineteenEightyFour", "1984", "Work"),
    ("GuidoVanRossum", "Guido van Rossum", "Person"),
    ("Python", "Python", "ProgrammingLanguage"),
    ("TimBernersLee", "Tim Berners-Lee", "Person"),
    ("WorldWideWeb", "World Wide Web", "System"),
    ("AlbertEinstein", "Albert Einstein", "Person"),
    ("IsaacNewton", "Isaac Newton", "Person"),
    ("MarieCurie", "Marie Curie", "Person"),
    ("AlexanderFleming", "Alexander Fleming", "Person"),
    ("CharlesDarwin", "Charles Darwin", "Person"),
    ("AlanTuring", "Alan Turing", "Person"),
    ("AdaLovelace", "Ada Lovelace", "Person"),
    ("NikolaTesla", "Nikola Tesla", "Person"),
    ("GalileoGalilei", "Galileo Galilei", "Person"),
    ("Archimedes", "Archimedes", "Person"),
    ("Euclid", "Euclid", "Person"),
    ("RosalindFranklin", "Rosalind Franklin", "Person"),
    ("JamesWatson", "James Watson", "Person"),
    ("FrancisCrick", "Francis Crick", "Person"),
    ("GustaveEiffel", "Gustave Eiffel", "Person"),
    ("LeonardoDaVinci", "Leonardo da Vinci", "Person"),
    ("MonaLisa", "Mona Lisa", "Work"),
    ("Linux", "Linux", "System"),
    ("LinusTorvalds", "Linus Torvalds", "Person"),
    ("C", "C", "ProgrammingLanguage"),
    ("DennisRitchie", "Dennis Ritchie", "Person"),
    ("Rust", "Rust", "ProgrammingLanguage"),
    ("JavaScript", "JavaScript", "ProgrammingLanguage"),
    ("HTTP", "HTTP", "Protocol"),
    ("TCP", "TCP", "Protocol"),
    ("CERN", "CERN", "Organization"),
    ("NASA", "NASA", "Organization"),
    ("UnitedNations", "United Nations", "Organization"),
    ("Tragedy", "Tragedy", "Genre"),
    ("Play", "Play", "Category"),
    ("Novel", "Novel", "Category"),
    ("DystopianFiction", "Dystopian Fiction", "Genre"),
    ("ProgrammingLanguage", "Programming Language", "Category"),
    ("HighLevelLanguage", "High-level interpreted language", "Category"),
    ("OperatingSystem", "Operating System", "Category"),
    ("Kernel", "Kernel", "Category"),
    ("ComputerScience", "Computer Science", "Discipline"),
    ("Mathematics", "Mathematics", "Discipline"),
    ("Physics", "Physics", "Discipline"),
    ("Chemistry", "Chemistry", "Discipline"),
    ("Biology", "Biology", "Discipline"),
    ("Geography", "Geography", "Discipline"),
    ("History", "History", "Discipline"),
    ("Literature", "Literature", "Discipline"),
    ("Philosophy", "Philosophy", "Discipline"),
    ("Algorithm", "Algorithm", "Concept"),
    ("PrimeNumber", "Prime Number", "Concept"),
    ("IrrationalNumber", "Irrational Number", "Category"),
    ("TranscendentalNumber", "Transcendental Number", "Category"),
    ("CircleCircumferenceRatio", "Ratio of circumference to diameter", "Definition"),
    ("Approx314159", "3.14159...", "Quantity"),
    ("TuringMachine", "Turing Machine", "Concept"),
    ("Encryption", "Encryption", "Concept"),
    ("Compression", "Compression", "Concept"),
    ("HashFunction", "Hash Function", "Concept"),

    # 0xC0 - 0xFF: Dates, currencies, languages, general properties & descriptors
    ("Year1991", "1991", "Year"),
    ("Year1989", "1989", "Year"),
    ("Year1928", "1928", "Year"),
    ("Year1949", "1949", "Year"),
    ("Year1600", "c. 1600", "Year"),
    ("Year1776", "1776", "Year"),
    ("Year1790", "1790", "Year"),
    ("Year1889", "1889", "Year"),
    ("Year1905", "1905", "Year"),
    ("Year1953", "1953", "Year"),
    ("Year1969", "1969", "Year"),
    ("Year1972", "1972", "Year"),
    ("English", "English", "Language"),
    ("French", "French", "Language"),
    ("Japanese", "Japanese", "Language"),
    ("German", "German", "Language"),
    ("Italian", "Italian", "Language"),
    ("Spanish", "Spanish", "Language"),
    ("Portuguese", "Portuguese", "Language"),
    ("Mandarin", "Mandarin", "Language"),
    ("USDollar", "US Dollar", "Currency"),
    ("Euro", "Euro", "Currency"),
    ("Entrepreneur", "Entrepreneur", "Role"),
    ("Engineer", "Engineer", "Role"),
    ("Industrialist", "Industrialist", "Role"),
    ("SpaceX", "SpaceX", "Organization"),
    ("Tesla", "Tesla", "Organization"),
    ("Greeting", "Greeting", "Concept"),
    ("EnglishLanguage", "English language", "Language"),
    ("Democracy", "Democracy", "Category"),
    ("Gas", "Gas", "StateOfMatter"),
    ("Liquid", "Liquid", "StateOfMatter"),
    ("Solid", "Solid", "StateOfMatter"),
    ("Plasma", "Plasma", "StateOfMatter"),
    ("ChemicalCompound", "Chemical Compound", "Category"),
    ("PreciousMetal", "Precious Metal", "Category"),
    ("NobleGas", "Noble Gas", "Category"),
    ("RedPlanet", "Red Planet", "Descriptor"),
    ("BlueMarble", "Earth's ocean planet", "Descriptor"),
    ("NaturalSatellite", "Natural Satellite", "Category"),
    ("CapitalCity", "Capital City", "Category"),
    ("SouthAfrica", "South Africa", "Country"),
    ("MountainPeak", "Highest mountain on Earth", "Descriptor"),
    ("Height8848m", "8,848.86 meters", "Quantity"),
    ("Height330m", "330 meters", "Quantity"),
    ("Distance384400km", "384,400 km from Earth", "Quantity"),
    ("GeneticInformation", "Carries genetic instructions", "Definition"),
    ("GlucoseAndOxygen", "Glucose and Oxygen", "Product"),
    ("CarbonDioxideAndWater", "Carbon Dioxide and Water", "Reactant"),
    ("WaveParticleDuality", "Wave-particle duality", "Property"),
    ("UniversalGravitation", "Universal Gravitation", "Law"),
    ("Technology", "Technology", "Discipline"),
    ("GeneralRelativity", "General Relativity", "Theory"),
    ("InformationTheory", "Information Theory", "Discipline"),
    ("Entropy", "Entropy", "Concept"),
    ("NormalNumber", "Normal Number", "Concept"),
    ("HexadecimalBase16", "Base-16 (Hexadecimal)", "System"),
    ("ArbitraryPrecision", "Arbitrary Precision", "Concept"),
    ("Software", "Software", "Concept"),
    ("North", "North", "Direction"),
    ("South", "South", "Direction"),
    ("East", "East", "Direction"),
    ("West", "West", "Direction"),
    ("Delhi", "Delhi", "City"),
)

assert len(CONCEPTS) == 256, f"Expected 256 concepts, got {len(CONCEPTS)}"


@dataclass(frozen=True)
class ConceptEntry:
    code: int          # 0..255
    hex_id: str        # 2-hex-digit code
    canonical_id: str
    label: str
    coarse_type: str


CONCEPT_BY_ID: Dict[str, ConceptEntry] = {}
CONCEPT_BY_CODE: Dict[int, ConceptEntry] = {}
CONCEPT_BY_HEX: Dict[str, ConceptEntry] = {}

for _idx, (_cid, _label, _ctype) in enumerate(CONCEPTS):
    _entry = ConceptEntry(
        code=_idx,
        hex_id=f"{_idx:02x}",
        canonical_id=_cid,
        label=_label,
        coarse_type=_ctype,
    )
    CONCEPT_BY_ID[_cid] = _entry
    CONCEPT_BY_CODE[_idx] = _entry
    CONCEPT_BY_HEX[_entry.hex_id] = _entry


def get_concept_hex(entity_id: str) -> Tuple[str, bool]:
    """
    Return the 2-hex-digit canonical code for `entity_id`.
    If not in the 256-entry vocabulary, deterministically hashes into 0x00..0xFF
    and returns (hex_id, in_vocabulary=False).
    """
    entry = CONCEPT_BY_ID.get(entity_id)
    if entry is not None:
        return entry.hex_id, True
    digest = hashlib.blake2b(entity_id.encode("utf-8"), digest_size=1).digest()[0]
    return f"{digest:02x}", False


def encode_triple(subject_hex: str, rel_id: int, obj_hex: str) -> str:
    """
    Encode a 6-hex-digit structured triple with 1-nibble structural checksum:
        [S_hi, S_lo, Rel, O_hi, O_lo, Checksum]
    where Checksum = (S_hi ^ S_lo ^ Rel ^ O_hi ^ O_lo) & 0xF.
    """
    s0 = int(subject_hex[0], 16)
    s1 = int(subject_hex[1], 16)
    r = rel_id & 0xF
    o0 = int(obj_hex[0], 16)
    o1 = int(obj_hex[1], 16)
    chk = (s0 ^ s1 ^ r ^ o0 ^ o1) & 0xF
    return f"{s0:x}{s1:x}{r:x}{o0:x}{o1:x}{chk:x}"


def decode_triple(hex6: str) -> Optional[Tuple[ConceptEntry, str, ConceptEntry]]:
    """
    Decode a 6-hex-digit sequence if its structural checksum nibble is valid.
    Returns (subject_entry, relation_name, object_entry) or None if checksum fails.
    """
    if len(hex6) != 6:
        return None
    try:
        n = [int(c, 16) for c in hex6]
    except ValueError:
        return None
    if ((n[0] ^ n[1] ^ n[2] ^ n[3] ^ n[4]) & 0xF) != n[5]:
        return None
    subj_code = (n[0] << 4) | n[1]
    rel_name = ID_TO_REL[n[2]]
    obj_code = (n[3] << 4) | n[4]
    return CONCEPT_BY_CODE[subj_code], rel_name, CONCEPT_BY_CODE[obj_code]
