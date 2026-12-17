"""Technical domain taxonomy and classification helpers for VerbaDiei.

Shared by both the offline catalog pipeline (`pipeline/`) and the runtime
backend (`backend/verbadiei/`) so Placement can strictly exclude specialized
jargon while Study mode lets users opt into specific technical domains.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class TechnicalDomainDef:
    """Single user-facing technical domain bucket."""

    id: str
    label: str
    description: str


TECHNICAL_DOMAINS: tuple[TechnicalDomainDef, ...] = (
    TechnicalDomainDef(
        id="biology_medicine",
        label="Biology & Medicine",
        description="Anatomy, botany, zoology, genetics, pathology, pharmacology",
    ),
    TechnicalDomainDef(
        id="physics_chemistry",
        label="Physics & Chemistry",
        description="Physics, chemistry, astronomy, units of measure, metallurgy",
    ),
    TechnicalDomainDef(
        id="mathematics",
        label="Mathematics & Statistics",
        description="Algebra, geometry, calculus, logic, probability, statistics",
    ),
    TechnicalDomainDef(
        id="computing_engineering",
        label="Computing & Engineering",
        description="Computer science, networking, electronics, mechanical & civil engineering",
    ),
    TechnicalDomainDef(
        id="earth_environment",
        label="Earth & Environment",
        description="Geology, meteorology, oceanography, agriculture, ecology",
    ),
    TechnicalDomainDef(
        id="law_government",
        label="Law & Government",
        description="Legal terminology, jurisprudence, diplomacy, administration, heraldry",
    ),
    TechnicalDomainDef(
        id="finance_business",
        label="Finance & Business",
        description="Economics, accounting, banking, commerce, insurance, markets",
    ),
    TechnicalDomainDef(
        id="linguistics_philosophy",
        label="Linguistics & Philosophy",
        description="Grammar, phonology, rhetoric, formal philosophy, theology",
    ),
    TechnicalDomainDef(
        id="arts_music",
        label="Arts, Music & Architecture",
        description="Music theory, architectural terms, typography, fine arts, textiles",
    ),
    TechnicalDomainDef(
        id="military_nautical",
        label="Military, Nautical & Aviation",
        description="Warfare, weaponry, maritime, sailing, aviation, rail",
    ),
    TechnicalDomainDef(
        id="sports_games",
        label="Sports & Games",
        description="Specialized terminology from sports, chess, card & tabletop games",
    ),
    TechnicalDomainDef(
        id="crafts_industry",
        label="Crafts & Industry",
        description="Manufacturing, carpentry, metalworking, mining, horology, brewing",
    ),
    TechnicalDomainDef(
        id="dated_historical",
        label="Dated & Historical",
        description="Dated, old-fashioned, and historical terms no longer in common modern use",
    ),
    TechnicalDomainDef(
        id="archaic_obsolete",
        label="Archaic & Obsolete",
        description="Archaic, obsolete, and antiquarian vocabulary from older literature",
    ),
    TechnicalDomainDef(
        id="slang_informal",
        label="Slang & Informal",
        description="Slang, colloquial, informal, dialectal, and vulgar expressions",
    ),
)

REGISTER_DOMAIN_IDS: frozenset[str] = frozenset(
    {"dated_historical", "archaic_obsolete", "slang_informal"}
)

_ARCHAIC_OBSOLETE_TAGS: frozenset[str] = frozenset({"archaic", "obsolete"})
_DATED_HISTORICAL_TAGS: frozenset[str] = frozenset({"dated", "historical"})
_SLANG_INFORMAL_TAGS: frozenset[str] = frozenset(
    {
        "slang",
        "informal",
        "colloquial",
        "vulgar",
        "dialectal",
        "regional",
        "offensive",
        # Sub-national / localized regional varieties (broad US/UK/AU/CA/NZ stay general)
        "yorkshire",
        "east-midlands",
        "west-country",
        "lancashire",
        "cornwall",
        "devon",
        "geordie",
        "scouse",
        "cockney",
        "ulster",
        "appalachia",
        "northern-england",
        "scottish",
        "scotland",
        "hiberno-english",
        "india",
        "indian",
        "singapore",
        "philippines",
        "hong-kong",
        "jamaica",
        "caribbean",
        "south-africa",
        "newfoundland",
    }
)

VALID_TECHNICAL_DOMAIN_IDS: frozenset[str] = frozenset(d.id for d in TECHNICAL_DOMAINS)
TECHNICAL_DOMAIN_BY_ID: dict[str, TechnicalDomainDef] = {
    d.id: d for d in TECHNICAL_DOMAINS
}

# Exact / normalized Wiktionary `topics` -> domain slug
_TOPIC_TO_DOMAIN: dict[str, str] = {
    # Biology & Medicine
    "biology": "biology_medicine",
    "medicine": "biology_medicine",
    "anatomy": "biology_medicine",
    "botany": "biology_medicine",
    "zoology": "biology_medicine",
    "genetics": "biology_medicine",
    "cytology": "biology_medicine",
    "physiology": "biology_medicine",
    "pathology": "biology_medicine",
    "pharmacology": "biology_medicine",
    "pharmacy": "biology_medicine",
    "biochemistry": "biology_medicine",
    "microbiology": "biology_medicine",
    "mycology": "biology_medicine",
    "ornithology": "biology_medicine",
    "entomology": "biology_medicine",
    "ichthyology": "biology_medicine",
    "herpetology": "biology_medicine",
    "mammalogy": "biology_medicine",
    "malacology": "biology_medicine",
    "arachnology": "biology_medicine",
    "bryology": "biology_medicine",
    "phycology": "biology_medicine",
    "virology": "biology_medicine",
    "bacteriology": "biology_medicine",
    "immunology": "biology_medicine",
    "neurology": "biology_medicine",
    "neuroscience": "biology_medicine",
    "cardiology": "biology_medicine",
    "dermatology": "biology_medicine",
    "oncology": "biology_medicine",
    "ophthalmology": "biology_medicine",
    "gynecology": "biology_medicine",
    "obstetrics": "biology_medicine",
    "hematology": "biology_medicine",
    "endocrinology": "biology_medicine",
    "embryology": "biology_medicine",
    "histology": "biology_medicine",
    "surgery": "biology_medicine",
    "dentistry": "biology_medicine",
    "veterinary": "biology_medicine",
    "veterinary-medicine": "biology_medicine",
    "psychiatry": "biology_medicine",
    "epidemiology": "biology_medicine",
    "taxonomy": "biology_medicine",
    "cladistics": "biology_medicine",
    "paleontology": "biology_medicine",
    "ecology": "biology_medicine",
    "biophysics": "biology_medicine",
    "bioinformatics": "biology_medicine",
    "toxicology": "biology_medicine",
    "parasitology": "biology_medicine",
    "life-sciences": "biology_medicine",
    "healthcare": "biology_medicine",
    "medical": "biology_medicine",
    "nutrition": "biology_medicine",
    "molecular-biology": "biology_medicine",
    "cell-biology": "biology_medicine",
    "evolutionary-biology": "biology_medicine",
    "marine-biology": "biology_medicine",
    # Physics & Chemistry
    "physics": "physics_chemistry",
    "chemistry": "physics_chemistry",
    "organic-chemistry": "physics_chemistry",
    "inorganic-chemistry": "physics_chemistry",
    "physical-chemistry": "physics_chemistry",
    "analytical-chemistry": "physics_chemistry",
    "thermodynamics": "physics_chemistry",
    "quantum-mechanics": "physics_chemistry",
    "particle-physics": "physics_chemistry",
    "nuclear-physics": "physics_chemistry",
    "electromagnetism": "physics_chemistry",
    "electricity": "physics_chemistry",
    "optics": "physics_chemistry",
    "acoustics": "physics_chemistry",
    "mechanics": "physics_chemistry",
    "fluid-dynamics": "physics_chemistry",
    "relativity": "physics_chemistry",
    "spectroscopy": "physics_chemistry",
    "astronomy": "physics_chemistry",
    "astrophysics": "physics_chemistry",
    "cosmology": "physics_chemistry",
    "mineralogy": "physics_chemistry",
    "crystallography": "physics_chemistry",
    "metallurgy": "physics_chemistry",
    "alchemy": "physics_chemistry",
    "metrology": "physics_chemistry",
    "physical-sciences": "physics_chemistry",
    "natural-sciences": "physics_chemistry",
    "sciences": "physics_chemistry",
    "science": "physics_chemistry",
    # Mathematics & Statistics
    "mathematics": "mathematics",
    "math": "mathematics",
    "algebra": "mathematics",
    "geometry": "mathematics",
    "calculus": "mathematics",
    "topology": "mathematics",
    "statistics": "mathematics",
    "probability": "mathematics",
    "arithmetic": "mathematics",
    "number-theory": "mathematics",
    "combinatorics": "mathematics",
    "set-theory": "mathematics",
    "trigonometry": "mathematics",
    "graph-theory": "mathematics",
    "category-theory": "mathematics",
    "linear-algebra": "mathematics",
    "mathematical-analysis": "mathematics",
    "logic": "mathematics",
    "formal-sciences": "mathematics",
    # Computing & Engineering
    "computing": "computing_engineering",
    "computer-science": "computing_engineering",
    "programming": "computing_engineering",
    "software": "computing_engineering",
    "software-engineering": "computing_engineering",
    "networking": "computing_engineering",
    "internet": "computing_engineering",
    "cryptography": "computing_engineering",
    "databases": "computing_engineering",
    "hardware": "computing_engineering",
    "artificial-intelligence": "computing_engineering",
    "machine-learning": "computing_engineering",
    "engineering": "computing_engineering",
    "electronics": "computing_engineering",
    "electrical-engineering": "computing_engineering",
    "mechanical-engineering": "computing_engineering",
    "civil-engineering": "computing_engineering",
    "chemical-engineering": "computing_engineering",
    "aerospace": "computing_engineering",
    "robotics": "computing_engineering",
    "telecommunications": "computing_engineering",
    "radio": "computing_engineering",
    "information-theory": "computing_engineering",
    "cybernetics": "computing_engineering",
    "technology": "computing_engineering",
    # Earth & Environment
    "geology": "earth_environment",
    "geography": "earth_environment",
    "meteorology": "earth_environment",
    "climatology": "earth_environment",
    "oceanography": "earth_environment",
    "hydrology": "earth_environment",
    "seismology": "earth_environment",
    "volcanology": "earth_environment",
    "cartography": "earth_environment",
    "petrology": "earth_environment",
    "stratigraphy": "earth_environment",
    "geomorphology": "earth_environment",
    "soil-science": "earth_environment",
    "earth-sciences": "earth_environment",
    "agriculture": "earth_environment",
    "horticulture": "earth_environment",
    "forestry": "earth_environment",
    "viticulture": "earth_environment",
    # Law & Government
    "law": "law_government",
    "legal": "law_government",
    "jurisprudence": "law_government",
    "criminology": "law_government",
    "politics": "law_government",
    "government": "law_government",
    "diplomacy": "law_government",
    "administration": "law_government",
    "parliament": "law_government",
    "elections": "law_government",
    "taxation": "law_government",
    "heraldry": "law_government",
    "feudalism": "law_government",
    "historical": "dated_historical",
    # Finance & Business
    "business": "finance_business",
    "finance": "finance_business",
    "economics": "finance_business",
    "accounting": "finance_business",
    "banking": "finance_business",
    "commerce": "finance_business",
    "trade": "finance_business",
    "marketing": "finance_business",
    "insurance": "finance_business",
    "stock-market": "finance_business",
    "real-estate": "finance_business",
    "management": "finance_business",
    "corporate": "finance_business",
    "numismatics": "finance_business",
    # Linguistics & Philosophy
    "linguistics": "linguistics_philosophy",
    "grammar": "linguistics_philosophy",
    "phonetics": "linguistics_philosophy",
    "phonology": "linguistics_philosophy",
    "morphology": "linguistics_philosophy",
    "syntax": "linguistics_philosophy",
    "semantics": "linguistics_philosophy",
    "pragmatics": "linguistics_philosophy",
    "lexicography": "linguistics_philosophy",
    "prosody": "linguistics_philosophy",
    "rhetoric": "linguistics_philosophy",
    "orthography": "linguistics_philosophy",
    "etymology": "linguistics_philosophy",
    "philosophy": "linguistics_philosophy",
    "epistemology": "linguistics_philosophy",
    "metaphysics": "linguistics_philosophy",
    "ethics": "linguistics_philosophy",
    "theology": "linguistics_philosophy",
    "religion": "linguistics_philosophy",
    "christianity": "linguistics_philosophy",
    "catholicism": "linguistics_philosophy",
    "islam": "linguistics_philosophy",
    "judaism": "linguistics_philosophy",
    "hinduism": "linguistics_philosophy",
    "buddhism": "linguistics_philosophy",
    "biblical": "linguistics_philosophy",
    "mythology": "linguistics_philosophy",
    "occult": "linguistics_philosophy",
    "astrology": "linguistics_philosophy",
    "human-sciences": "linguistics_philosophy",
    # Arts, Music & Architecture
    "music": "arts_music",
    "music-theory": "arts_music",
    "musical-instruments": "arts_music",
    "architecture": "arts_music",
    "art": "arts_music",
    "arts": "arts_music",
    "painting": "arts_music",
    "sculpture": "arts_music",
    "photography": "arts_music",
    "cinematography": "arts_music",
    "film": "arts_music",
    "theater": "arts_music",
    "theatre": "arts_music",
    "dance": "arts_music",
    "ballet": "arts_music",
    "poetry": "arts_music",
    "literature": "arts_music",
    "printing": "arts_music",
    "typography": "arts_music",
    "publishing": "arts_music",
    "textiles": "arts_music",
    "sewing": "arts_music",
    "knitting": "arts_music",
    "weaving": "arts_music",
    "ceramics": "arts_music",
    "fashion": "arts_music",
    # Military, Nautical & Aviation
    "military": "military_nautical",
    "war": "military_nautical",
    "warfare": "military_nautical",
    "weaponry": "military_nautical",
    "firearms": "military_nautical",
    "archery": "military_nautical",
    "nautical": "military_nautical",
    "maritime": "military_nautical",
    "sailing": "military_nautical",
    "shipping": "military_nautical",
    "aviation": "military_nautical",
    "aeronautics": "military_nautical",
    "rail": "military_nautical",
    "rail-transport": "military_nautical",
    "automotive": "military_nautical",
    "transport": "military_nautical",
    # Sports & Games
    "sports": "sports_games",
    "games": "sports_games",
    "ball-games": "sports_games",
    "chess": "sports_games",
    "card-games": "sports_games",
    "board-games": "sports_games",
    "video-games": "sports_games",
    "gambling": "sports_games",
    "poker": "sports_games",
    "cricket": "sports_games",
    "baseball": "sports_games",
    "football": "sports_games",
    "american-football": "sports_games",
    "basketball": "sports_games",
    "tennis": "sports_games",
    "golf": "sports_games",
    "hockey": "sports_games",
    "rugby": "sports_games",
    "martial-arts": "sports_games",
    "fencing": "sports_games",
    "boxing": "sports_games",
    "wrestling": "sports_games",
    "hunting": "sports_games",
    "fishing": "sports_games",
    "equestrian": "sports_games",
    "equestrianism": "sports_games",
    "falconry": "sports_games",
    # Crafts & Industry
    "manufacturing": "crafts_industry",
    "industry": "crafts_industry",
    "construction": "crafts_industry",
    "carpentry": "crafts_industry",
    "woodworking": "crafts_industry",
    "metalworking": "crafts_industry",
    "blacksmithing": "crafts_industry",
    "plumbing": "crafts_industry",
    "masonry": "crafts_industry",
    "mining": "crafts_industry",
    "brewing": "crafts_industry",
    "winemaking": "crafts_industry",
    "gastronomy": "crafts_industry",
    "beekeeping": "crafts_industry",
    "horology": "crafts_industry",
    "bookbinding": "crafts_industry",
    "glassblowing": "crafts_industry",
    "pottery": "crafts_industry",
}

# Substring patterns for Wiktionary `categories` (e.g. "en:SI derived units", "en:Chemical compounds")
_CATEGORY_KEYWORD_TO_DOMAIN: tuple[tuple[str, str], ...] = (
    ("si derived units", "physics_chemistry"),
    ("si base units", "physics_chemistry"),
    ("units of measure", "physics_chemistry"),
    ("units of ", "physics_chemistry"),
    ("chemical elements", "physics_chemistry"),
    ("chemical compounds", "physics_chemistry"),
    ("organic compounds", "physics_chemistry"),
    ("inorganic compounds", "physics_chemistry"),
    ("functional groups", "physics_chemistry"),
    ("subatomic particles", "physics_chemistry"),
    ("minerals", "physics_chemistry"),
    ("alloys", "physics_chemistry"),
    ("isotopes", "physics_chemistry"),
    ("proteins", "biology_medicine"),
    ("enzymes", "biology_medicine"),
    ("hormones", "biology_medicine"),
    ("amino acids", "biology_medicine"),
    ("diseases", "biology_medicine"),
    ("medical signs and symptoms", "biology_medicine"),
    ("pharmaceutical drugs", "biology_medicine"),
    ("bones", "biology_medicine"),
    ("muscles", "biology_medicine"),
    ("organs", "biology_medicine"),
    ("anatomical", "biology_medicine"),
    ("plants", "biology_medicine"),
    ("flowering plants", "biology_medicine"),
    ("fungi", "biology_medicine"),
    ("bacteria", "biology_medicine"),
    ("viruses", "biology_medicine"),
    ("insects", "biology_medicine"),
    ("birds", "biology_medicine"),
    ("fishes", "biology_medicine"),
    ("reptiles", "biology_medicine"),
    ("amphibians", "biology_medicine"),
    ("mammals", "biology_medicine"),
    ("mollusks", "biology_medicine"),
    ("crustaceans", "biology_medicine"),
    ("dinosaurs", "biology_medicine"),
    ("taxonomic", "biology_medicine"),
    ("mathematical", "mathematics"),
    ("geometric shapes", "mathematics"),
    ("polyhedra", "mathematics"),
    ("computer", "computing_engineering"),
    ("programming", "computing_engineering"),
    ("cryptography", "computing_engineering"),
    ("rocks", "earth_environment"),
    ("landforms", "earth_environment"),
    ("legal", "law_government"),
    ("heraldic", "law_government"),
    ("currencies", "finance_business"),
    ("musical instruments", "arts_music"),
    ("architectural elements", "arts_music"),
    ("weapons", "military_nautical"),
    ("watercraft", "military_nautical"),
    ("aircraft", "military_nautical"),
)

# Umbrella topics that are too broad on their own if a more specific domain matched
_UMBRELLA_TOPICS: frozenset[str] = frozenset(
    {"sciences", "science", "natural-sciences", "physical-sciences", "human-sciences"}
)


def classify_technical_domains(
    topics: Iterable[str] = (),
    categories: Iterable[str] = (),
) -> tuple[str, ...]:
    """Map raw Wiktionary topics and categories onto clean VerbaDiei domain IDs.

    Prefers specific domain matches over umbrella topics (`sciences`, `natural-sciences`)
    so e.g. a biology card tagged `(biology, natural-sciences, sciences)` maps cleanly to
    `("biology_medicine",)` rather than also dragging in `physics_chemistry`.
    """
    specific: list[str] = []
    umbrella: list[str] = []

    for raw_t in topics:
        t = raw_t.strip().lower().replace("_", "-").replace(" ", "-")
        if not t:
            continue
        dom = _TOPIC_TO_DOMAIN.get(t)
        if not dom:
            continue
        if t in _UMBRELLA_TOPICS:
            if dom not in umbrella:
                umbrella.append(dom)
        else:
            if dom not in specific:
                specific.append(dom)

    for raw_c in categories:
        c = raw_c.strip().lower()
        if not c:
            continue
        if ":" in c:
            c = c.split(":", 1)[1].strip()
        # Direct match on category name first
        c_slug = c.replace("_", "-").replace(" ", "-")
        direct = _TOPIC_TO_DOMAIN.get(c_slug)
        if direct and c_slug not in _UMBRELLA_TOPICS:
            if direct not in specific:
                specific.append(direct)
            continue
        for kw, dom in _CATEGORY_KEYWORD_TO_DOMAIN:
            if kw in c:
                if dom not in specific:
                    specific.append(dom)
                break

    chosen = specific if specific else umbrella
    # Preserve canonical TECHNICAL_DOMAINS ordering
    order = {d.id: i for i, d in enumerate(TECHNICAL_DOMAINS)}
    chosen.sort(key=lambda d_id: order.get(d_id, 999))
    return tuple(chosen)


def classify_register_domains(
    sense_tags: Iterable[Iterable[str]],
) -> tuple[str, ...]:
    """Classify card-level register/era domains when ALL senses share a register class.

    Keeps archaic/obsolete, dated/historical, and slang/informal cards in the catalog
    as opt-in categories rather than dropping them or polluting everyday general English.
    """
    tag_sets = [
        {t.strip().lower() for t in tags if isinstance(t, str) and t.strip()}
        for tags in sense_tags
    ]
    if not tag_sets:
        return ()

    domains: list[str] = []
    # Era/obsolescence buckets:
    # - All senses archaic/obsolete -> archaic_obsolete
    # - All senses dated/historical (or mix of dated/historical + archaic/obsolete) -> dated_historical
    all_archaic_obs = all(bool(ts & _ARCHAIC_OBSOLETE_TAGS) for ts in tag_sets)
    all_era = all(
        bool(ts & (_DATED_HISTORICAL_TAGS | _ARCHAIC_OBSOLETE_TAGS))
        for ts in tag_sets
    )
    if all_archaic_obs:
        domains.append("archaic_obsolete")
    elif all_era:
        domains.append("dated_historical")

    # Slang/informal bucket: all senses are slang/informal/colloquial/vulgar/dialectal
    if all(bool(ts & _SLANG_INFORMAL_TAGS) for ts in tag_sets):
        domains.append("slang_informal")

    order = {d.id: i for i, d in enumerate(TECHNICAL_DOMAINS)}
    domains.sort(key=lambda d_id: order.get(d_id, 999))
    return tuple(domains)


def merge_domains(*domain_groups: Iterable[str]) -> tuple[str, ...]:
    """Union multiple domain ID iterables preserving canonical TECHNICAL_DOMAINS order."""
    seen: set[str] = set()
    for grp in domain_groups:
        for d in grp:
            if d in VALID_TECHNICAL_DOMAIN_IDS:
                seen.add(d)
    order = {d.id: i for i, d in enumerate(TECHNICAL_DOMAINS)}
    return tuple(sorted(seen, key=lambda d_id: order.get(d_id, 999)))


def is_card_technical(
    *,
    prevalence_z: float,
    domains: Iterable[str],
    subtlex_cd: float | None = None,
    all_senses_tagged: bool = False,
) -> bool:
    """Determine whether a card should be gated behind opt-in domains.

    Register/era domains (dated_historical, archaic_obsolete, slang_informal) are
    always gated so they stay excluded from placement and opt-in during Study.
    Everyday high-prevalence subject words (`prevalence_z >= 1.5`, known by >93% of
    native speakers, e.g. 'water', 'cell', 'law') are never gated as technical jargon.
    Specialized subject cards (`prevalence_z < 1.5`) with at least one classified domain
    are flagged technical if all senses are domain-tagged, OR if their everyday dispersion
    is low (`subtlex_cd is None or subtlex_cd < 1.8`), OR if `prevalence_z < 1.0`.
    """
    dom_tuple = tuple(domains)
    if not dom_tuple:
        return False
    if any(d in REGISTER_DOMAIN_IDS for d in dom_tuple):
        return True
    if prevalence_z >= 1.5:
        return False
    if all_senses_tagged or prevalence_z < 1.0:
        return True
    return False
