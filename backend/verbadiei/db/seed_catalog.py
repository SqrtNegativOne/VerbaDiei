"""Deterministic dev/test catalog generator for VerbaDiei.

Populates a realistic local `catalog.sqlite` containing ~145 real English cards
spanning Ghent prevalence z-scores from -0.90 to +2.40, homographs across
multiple etymologies, secondary sense clusters with `unlock_after_card_id`,
multi-sense entries with parent/sub-glosses and example sentences, near-synonym
neighbor edges, Wiktionary topic domains, an inflection lookup table, and ~48
phonotactically plausible English pseudoword lures.

Usage:
    python -m verbadiei.db.seed_catalog data/catalog.sqlite
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from verbadiei.db.catalog_schema import init_catalog_schema


@dataclass(frozen=True)
class _SeedSense:
    gloss: str
    example: str | None = None
    parent_gloss: str | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SeedCard:
    lemma: str
    pos: str
    prevalence_z: float
    zipf: float
    ipa: str
    senses: tuple[_SeedSense, ...]
    etymology_num: int = 1
    cluster_idx: int = 1
    unlock_after_card_id: str | None = None
    topics: tuple[str, ...] = ()
    extra_inflections: tuple[str, ...] = ()

    @property
    def card_id(self) -> str:
        return f"{self.lemma}#{self.pos}#e{self.etymology_num}#c{self.cluster_idx}"


def _compute_importance(zipf: float) -> float:
    """Normalized damped frequency weight (f / f_max)^0.25 in (0, 1]."""
    val = 10.0 ** ((zipf - 7.0) * 0.25)
    return round(max(0.01, min(1.0, val)), 4)


def _regular_inflections(lemma: str, pos: str) -> set[str]:
    """Generate clean regular English inflectional forms for seed lemmatization."""
    forms: set[str] = {lemma}
    if " " in lemma or "-" in lemma:
        return forms

    if pos == "noun":
        if lemma.endswith(("s", "x", "z", "ch", "sh")):
            forms.add(lemma + "es")
        elif lemma.endswith("y") and len(lemma) > 2 and lemma[-2] not in "aeiou":
            forms.add(lemma[:-1] + "ies")
        else:
            forms.add(lemma + "s")
    elif pos == "verb":
        if lemma.endswith("e"):
            forms.add(lemma + "d")
            forms.add(lemma + "s")
            if not lemma.endswith("ee"):
                forms.add(lemma[:-1] + "ing")
            else:
                forms.add(lemma + "ing")
        elif lemma.endswith("y") and len(lemma) > 2 and lemma[-2] not in "aeiou":
            forms.add(lemma[:-1] + "ied")
            forms.add(lemma[:-1] + "ies")
            forms.add(lemma + "ing")
        else:
            forms.add(lemma + "ed")
            forms.add(lemma + "ing")
            if lemma.endswith(("s", "x", "z", "ch", "sh")):
                forms.add(lemma + "es")
            else:
                forms.add(lemma + "s")
    return forms


# ---------------------------------------------------------------------------
# Seed Word Definitions (~145 cards across z = -0.90 .. +2.40)
# ---------------------------------------------------------------------------

SEED_CARDS: tuple[_SeedCard, ...] = (
    # --- Band 1: Very common / high prevalence (z: +1.70 to +2.40) ----------
    _SeedCard(
        lemma="water",
        pos="noun",
        prevalence_z=2.40,
        zipf=6.45,
        ipa="/ˈwɔːtər/",
        senses=(
            _SeedSense(
                gloss="A clear liquid essential for most forms of life on Earth.",
                example="Cold water streamed down the granite slope after the thaw.",
            ),
            _SeedSense(
                gloss="A body of liquid such as a sea, lake, or river.",
                example="The vessel drifted across open water as the fog lifted.",
                parent_gloss="A clear liquid essential for most forms of life on Earth.",
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="house",
        pos="noun",
        prevalence_z=2.36,
        zipf=6.32,
        ipa="/haʊs/",
        senses=(
            _SeedSense(
                gloss="A building designed for human habitation.",
                example="They restored the stone house at the edge of the meadow.",
            ),
            _SeedSense(
                gloss="A legislative assembly or deliberative chamber.",
                example="The upper house debated the amendment late into the evening.",
                tags=("politics",),
            ),
        ),
    ),
    _SeedCard(
        lemma="river",
        pos="noun",
        prevalence_z=2.32,
        zipf=5.82,
        ipa="/ˈɹɪvər/",
        senses=(
            _SeedSense(
                gloss="A large natural stream of water flowing toward a sea, lake, or another river.",
                example="Barges carried timber down the wide river every autumn.",
            ),
        ),
    ),
    _SeedCard(
        lemma="garden",
        pos="noun",
        prevalence_z=2.28,
        zipf=5.55,
        ipa="/ˈɡɑːɹdən/",
        senses=(
            _SeedSense(
                gloss="A piece of ground dedicated to cultivating plants, flowers, or vegetables.",
                example="Rosemary and thyme grew thickly along the walled garden.",
            ),
        ),
    ),
    _SeedCard(
        lemma="memory",
        pos="noun",
        prevalence_z=2.24,
        zipf=5.70,
        ipa="/ˈmɛməɹi/",
        senses=(
            _SeedSense(
                gloss="The mental faculty by which past experiences and facts are retained and recalled.",
                example="She retained a vivid memory of the harbor at dawn.",
            ),
            _SeedSense(
                gloss="The storage hardware in a computer used to hold instructions and data.",
                example="The parser ran out of memory when loading the uncompressed archive.",
                tags=("computing",),
            ),
        ),
        topics=("computing",),
    ),
    _SeedCard(
        lemma="bridge",
        pos="noun",
        prevalence_z=2.20,
        zipf=5.48,
        ipa="/bɹɪdʒ/",
        senses=(
            _SeedSense(
                gloss="A structure spanning a physical obstacle such as a river or valley.",
                example="Pedestrians crossed the arched bridge as snow began to fall.",
            ),
            _SeedSense(
                gloss="Something that connects two disparate concepts, groups, or periods.",
                example="Her essay served as a bridge between classical logic and modern linguistics.",
                parent_gloss="A structure spanning a physical obstacle such as a river or valley.",
                tags=("figurative",),
            ),
        ),
    ),
    _SeedCard(
        lemma="shadow",
        pos="noun",
        prevalence_z=2.16,
        zipf=5.38,
        ipa="/ˈʃædoʊ/",
        senses=(
            _SeedSense(
                gloss="A dark area or shape cast when an opaque object blocks light.",
                example="Long shadows stretched across the courtyard before sunset.",
            ),
        ),
    ),
    _SeedCard(
        lemma="market",
        pos="noun",
        prevalence_z=2.14,
        zipf=5.95,
        ipa="/ˈmɑːɹkɪt/",
        senses=(
            _SeedSense(
                gloss="A physical or virtual venue where buyers and sellers exchange goods.",
                example="Farmers arranged crates of apples at the morning market.",
            ),
            _SeedSense(
                gloss="The aggregate commercial demand for a particular commodity or service.",
                example="New regulations reshaped the domestic bond market overnight.",
            ),
        ),
    ),
    _SeedCard(
        lemma="window",
        pos="noun",
        prevalence_z=2.12,
        zipf=5.66,
        ipa="/ˈwɪndoʊ/",
        senses=(
            _SeedSense(
                gloss="An opening in a wall fitted with glass to admit light or air.",
                example="Rain streaked the tall window facing the square.",
            ),
            _SeedSense(
                gloss="A bounded interval of time during which an opportunity exists.",
                example="Launch engineers waited for a clear weather window.",
                tags=("figurative",),
            ),
        ),
    ),
    _SeedCard(
        lemma="journey",
        pos="noun",
        prevalence_z=2.08,
        zipf=5.32,
        ipa="/ˈdʒɜːɹni/",
        senses=(
            _SeedSense(
                gloss="An act of traveling from one place to another, especially over a long distance.",
                example="The overland journey across the pass took four days.",
            ),
        ),
    ),
    _SeedCard(
        lemma="pattern",
        pos="noun",
        prevalence_z=2.04,
        zipf=5.52,
        ipa="/ˈpætəɹn/",
        senses=(
            _SeedSense(
                gloss="A repeated decorative design or recurring regular arrangement.",
                example="Frost etched a branching pattern across the iron rail.",
            ),
            _SeedSense(
                gloss="A discernible regularity in behavior, events, or data.",
                example="Analysts noticed a seasonal pattern in the migration logs.",
            ),
        ),
        topics=("computing", "science"),
    ),
    _SeedCard(
        lemma="balance",
        pos="noun",
        prevalence_z=2.01,
        zipf=5.58,
        ipa="/ˈbæləns/",
        senses=(
            _SeedSense(
                gloss="An even distribution of weight enabling something to remain upright and steady.",
                example="He kept his balance on the narrow wooden plank.",
            ),
            _SeedSense(
                gloss="A harmonious proportion between competing elements.",
                example="The editor struck a careful balance between brevity and nuance.",
            ),
        ),
    ),
    _SeedCard(
        lemma="concept",
        pos="noun",
        prevalence_z=1.96,
        zipf=5.44,
        ipa="/ˈkɒnsɛpt/",
        senses=(
            _SeedSense(
                gloss="An abstract idea or general notion formed in the mind.",
                example="The lecture introduced the concept of diminishing marginal returns.",
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="context",
        pos="noun",
        prevalence_z=1.92,
        zipf=5.49,
        ipa="/ˈkɒntɛkst/",
        senses=(
            _SeedSense(
                gloss="The circumstances or surrounding text that clarify the meaning of a statement or event.",
                example="Quoted out of context, the remark sounded far harsher than intended.",
            ),
        ),
        topics=("computing", "literature"),
    ),
    _SeedCard(
        lemma="method",
        pos="noun",
        prevalence_z=1.90,
        zipf=5.54,
        ipa="/ˈmɛθəd/",
        senses=(
            _SeedSense(
                gloss="A systematic procedure or established way of accomplishing a task.",
                example="They refined a non-invasive method for dating ancient parchment.",
            ),
        ),
        topics=("science", "computing"),
    ),
    # --- Homographs (etymology_num 1 & 2) + Secondary unlock clusters -------
    _SeedCard(
        lemma="bank",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=2.18,
        zipf=5.78,
        ipa="/bæŋk/",
        senses=(
            _SeedSense(
                gloss="The sloping ground bordering a river, stream, or lake.",
                example="Willows leaned over the muddy bank after the spring flood.",
            ),
            _SeedSense(
                gloss="A raised ridge, mound, or mass of earth, snow, or cloud.",
                example="A thick bank of fog rolled over the headland before noon.",
                parent_gloss="The sloping ground bordering a river, stream, or lake.",
            ),
        ),
    ),
    _SeedCard(
        lemma="bank",
        pos="noun",
        etymology_num=2,
        cluster_idx=1,
        prevalence_z=2.26,
        zipf=6.05,
        ipa="/bæŋk/",
        senses=(
            _SeedSense(
                gloss="A licensed financial institution that accepts deposits and makes loans.",
                example="The central bank held interest rates steady through the quarter.",
            ),
            _SeedSense(
                gloss="The building or branch where such financial services are transacted.",
                example="She stopped by the neighborhood bank before the doors closed.",
                parent_gloss="A licensed financial institution that accepts deposits and makes loans.",
            ),
        ),
    ),
    _SeedCard(
        lemma="bank",
        pos="noun",
        etymology_num=2,
        cluster_idx=2,
        prevalence_z=1.82,
        zipf=4.85,
        ipa="/bæŋk/",
        unlock_after_card_id="bank#noun#e2#c1",
        senses=(
            _SeedSense(
                gloss="A stock or reservoir of material held in reserve for future use (such as a blood bank or data bank).",
                example="Hospitals urged donors to replenish the regional blood bank.",
            ),
            _SeedSense(
                gloss="A row or array of similar switches, instruments, or storage units.",
                example="A bank of servers hummed steadily behind the glass partition.",
                tags=("computing",),
            ),
        ),
        topics=("computing",),
    ),
    _SeedCard(
        lemma="bark",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=2.10,
        zipf=4.95,
        ipa="/bɑːɹk/",
        senses=(
            _SeedSense(
                gloss="The tough protective outer sheath of the trunk and branches of a tree.",
                example="Birch bark peels away in papery horizontal strips.",
            ),
        ),
    ),
    _SeedCard(
        lemma="bark",
        pos="noun",
        etymology_num=2,
        cluster_idx=1,
        prevalence_z=2.05,
        zipf=4.80,
        ipa="/bɑːɹk/",
        senses=(
            _SeedSense(
                gloss="The sharp explosive vocal sound made by a dog, fox, or seal.",
                example="A sudden bark from the porch alerted everyone inside.",
            ),
        ),
    ),
    _SeedCard(
        lemma="scale",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.98,
        zipf=5.42,
        ipa="/skeɪl/",
        senses=(
            _SeedSense(
                gloss="A graduated range of values or ratio used for measuring or comparing magnitude.",
                example="Earthquake intensity is plotted on a logarithmic scale.",
            ),
            _SeedSense(
                gloss="An instrument for determining weight.",
                example="The apothecary placed the dried roots on a brass scale.",
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="scale",
        pos="noun",
        etymology_num=2,
        cluster_idx=1,
        prevalence_z=1.88,
        zipf=4.72,
        ipa="/skeɪl/",
        senses=(
            _SeedSense(
                gloss="Each of the small rigid overlapping plates covering the skin of a fish or reptile.",
                example="Sunlight glinted off the iridescent scales of the trout.",
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="current",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.95,
        zipf=5.20,
        ipa="/ˈkɜːɹənt/",
        senses=(
            _SeedSense(
                gloss="A body of water or air moving in a definite direction.",
                example="Swimmers avoided the narrow channel where the outward current ran strong.",
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="current",
        pos="noun",
        etymology_num=1,
        cluster_idx=2,
        prevalence_z=1.74,
        zipf=4.88,
        ipa="/ˈkɜːɹənt/",
        unlock_after_card_id="current#noun#e1#c1",
        senses=(
            _SeedSense(
                gloss="A flow of electric charge through a conductor.",
                example="A thin fuse melted as soon as the current exceeded ten amperes.",
                tags=("physics",),
            ),
            _SeedSense(
                gloss="A prevailing drift or tendency of opinion, feeling, or thought.",
                example="An undercurrent of skepticism ran through the committee's final report.",
                tags=("figurative",),
            ),
        ),
        topics=("computing", "science"),
    ),
    _SeedCard(
        lemma="charge",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.94,
        zipf=5.56,
        ipa="/tʃɑːɹdʒ/",
        senses=(
            _SeedSense(
                gloss="A price asked for goods or services; a financial fee.",
                example="Admission to the botanical conservatory is free of charge on Sundays.",
            ),
            _SeedSense(
                gloss="The quantity of stored electrical energy in a battery or particle.",
                example="Protons carry a positive elementary electric charge.",
                tags=("physics",),
            ),
        ),
    ),
    _SeedCard(
        lemma="charge",
        pos="noun",
        etymology_num=1,
        cluster_idx=2,
        prevalence_z=1.68,
        zipf=5.12,
        ipa="/tʃɑːɹdʒ/",
        unlock_after_card_id="charge#noun#e1#c1",
        senses=(
            _SeedSense(
                gloss="A formal accusation brought before a court of law.",
                example="Prosecutors dropped the conspiracy charge for lack of corroborating evidence.",
                tags=("law",),
            ),
            _SeedSense(
                gloss="A responsibility, duty, or person entrusted to one's care.",
                example="The curator took full charge of the manuscript collection.",
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="court",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=2.02,
        zipf=5.88,
        ipa="/kɔːɹt/",
        senses=(
            _SeedSense(
                gloss="A tribunal presided over by a judge or panel to adjudicate legal disputes.",
                example="The appellate court overturned the lower ruling in a unanimous opinion.",
                tags=("law",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="court",
        pos="noun",
        etymology_num=1,
        cluster_idx=2,
        prevalence_z=1.72,
        zipf=5.02,
        ipa="/kɔːɹt/",
        unlock_after_card_id="court#noun#e1#c1",
        senses=(
            _SeedSense(
                gloss="A marked rectangular area for playing a ball game such as tennis or basketball.",
                example="Players swept dew off the clay court before the match.",
            ),
            _SeedSense(
                gloss="The residence, household, and advisers of a sovereign.",
                example="Envoys arrived at the royal court bearing sealed dispatches.",
                tags=("historical",),
            ),
        ),
    ),
    _SeedCard(
        lemma="vessel",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.78,
        zipf=4.84,
        ipa="/ˈvɛsəl/",
        senses=(
            _SeedSense(
                gloss="A ship or large boat designed for navigating open water.",
                example="The research vessel anchored three miles off the volcanic island.",
            ),
            _SeedSense(
                gloss="A hollow container, especially one used to hold liquid.",
                example="Excavators uncovered a glazed clay vessel sealed with beeswax.",
            ),
        ),
    ),
    _SeedCard(
        lemma="vessel",
        pos="noun",
        etymology_num=1,
        cluster_idx=2,
        prevalence_z=1.55,
        zipf=4.50,
        ipa="/ˈvɛsəl/",
        unlock_after_card_id="vessel#noun#e1#c1",
        senses=(
            _SeedSense(
                gloss="A tubular duct or canal carrying blood or other fluid through an organism.",
                example="High blood pressure gradually stiffens the walls of small arterial vessels.",
                tags=("anatomy",),
            ),
        ),
        topics=("medicine", "science"),
    ),
    _SeedCard(
        lemma="brook",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.80,
        zipf=4.42,
        ipa="/bɹʊk/",
        senses=(
            _SeedSense(
                gloss="A small, shallow natural stream of fresh water.",
                example="Stepping stones crossed the clear brook behind the orchard.",
            ),
        ),
    ),
    _SeedCard(
        lemma="brook",
        pos="verb",
        etymology_num=2,
        cluster_idx=1,
        prevalence_z=0.42,
        zipf=3.15,
        ipa="/bɹʊk/",
        senses=(
            _SeedSense(
                gloss="To tolerate, endure, or allow (usually in negative constructions).",
                example="The chief justice would brook no interruption during closing arguments.",
                tags=("formal",),
            ),
        ),
    ),
    _SeedCard(
        lemma="flag",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=2.15,
        zipf=5.28,
        ipa="/flæɡ/",
        senses=(
            _SeedSense(
                gloss="A piece of cloth with distinctive colors or emblems used as a symbol or signal.",
                example="A scarlet flag snapped briskly atop the harbor tower.",
            ),
        ),
    ),
    _SeedCard(
        lemma="flag",
        pos="verb",
        etymology_num=2,
        cluster_idx=1,
        prevalence_z=0.72,
        zipf=3.42,
        ipa="/flæɡ/",
        senses=(
            _SeedSense(
                gloss="To become tired, weaker, or less enthusiastic.",
                example="Even after twelve hours of negotiation, her attention never flagged.",
            ),
        ),
        extra_inflections=("flagged", "flagging", "flags"),
    ),
    _SeedCard(
        lemma="quail",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.62,
        zipf=3.92,
        ipa="/kweɪl/",
        senses=(
            _SeedSense(
                gloss="A small, short-tailed ground-dwelling game bird related to the partridge.",
                example="A covey of quail darted into the dry brush beside the trail.",
            ),
        ),
    ),
    _SeedCard(
        lemma="quail",
        pos="verb",
        etymology_num=2,
        cluster_idx=1,
        prevalence_z=0.35,
        zipf=2.88,
        ipa="/kweɪl/",
        senses=(
            _SeedSense(
                gloss="To feel or show fear or apprehension; to shrink back.",
                example="Seasoned mountaineers did not quail at the sudden drop in temperature.",
            ),
        ),
    ),
    _SeedCard(
        lemma="sanction",
        pos="noun",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.42,
        zipf=4.78,
        ipa="/ˈsæŋkʃən/",
        senses=(
            _SeedSense(
                gloss="Official permission, authorization, or endorsement for an action.",
                example="The expedition proceeded only after receiving formal sanction from the academy.",
                tags=("formal",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="sanction",
        pos="noun",
        etymology_num=1,
        cluster_idx=2,
        prevalence_z=1.48,
        zipf=4.95,
        ipa="/ˈsæŋkʃən/",
        unlock_after_card_id="sanction#noun#e1#c1",
        senses=(
            _SeedSense(
                gloss="A threatened penalty or coercive measure enacted to enforce compliance with law or treaties.",
                example="Trade sanctions restricted exports of dual-use industrial components.",
                tags=("law", "politics"),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="temper",
        pos="verb",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.34,
        zipf=4.26,
        ipa="/ˈtɛmpər/",
        senses=(
            _SeedSense(
                gloss="To act as a neutralizing or moderating force; to soften.",
                example="Practical constraints tempered the committee's initial optimism.",
            ),
        ),
    ),
    _SeedCard(
        lemma="temper",
        pos="verb",
        etymology_num=1,
        cluster_idx=2,
        prevalence_z=0.95,
        zipf=3.65,
        ipa="/ˈtɛmpər/",
        unlock_after_card_id="temper#verb#e1#c1",
        senses=(
            _SeedSense(
                gloss="To improve the hardness and elasticity of metal or glass by controlled reheating and cooling.",
                example="The smith tempered the blade to prevent it from shattering under stress.",
                tags=("metallurgy",),
            ),
        ),
        topics=("science",),
    ),
    # --- Band 2: Educated everyday / intermediate-advanced (z: +0.80 to +1.65) ---
    _SeedCard(
        lemma="pragmatic",
        pos="adj",
        prevalence_z=1.52,
        zipf=4.48,
        ipa="/pɹæɡˈmætɪk/",
        senses=(
            _SeedSense(
                gloss="Dealing with things sensibly and realistically based on practical rather than theoretical considerations.",
                example="The mayor adopted a pragmatic housing plan that both factions could accept.",
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="ubiquitous",
        pos="adj",
        prevalence_z=1.36,
        zipf=4.34,
        ipa="/juːˈbɪkwɪtəs/",
        senses=(
            _SeedSense(
                gloss="Present, appearing, or found everywhere at once.",
                example="Pocket cameras have become so ubiquitous that few public events go unrecorded.",
            ),
        ),
    ),
    _SeedCard(
        lemma="ephemeral",
        pos="adj",
        prevalence_z=1.08,
        zipf=3.92,
        ipa="/ɪˈfɛməɹəl/",
        senses=(
            _SeedSense(
                gloss="Lasting for only a very brief time; transitory.",
                example="Desert wildflowers put on an ephemeral display after a rare rainstorm.",
            ),
            _SeedSense(
                gloss="Short-lived in biological terms, completing a life cycle within days or weeks.",
                example="Mayflies are classic ephemeral insects.",
                parent_gloss="Lasting for only a very brief time; transitory.",
                tags=("biology",),
            ),
        ),
    ),
    _SeedCard(
        lemma="ambiguous",
        pos="adj",
        prevalence_z=1.60,
        zipf=4.55,
        ipa="/æmˈbɪɡjuəs/",
        senses=(
            _SeedSense(
                gloss="Open to more than one interpretation; lacking a single clear meaning.",
                example="The statute contained an ambiguous clause that invited conflicting lawsuits.",
            ),
        ),
        topics=("law", "literature"),
    ),
    _SeedCard(
        lemma="eloquent",
        pos="adj",
        prevalence_z=1.56,
        zipf=4.32,
        ipa="/ˈɛləkwənt/",
        senses=(
            _SeedSense(
                gloss="Fluent, persuasive, and graceful in speaking or writing.",
                example="Her eloquent defense of public libraries moved even the skeptics.",
            ),
            _SeedSense(
                gloss="Clearly expressive or indicative of an emotion or state.",
                example="His silence was more eloquent than any prepared apology.",
                parent_gloss="Fluent, persuasive, and graceful in speaking or writing.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="candid",
        pos="adj",
        prevalence_z=1.58,
        zipf=4.38,
        ipa="/ˈkændɪd/",
        senses=(
            _SeedSense(
                gloss="Truthful, frank, and straightforward without evasion.",
                example="Investors appreciated the founder's candid postmortem of the delay.",
            ),
            _SeedSense(
                gloss="Of a photograph, taken informally without the subject posing.",
                example="The gallery featured candid street portraits from the 1960s.",
            ),
        ),
    ),
    _SeedCard(
        lemma="resilient",
        pos="adj",
        prevalence_z=1.62,
        zipf=4.68,
        ipa="/ɹɪˈzɪljənt/",
        senses=(
            _SeedSense(
                gloss="Able to withstand or recover quickly from difficult conditions.",
                example="Coastal marshes make shoreline towns far more resilient to storm surges.",
            ),
        ),
    ),
    _SeedCard(
        lemma="diligent",
        pos="adj",
        prevalence_z=1.54,
        zipf=4.22,
        ipa="/ˈdɪlɪdʒənt/",
        senses=(
            _SeedSense(
                gloss="Showing steady, careful, and conscientious effort in one's work.",
                example="Diligent archival research uncovered three previously unknown letters.",
            ),
        ),
    ),
    _SeedCard(
        lemma="nuance",
        pos="noun",
        prevalence_z=1.46,
        zipf=4.50,
        ipa="/ˈnjuːɑːns/",
        senses=(
            _SeedSense(
                gloss="A subtle distinction or fine shade of meaning, expression, or sound.",
                example="Machine translation often flattens the tonal nuance of ironic prose.",
            ),
        ),
        topics=("literature", "philosophy"),
    ),
    _SeedCard(
        lemma="catalyst",
        pos="noun",
        prevalence_z=1.44,
        zipf=4.42,
        ipa="/ˈkætəlɪst/",
        senses=(
            _SeedSense(
                gloss="A substance that accelerates a chemical reaction without being consumed by it.",
                example="Platinum serves as a catalyst in automotive exhaust converters.",
                tags=("chemistry",),
            ),
            _SeedSense(
                gloss="A person or event that precipitates significant change.",
                example="The printing press proved a catalyst for vernacular literacy.",
                tags=("figurative",),
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="paradigm",
        pos="noun",
        prevalence_z=1.38,
        zipf=4.54,
        ipa="/ˈpæɹədaɪm/",
        senses=(
            _SeedSense(
                gloss="A typical example, pattern, or overarching conceptual framework of a discipline.",
                example="Plate tectonics established a new paradigm in twentieth-century geology.",
            ),
        ),
        topics=("philosophy", "science"),
    ),
    _SeedCard(
        lemma="precedent",
        pos="noun",
        prevalence_z=1.50,
        zipf=4.74,
        ipa="/ˈpɹɛsɪdənt/",
        senses=(
            _SeedSense(
                gloss="An earlier judicial decision or event serving as a guide or authority for subsequent cases.",
                example="Counsel cited a 1928 maritime precedent to support the claim.",
                tags=("law",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="statute",
        pos="noun",
        prevalence_z=1.40,
        zipf=4.62,
        ipa="/ˈstætʃuːt/",
        senses=(
            _SeedSense(
                gloss="A written law formally enacted by a legislative body.",
                example="The municipal statute bans heavy freight trucks on residential streets.",
                tags=("law",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="verdict",
        pos="noun",
        prevalence_z=1.64,
        zipf=4.96,
        ipa="/ˈvɜːɹdɪkt/",
        senses=(
            _SeedSense(
                gloss="A formal decision rendered by a jury or judge at the conclusion of a trial.",
                example="After six hours of deliberation, the jury returned a unanimous verdict.",
                tags=("law",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="diagnosis",
        pos="noun",
        prevalence_z=1.65,
        zipf=4.98,
        ipa="/ˌdaɪəɡˈnoʊsɪs/",
        senses=(
            _SeedSense(
                gloss="The identification of the nature of an illness or problem by examining symptoms and evidence.",
                example="Early biopsy allowed an accurate diagnosis before symptoms progressed.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
        extra_inflections=("diagnoses",),
    ),
    _SeedCard(
        lemma="prognosis",
        pos="noun",
        prevalence_z=1.32,
        zipf=4.16,
        ipa="/pɹɒɡˈnoʊsɪs/",
        senses=(
            _SeedSense(
                gloss="A forecast of the likely course and outcome of a disease or situation.",
                example="With prompt physical therapy, the patient's long-term prognosis is favorable.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
        extra_inflections=("prognoses",),
    ),
    _SeedCard(
        lemma="chronic",
        pos="adj",
        prevalence_z=1.61,
        zipf=4.92,
        ipa="/ˈkɹɒnɪk/",
        senses=(
            _SeedSense(
                gloss="Persisting for a long duration or constantly recurring, especially of an illness.",
                example="Clinicians distinguish chronic inflammation from brief post-injury swelling.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="acute",
        pos="adj",
        etymology_num=1,
        cluster_idx=1,
        prevalence_z=1.48,
        zipf=4.74,
        ipa="/əˈkjuːt/",
        senses=(
            _SeedSense(
                gloss="Severe, intense, or keenly perceptive.",
                example="An acute shortage of fresh water forced rationing across the basin.",
            ),
            _SeedSense(
                gloss="Having a sharp, discerning mind or heightened sensory ability.",
                example="She displayed an acute ear for subtle harmonic shifts.",
                parent_gloss="Severe, intense, or keenly perceptive.",
            ),
        ),
    ),
    _SeedCard(
        lemma="acute",
        pos="adj",
        etymology_num=1,
        cluster_idx=2,
        prevalence_z=1.22,
        zipf=4.30,
        ipa="/əˈkjuːt/",
        unlock_after_card_id="acute#adj#e1#c1",
        senses=(
            _SeedSense(
                gloss="Of a disease or symptom, having a rapid onset and relatively short, severe course.",
                example="Emergency rooms prioritize acute chest pain immediately upon triage.",
                tags=("medicine",),
            ),
            _SeedSense(
                gloss="Of an angle, measuring strictly less than 90 degrees.",
                example="Every equilateral triangle contains three acute angles of 60 degrees.",
                tags=("geometry",),
            ),
        ),
        topics=("medicine", "science"),
    ),
    _SeedCard(
        lemma="benign",
        pos="adj",
        prevalence_z=1.35,
        zipf=4.36,
        ipa="/bɪˈnaɪn/",
        senses=(
            _SeedSense(
                gloss="Gentle, kindly, and favorable in nature or effect.",
                example="A benign autumn climate extended the grape harvest by two weeks.",
            ),
            _SeedSense(
                gloss="Of a tumor or growth, non-malignant and not invading surrounding tissue.",
                example="Pathology confirmed that the excised nodule was entirely benign.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="algorithm",
        pos="noun",
        prevalence_z=1.50,
        zipf=4.88,
        ipa="/ˈælɡəɹɪðəm/",
        senses=(
            _SeedSense(
                gloss="A finite, well-defined sequence of instructions for solving a computational problem.",
                example="The sorting algorithm runs in linearithmic time even in the worst case.",
                tags=("computing",),
            ),
        ),
        topics=("computing",),
    ),
    _SeedCard(
        lemma="latency",
        pos="noun",
        prevalence_z=1.18,
        zipf=4.24,
        ipa="/ˈleɪtənsi/",
        senses=(
            _SeedSense(
                gloss="The delay between initiating a stimulus or request and observing the resulting response.",
                example="Caching thumbnails on local disk reduced card-flip latency to a few milliseconds.",
                tags=("computing",),
            ),
        ),
        topics=("computing",),
    ),
    _SeedCard(
        lemma="heuristic",
        pos="noun",
        prevalence_z=0.84,
        zipf=3.78,
        ipa="/hjʊəˈɹɪstɪk/",
        senses=(
            _SeedSense(
                gloss="A practical rule of thumb or shortcut strategy that yields good-enough solutions quickly.",
                example="The route planner uses a geographic heuristic to prune unpromising paths.",
                tags=("computing", "psychology"),
            ),
        ),
        topics=("computing", "philosophy"),
    ),
    _SeedCard(
        lemma="metaphor",
        pos="noun",
        prevalence_z=1.58,
        zipf=4.64,
        ipa="/ˈmɛtəfɔːɹ/",
        senses=(
            _SeedSense(
                gloss="A figure of speech describing one thing in terms of another to highlight a hidden resemblance.",
                example="Calling memory a palimpsest is a rich metaphor for how recollections overwrite one another.",
                tags=("literature",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="allegory",
        pos="noun",
        prevalence_z=1.24,
        zipf=3.96,
        ipa="/ˈælɪɡəɹi/",
        senses=(
            _SeedSense(
                gloss="A narrative or artwork in which characters and events systematically symbolize abstract moral or political ideas.",
                example="Critics read the voyage as an allegory of civic decay.",
                tags=("literature",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="irony",
        pos="noun",
        prevalence_z=1.60,
        zipf=4.76,
        ipa="/ˈaɪɹəni/",
        senses=(
            _SeedSense(
                gloss="Expression of meaning through language that normally signifies the opposite, typically for subtle humor or critique.",
                example="Her dry irony was lost on readers who took the pamphlet at face value.",
            ),
            _SeedSense(
                gloss="A state of affairs or outcome starkly contrary to what was expected.",
                example="By a bitter irony, the fireproof vault suffered water damage from the sprinklers.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="satire",
        pos="noun",
        prevalence_z=1.52,
        zipf=4.52,
        ipa="/ˈsætaɪəɹ/",
        senses=(
            _SeedSense(
                gloss="The use of humor, exaggeration, or ridicule to expose institutional folly or vice.",
                example="Swift's biting satire skewered the bureaucratic obsessions of his era.",
                tags=("literature",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="empirical",
        pos="adj",
        prevalence_z=1.28,
        zipf=4.44,
        ipa="/ɪmˈpɪɹɪkəl/",
        senses=(
            _SeedSense(
                gloss="Based on, concerned with, or verifiable by direct observation or experiment rather than pure theory.",
                example="The claim rested on decades of empirical measurements across six continents.",
            ),
        ),
        topics=("science", "philosophy"),
    ),
    _SeedCard(
        lemma="hypothesis",
        pos="noun",
        prevalence_z=1.55,
        zipf=4.72,
        ipa="/haɪˈpɒθəsɪs/",
        senses=(
            _SeedSense(
                gloss="A testable supposition proposed as a starting point for further scientific investigation.",
                example="Field trials failed to confirm the initial hypothesis about soil salinity.",
                tags=("science",),
            ),
        ),
        topics=("science",),
        extra_inflections=("hypotheses",),
    ),
    _SeedCard(
        lemma="entropy",
        pos="noun",
        prevalence_z=1.16,
        zipf=4.14,
        ipa="/ˈɛntɹəpi/",
        senses=(
            _SeedSense(
                gloss="A thermodynamic quantity measuring the unavailability of thermal energy for mechanical work, associated with disorder.",
                example="In an isolated system, total entropy never decreases.",
                tags=("physics",),
            ),
            _SeedSense(
                gloss="In information theory, the average uncertainty or information content of a random variable.",
                example="Adaptive testing chooses the question that minimizes expected posterior entropy.",
                tags=("computing", "mathematics"),
            ),
        ),
        topics=("science", "computing"),
    ),
    _SeedCard(
        lemma="axiom",
        pos="noun",
        prevalence_z=1.04,
        zipf=3.84,
        ipa="/ˈæksiəm/",
        senses=(
            _SeedSense(
                gloss="A statement or proposition accepted as self-evidently true as a foundation for further reasoning.",
                example="Euclid built plane geometry from five concise axioms.",
            ),
        ),
        topics=("philosophy", "science"),
    ),
    _SeedCard(
        lemma="dialectic",
        pos="noun",
        prevalence_z=0.82,
        zipf=3.66,
        ipa="/ˌdaɪəˈlɛktɪk/",
        senses=(
            _SeedSense(
                gloss="The art of investigating truth through reasoned dialogue between opposing viewpoints.",
                example="Socratic dialectic probes hidden contradictions in everyday definitions.",
                tags=("philosophy",),
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="altruism",
        pos="noun",
        prevalence_z=1.26,
        zipf=3.98,
        ipa="/ˈæltɹuɪzəm/",
        senses=(
            _SeedSense(
                gloss="Disinterested and selfless concern for the well-being of others.",
                example="Evolutionary biologists debate how reciprocal altruism arises in social species.",
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="stochastic",
        pos="adj",
        prevalence_z=0.80,
        zipf=3.86,
        ipa="/stəˈkæstɪk/",
        senses=(
            _SeedSense(
                gloss="Having a random probability distribution that may be analyzed statistically but not predicted precisely.",
                example="Rainfall runoff was modeled as a stochastic process rather than a deterministic curve.",
                tags=("mathematics", "computing"),
            ),
        ),
        topics=("computing", "science"),
    ),
    _SeedCard(
        lemma="tacit",
        pos="adj",
        prevalence_z=1.06,
        zipf=4.02,
        ipa="/ˈtæsɪt/",
        senses=(
            _SeedSense(
                gloss="Understood or implied without being openly stated.",
                example="Their silence signaled tacit approval of the compromise.",
            ),
        ),
    ),
    _SeedCard(
        lemma="reticent",
        pos="adj",
        prevalence_z=0.92,
        zipf=3.64,
        ipa="/ˈɹɛtɪsənt/",
        senses=(
            _SeedSense(
                gloss="Disinclined to reveal one's thoughts, feelings, or details readily; reserved.",
                example="He remained reticent about his years in the diplomatic service.",
            ),
        ),
    ),
    _SeedCard(
        lemma="lucid",
        pos="adj",
        prevalence_z=1.30,
        zipf=4.12,
        ipa="/ˈluːsɪd/",
        senses=(
            _SeedSense(
                gloss="Expressed clearly and effortlessly easy to understand.",
                example="Her monograph offers a remarkably lucid guide to constitutional history.",
            ),
            _SeedSense(
                gloss="Showing full mental clarity and rational awareness.",
                example="After the fever broke, the patient was calm and lucid.",
            ),
        ),
    ),
    _SeedCard(
        lemma="placid",
        pos="adj",
        prevalence_z=1.14,
        zipf=3.74,
        ipa="/ˈplæsɪd/",
        senses=(
            _SeedSense(
                gloss="Not easily upset or excited; calm and tranquil.",
                example="At sunrise the mountain lake lay as placid as polished glass.",
            ),
        ),
    ),
    _SeedCard(
        lemma="arduous",
        pos="adj",
        prevalence_z=1.22,
        zipf=3.88,
        ipa="/ˈɑːɹdʒuəs/",
        senses=(
            _SeedSense(
                gloss="Involving sustained strenuous effort; difficult and tiring.",
                example="Restoring the flood-damaged frescoes proved an arduous five-year undertaking.",
            ),
        ),
    ),
    _SeedCard(
        lemma="frugal",
        pos="adj",
        prevalence_z=1.45,
        zipf=4.08,
        ipa="/ˈfɹuːɡəl/",
        senses=(
            _SeedSense(
                gloss="Sparing or economical with money, food, or resources.",
                example="Years of frugal habits allowed them to weather the downturn without debt.",
            ),
        ),
    ),
    _SeedCard(
        lemma="austere",
        pos="adj",
        prevalence_z=1.12,
        zipf=3.94,
        ipa="/ɔːˈstɪəɹ/",
        senses=(
            _SeedSense(
                gloss="Severe or strict in manner, attitude, or appearance; unadorned.",
                example="The monastery's austere whitewashed chapel contained only oak benches.",
            ),
        ),
    ),
    # --- Band 3: Advanced / literary / GRE-level (z: -0.10 to +0.75) --------
    _SeedCard(
        lemma="laconic",
        pos="adj",
        prevalence_z=0.58,
        zipf=3.26,
        ipa="/ləˈkɒnɪk/",
        senses=(
            _SeedSense(
                gloss="Using very few words; pithy to the point of seeming brusque.",
                example="His laconic reply—'Noted'—gave away none of his frustration.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="garrulous",
        pos="adj",
        prevalence_z=0.44,
        zipf=3.02,
        ipa="/ˈɡæɹələs/",
        senses=(
            _SeedSense(
                gloss="Excessively talkative, especially on trivial matters.",
                example="A garrulous cabdriver recounted every neighborhood feud since 1984.",
            ),
        ),
    ),
    _SeedCard(
        lemma="loquacious",
        pos="adj",
        prevalence_z=0.54,
        zipf=3.14,
        ipa="/loʊˈkweɪʃəs/",
        senses=(
            _SeedSense(
                gloss="Tending to talk a great deal; voluble.",
                example="Usually quiet during meetings, he grew surprisingly loquacious over dinner.",
            ),
        ),
    ),
    _SeedCard(
        lemma="perspicacious",
        pos="adj",
        prevalence_z=0.18,
        zipf=2.76,
        ipa="/ˌpɜːspɪˈkeɪʃəs/",
        senses=(
            _SeedSense(
                gloss="Having a ready, penetrating insight into complex matters; shrewdly discerning.",
                example="A perspicacious auditor spotted the mismatch buried in footnote nine.",
            ),
        ),
    ),
    _SeedCard(
        lemma="sagacious",
        pos="adj",
        prevalence_z=0.40,
        zipf=3.04,
        ipa="/səˈɡeɪʃəs/",
        senses=(
            _SeedSense(
                gloss="Having or showing keen mental discernment and sound practical judgment.",
                example="Her sagacious counsel prevented the board from overpaying for the subsidiary.",
            ),
        ),
    ),
    _SeedCard(
        lemma="obsequious",
        pos="adj",
        prevalence_z=0.52,
        zipf=3.20,
        ipa="/əbˈsiːkwiəs/",
        senses=(
            _SeedSense(
                gloss="Obedient or attentive to an excessive, servile, or flattering degree.",
                example="The minister distrusted obsequious aides who praised every draft without question.",
            ),
        ),
    ),
    _SeedCard(
        lemma="sycophant",
        pos="noun",
        prevalence_z=0.70,
        zipf=3.44,
        ipa="/ˈsɪkəfænt/",
        senses=(
            _SeedSense(
                gloss="A person who acts obsequiously toward someone powerful in order to gain advantage.",
                example="Surrounded by sycophants, the executive rarely heard honest criticism.",
            ),
        ),
    ),
    _SeedCard(
        lemma="iconoclast",
        pos="noun",
        prevalence_z=0.62,
        zipf=3.48,
        ipa="/aɪˈkɒnəklæst/",
        senses=(
            _SeedSense(
                gloss="A person who attacks or overturns cherished beliefs, traditions, or institutions.",
                example="As an architectural iconoclast, she rejected every ornament of the classical revival.",
            ),
        ),
    ),
    _SeedCard(
        lemma="equanimity",
        pos="noun",
        prevalence_z=0.66,
        zipf=3.46,
        ipa="/ˌiːkwəˈnɪmɪti/",
        senses=(
            _SeedSense(
                gloss="Mental calmness, composure, and evenness of temper, especially under stress.",
                example="She accepted both sudden praise and harsh setbacks with quiet equanimity.",
            ),
        ),
    ),
    _SeedCard(
        lemma="magnanimous",
        pos="adj",
        prevalence_z=0.74,
        zipf=3.50,
        ipa="/mæɡˈnænɪməs/",
        senses=(
            _SeedSense(
                gloss="Generous and forgiving, especially toward a rival or someone less powerful.",
                example="In a magnanimous gesture, the winner credited her opponent's rigorous research.",
            ),
        ),
    ),
    _SeedCard(
        lemma="parsimonious",
        pos="adj",
        prevalence_z=0.38,
        zipf=3.18,
        ipa="/ˌpɑːɹsɪˈmoʊniəs/",
        senses=(
            _SeedSense(
                gloss="Unwilling to spend money or use resources; stingily economical.",
                example="Parsimonious funding left the regional archive unable to digitize its maps.",
            ),
            _SeedSense(
                gloss="In science, favoring the simplest model with the fewest assumptions.",
                example="Statisticians prefer a parsimonious model that explains the data without overfitting.",
                tags=("science",),
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="penurious",
        pos="adj",
        prevalence_z=0.14,
        zipf=2.66,
        ipa="/pəˈnjʊəɹiəs/",
        senses=(
            _SeedSense(
                gloss="Extremely poor; poverty-stricken.",
                example="The novelist grew up in penurious circumstances on the outskirts of the port.",
            ),
            _SeedSense(
                gloss="Miserly or excessively frugal.",
                example="Even after his fortune doubled, his penurious habits never softened.",
            ),
        ),
    ),
    _SeedCard(
        lemma="recalcitrant",
        pos="adj",
        prevalence_z=0.46,
        zipf=3.24,
        ipa="/ɹɪˈkælsɪtɹənt/",
        senses=(
            _SeedSense(
                gloss="Having an obstinately uncooperative attitude toward authority or discipline.",
                example="Mediators struggled to bring the recalcitrant faction back to the bargaining table.",
            ),
        ),
    ),
    _SeedCard(
        lemma="intransigent",
        pos="adj",
        prevalence_z=0.56,
        zipf=3.42,
        ipa="/ɪnˈtɹænzɪdʒənt/",
        senses=(
            _SeedSense(
                gloss="Unwilling or refusing to change one's views or agree to a compromise.",
                example="Both delegations remained intransigent on the border timetable.",
            ),
        ),
    ),
    _SeedCard(
        lemma="obdurate",
        pos="adj",
        prevalence_z=0.22,
        zipf=2.84,
        ipa="/ˈɒbdjʊɹət/",
        senses=(
            _SeedSense(
                gloss="Stubbornly refusing to change one's opinion or course of action; hardened against persuasion.",
                example="Despite mounting petitions, the council remained obdurate in its decision.",
            ),
        ),
    ),
    _SeedCard(
        lemma="capricious",
        pos="adj",
        prevalence_z=0.68,
        zipf=3.54,
        ipa="/kəˈpɹɪʃəs/",
        senses=(
            _SeedSense(
                gloss="Given to sudden and unaccountable changes of mood, whim, or behavior.",
                example="Spring weather in the high passes is notoriously capricious.",
            ),
        ),
    ),
    _SeedCard(
        lemma="mercurial",
        pos="adj",
        prevalence_z=0.64,
        zipf=3.52,
        ipa="/mɜːɹˈkjʊəɹiəl/",
        senses=(
            _SeedSense(
                gloss="Subject to sudden, volatile changes of mood or temperament; lively and unpredictable.",
                example="The conductor's mercurial temperament kept the orchestra alert during rehearsals.",
            ),
        ),
    ),
    _SeedCard(
        lemma="quixotic",
        pos="adj",
        prevalence_z=0.60,
        zipf=3.48,
        ipa="/kwɪkˈsɒtɪk/",
        senses=(
            _SeedSense(
                gloss="Exceedingly idealistic, romantic, and impractical.",
                example="Critics dismissed the plan to revive steam ferries as a quixotic nostalgia project.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="sanguine",
        pos="adj",
        prevalence_z=0.50,
        zipf=3.36,
        ipa="/ˈsæŋɡwɪn/",
        senses=(
            _SeedSense(
                gloss="Optimistic or confident, especially in a difficult or uncertain situation.",
                example="Despite early setbacks, the engineers remained sanguine about the launch schedule.",
            ),
        ),
    ),
    _SeedCard(
        lemma="phlegmatic",
        pos="adj",
        prevalence_z=0.28,
        zipf=2.92,
        ipa="/flɛɡˈmætɪk/",
        senses=(
            _SeedSense(
                gloss="Having an unemotional, stoically calm, and stolid disposition.",
                example="Our phlegmatic guide brewed tea calmly while the squall battered the tent.",
            ),
        ),
    ),
    _SeedCard(
        lemma="torpor",
        pos="noun",
        prevalence_z=0.34,
        zipf=3.06,
        ipa="/ˈtɔːɹpər/",
        senses=(
            _SeedSense(
                gloss="A state of physical or mental inactivity; lethargy.",
                example="Midday heat settled a drowsy torpor over the harbor.",
            ),
            _SeedSense(
                gloss="A temporary physiological state of reduced metabolic rate in animals.",
                example="Hummingbirds enter nightly torpor to conserve energy in cold weather.",
                tags=("biology",),
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="lassitude",
        pos="noun",
        prevalence_z=0.24,
        zipf=2.82,
        ipa="/ˈlæsɪtjuːd/",
        senses=(
            _SeedSense(
                gloss="A state of physical or mental weariness; lack of energy.",
                example="After three consecutive overnight shifts, a heavy lassitude overtook him.",
            ),
        ),
    ),
    _SeedCard(
        lemma="enervate",
        pos="verb",
        prevalence_z=0.16,
        zipf=2.86,
        ipa="/ˈɛnəɹveɪt/",
        senses=(
            _SeedSense(
                gloss="To cause someone to feel drained of energy, vitality, or resolve.",
                example="Stifling humidity enervated the runners long before the halfway mark.",
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="exacerbate",
        pos="verb",
        prevalence_z=1.18,
        zipf=4.34,
        ipa="/ɪɡˈzæsəɹbeɪt/",
        senses=(
            _SeedSense(
                gloss="To make a problem, bad situation, or negative feeling worse.",
                example="Delayed maintenance only exacerbated the congestion along the rail corridor.",
            ),
        ),
    ),
    _SeedCard(
        lemma="ameliorate",
        pos="verb",
        prevalence_z=0.65,
        zipf=3.64,
        ipa="/əˈmiːliəɹeɪt/",
        senses=(
            _SeedSense(
                gloss="To make something unsatisfactory or painful better and more tolerable.",
                example="Targeted irrigation helped ameliorate the worst effects of the drought.",
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="assuage",
        pos="verb",
        prevalence_z=0.72,
        zipf=3.58,
        ipa="/əˈsweɪdʒ/",
        senses=(
            _SeedSense(
                gloss="To make an unpleasant feeling such as fear, guilt, or hunger less intense.",
                example="Transparent test results helped assuage residents' concerns about water quality.",
            ),
        ),
    ),
    _SeedCard(
        lemma="mollify",
        pos="verb",
        prevalence_z=0.58,
        zipf=3.32,
        ipa="/ˈmɒlɪfaɪ/",
        senses=(
            _SeedSense(
                gloss="To appease the anger or anxiety of someone.",
                example="A modest fare reduction did little to mollify frustrated commuters.",
            ),
        ),
    ),
    _SeedCard(
        lemma="placate",
        pos="verb",
        prevalence_z=0.75,
        zipf=3.56,
        ipa="/ˈpleɪkeɪt/",
        senses=(
            _SeedSense(
                gloss="To make someone less angry or hostile; to pacify.",
                example="The spokesperson offered an immediate refund to placate angry ticket holders.",
            ),
        ),
    ),
    _SeedCard(
        lemma="obfuscate",
        pos="verb",
        prevalence_z=0.62,
        zipf=3.60,
        ipa="/ˈɒbfʌskeɪt/",
        senses=(
            _SeedSense(
                gloss="To render obscure, unclear, or unintelligible, often deliberately.",
                example="Dense legal jargon seemed designed to obfuscate the fee schedule.",
            ),
        ),
        topics=("computing", "law"),
    ),
    _SeedCard(
        lemma="equivocate",
        pos="verb",
        prevalence_z=0.48,
        zipf=3.20,
        ipa="/ɪˈkwɪvəkeɪt/",
        senses=(
            _SeedSense(
                gloss="To use ambiguous language so as to conceal the truth or avoid committing oneself.",
                example="Asked directly about the budget overrun, the witness began to equivocate.",
            ),
        ),
    ),
    _SeedCard(
        lemma="prevaricate",
        pos="verb",
        prevalence_z=0.26,
        zipf=2.94,
        ipa="/pɹɪˈvæɹɪkeɪt/",
        senses=(
            _SeedSense(
                gloss="To speak or act in an evasive, misleading way; to dodge the truth.",
                example="Inspectors warned the contractor not to prevaricate about the missing logs.",
            ),
        ),
    ),
    _SeedCard(
        lemma="mendacious",
        pos="adj",
        prevalence_z=0.20,
        zipf=2.90,
        ipa="/mɛnˈdeɪʃəs/",
        senses=(
            _SeedSense(
                gloss="Not telling the truth; habitually lying or deceitful.",
                example="Archival receipts exposed the memoir's most dramatic episode as mendacious.",
            ),
        ),
    ),
    _SeedCard(
        lemma="veracity",
        pos="noun",
        prevalence_z=0.74,
        zipf=3.68,
        ipa="/vəˈɹæsɪti/",
        senses=(
            _SeedSense(
                gloss="Conformity to facts; habitual truthfulness and accuracy.",
                example="Historians cross-checked parish ledgers to verify the veracity of the chronicle.",
            ),
        ),
        topics=("philosophy", "law"),
    ),
    _SeedCard(
        lemma="probity",
        pos="noun",
        prevalence_z=0.10,
        zipf=2.88,
        ipa="/ˈpɹoʊbɪti/",
        senses=(
            _SeedSense(
                gloss="The quality of having strong moral principles; scrupulous honesty and decency.",
                example="Her reputation for financial probity made her the natural choice to chair the audit.",
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="fastidious",
        pos="adj",
        prevalence_z=0.66,
        zipf=3.34,
        ipa="/fæˈstɪdiəs/",
        senses=(
            _SeedSense(
                gloss="Very attentive to and concerned about accuracy, cleanliness, and fine detail.",
                example="The watchmaker was fastidious about keeping dust out of the workshop.",
            ),
        ),
    ),
    _SeedCard(
        lemma="scrupulous",
        pos="adj",
        prevalence_z=0.72,
        zipf=3.48,
        ipa="/ˈskɹuːpjʊləs/",
        senses=(
            _SeedSense(
                gloss="Diligent, thorough, and extremely attentive to detail.",
                example="The botanist kept scrupulous field notes on every specimen.",
            ),
            _SeedSense(
                gloss="Guided by strict moral integrity and conscience.",
                example="She was scrupulous about disclosing even minor potential conflicts of interest.",
            ),
        ),
    ),
    _SeedCard(
        lemma="perfunctory",
        pos="adj",
        prevalence_z=0.56,
        zipf=3.38,
        ipa="/pəɹˈfʌŋktəɹi/",
        senses=(
            _SeedSense(
                gloss="Carried out with minimal effort, care, or reflection; merely routine.",
                example="He gave the safety checklist only a perfunctory glance before signing.",
            ),
        ),
    ),
    _SeedCard(
        lemma="desultory",
        pos="adj",
        prevalence_z=0.12,
        zipf=2.86,
        ipa="/ˈdɛsəltɔːɹi/",
        senses=(
            _SeedSense(
                gloss="Lacking a clear plan, purpose, or sustained enthusiasm; drifting from one subject to another.",
                example="A few desultory remarks trailed off as the rain tapped against the skylight.",
            ),
        ),
    ),
    _SeedCard(
        lemma="esoteric",
        pos="adj",
        prevalence_z=0.70,
        zipf=3.74,
        ipa="/ˌɛsəˈtɛɹɪk/",
        senses=(
            _SeedSense(
                gloss="Intended for or likely to be understood by only a small group with specialized knowledge.",
                example="The footnote delved into esoteric debates over medieval tax law.",
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="recondite",
        pos="adj",
        prevalence_z=-0.04,
        zipf=2.68,
        ipa="/ˈɹɛkəndaɪt/",
        senses=(
            _SeedSense(
                gloss="Little known; dealing with abstruse or obscure subject matter.",
                example="The collector specialized in recondite treatises on seventeenth-century optics.",
            ),
        ),
    ),
    _SeedCard(
        lemma="abstruse",
        pos="adj",
        prevalence_z=0.30,
        zipf=3.02,
        ipa="/æbˈstɹuːs/",
        senses=(
            _SeedSense(
                gloss="Difficult to understand; obscure and overly intricate.",
                example="Even graduate students found the appendix's notation needlessly abstruse.",
            ),
        ),
    ),
    _SeedCard(
        lemma="pellucid",
        pos="adj",
        prevalence_z=0.06,
        zipf=2.70,
        ipa="/pəˈluːsɪd/",
        senses=(
            _SeedSense(
                gloss="Translucently clear; sparklingly transparent.",
                example="Pebbles shone clearly through the pellucid alpine stream.",
            ),
            _SeedSense(
                gloss="Of prose or style, effortlessly clear and easy to comprehend.",
                example="Her pellucid essays turned dense economic theory into gripping reading.",
                tags=("literature",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="limpid",
        pos="adj",
        prevalence_z=0.32,
        zipf=3.06,
        ipa="/ˈlɪmpɪd/",
        senses=(
            _SeedSense(
                gloss="Completely clear and transparent; unclouded.",
                example="Morning light filtered into the limpid shallows of the cove.",
            ),
            _SeedSense(
                gloss="Of writing or music, melodious, clear, and effortless.",
                example="The pianist drew a limpid tone from the upper register.",
            ),
        ),
    ),
    _SeedCard(
        lemma="diaphanous",
        pos="adj",
        prevalence_z=0.22,
        zipf=2.92,
        ipa="/daɪˈæfənəs/",
        senses=(
            _SeedSense(
                gloss="Especially of fabric, light, delicate, and semi-transparent.",
                example="A breeze stirred the diaphanous linen curtains along the veranda.",
            ),
        ),
    ),
    _SeedCard(
        lemma="evanescent",
        pos="adj",
        prevalence_z=0.18,
        zipf=2.94,
        ipa="/ˌɛvəˈnɛsənt/",
        senses=(
            _SeedSense(
                gloss="Soon passing out of sight, memory, or existence; quickly fading.",
                example="The rainbow proved evanescent, dissolving before she could raise her camera.",
            ),
        ),
    ),
    _SeedCard(
        lemma="fugacious",
        pos="adj",
        prevalence_z=-0.08,
        zipf=2.12,
        ipa="/fjuːˈɡeɪʃəs/",
        senses=(
            _SeedSense(
                gloss="Tending to disappear swiftly; fleeting.",
                example="Botanists describe petals that drop immediately after opening as fugacious.",
                tags=("botany", "formal"),
            ),
        ),
    ),
    _SeedCard(
        lemma="inchoate",
        pos="adj",
        prevalence_z=0.04,
        zipf=2.96,
        ipa="/ɪnˈkoʊət/",
        senses=(
            _SeedSense(
                gloss="Just begun and not yet fully formed or developed; rudimentary.",
                example="At the first workshop, the proposal was still an inchoate sketch of ideas.",
            ),
        ),
    ),
    _SeedCard(
        lemma="nascent",
        pos="adj",
        prevalence_z=0.58,
        zipf=3.74,
        ipa="/ˈneɪsənt/",
        senses=(
            _SeedSense(
                gloss="Just coming into existence and beginning to display signs of future potential.",
                example="Cheap battery storage accelerated the region's nascent microgrid industry.",
            ),
        ),
    ),
    _SeedCard(
        lemma="putative",
        pos="adj",
        prevalence_z=0.36,
        zipf=3.40,
        ipa="/ˈpjuːtətɪv/",
        senses=(
            _SeedSense(
                gloss="Generally considered, reputed, or assumed to be the case.",
                example="Researchers sequenced the putative ancestor of the modern grain cultivar.",
            ),
        ),
        topics=("law", "science"),
    ),
    _SeedCard(
        lemma="ostensible",
        pos="adj",
        prevalence_z=0.68,
        zipf=3.54,
        ipa="/ɒˈstɛnsɪbəl/",
        senses=(
            _SeedSense(
                gloss="Stated or appearing to be true, though not necessarily the real motive or fact.",
                example="The ostensible purpose of the visit was inspection, though diplomacy drove the agenda.",
            ),
        ),
    ),
    # --- Band 4: Rare / specialist / literary (z: -0.90 to -0.12) -----------
    _SeedCard(
        lemma="susurrus",
        pos="noun",
        prevalence_z=-0.62,
        zipf=2.34,
        ipa="/suːˈsʌɹəs/",
        senses=(
            _SeedSense(
                gloss="A soft whispering, murmuring, or rustling sound.",
                example="Only the dry susurrus of reeds broke the quiet along the marsh.",
                tags=("literary",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="sesquipedalian",
        pos="adj",
        prevalence_z=-0.52,
        zipf=2.42,
        ipa="/ˌsɛskwɪpɪˈdeɪliən/",
        senses=(
            _SeedSense(
                gloss="Characterized by long words; given to using polysyllabic vocabulary.",
                example="The editor trimmed his sesquipedalian draft into crisp, direct sentences.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="vituperative",
        pos="adj",
        prevalence_z=-0.34,
        zipf=2.62,
        ipa="/vɪˈtjuːpəɹətɪv/",
        senses=(
            _SeedSense(
                gloss="Bitter and abusive in speech or writing.",
                example="Pamphleteers traded vituperative attacks throughout the election summer.",
            ),
        ),
    ),
    _SeedCard(
        lemma="contumacious",
        pos="adj",
        prevalence_z=-0.76,
        zipf=2.04,
        ipa="/ˌkɒntjuːˈmeɪʃəs/",
        senses=(
            _SeedSense(
                gloss="Stubbornly or willfully disobedient to authority, especially a court order.",
                example="The judge fined the contumacious witness for repeatedly ignoring the subpoena.",
                tags=("law", "formal"),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="ultracrepidarian",
        pos="adj",
        prevalence_z=-0.88,
        zipf=1.84,
        ipa="/ˌʌltɹəˌkɹɛpɪˈdɛəɹiən/",
        senses=(
            _SeedSense(
                gloss="Expressing opinions on matters outside one's actual area of knowledge or competence.",
                example="Commentators grew wary of ultracrepidarian pundits pronouncing on epidemiology.",
            ),
        ),
    ),
    _SeedCard(
        lemma="pusillanimous",
        pos="adj",
        prevalence_z=-0.42,
        zipf=2.52,
        ipa="/ˌpjuːsɪˈlænɪməs/",
        senses=(
            _SeedSense(
                gloss="Showing a lack of courage or determination; timid and fainthearted.",
                example="Critics called the sudden retreat a pusillanimous surrender to lobbying.",
            ),
        ),
    ),
    _SeedCard(
        lemma="jejune",
        pos="adj",
        prevalence_z=-0.38,
        zipf=2.76,
        ipa="/dʒɪˈdʒuːn/",
        senses=(
            _SeedSense(
                gloss="Naive, simplistic, and superficial.",
                example="The reviewer dismissed the film's jejune political commentary.",
            ),
            _SeedSense(
                gloss="Dry, dull, and lacking intellectual nourishment.",
                example="Hours of jejune committee minutes tested the archivist's patience.",
            ),
        ),
    ),
    _SeedCard(
        lemma="anodyne",
        pos="adj",
        prevalence_z=-0.22,
        zipf=3.04,
        ipa="/ˈænədaɪn/",
        senses=(
            _SeedSense(
                gloss="Not likely to provoke offense or disagreement; blandly inoffensive.",
                example="The press release offered only anodyne assurances after the outage.",
            ),
            _SeedSense(
                gloss="Relieving or soothing physical pain.",
                example="Early herbalists brewed willow bark as a mild anodyne draft.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="apocryphal",
        pos="adj",
        prevalence_z=-0.12,
        zipf=3.26,
        ipa="/əˈpɒkɹɪfəl/",
        senses=(
            _SeedSense(
                gloss="Of a story or statement, widely circulated as true though of doubtful authenticity.",
                example="The tale of Newton's falling apple is likely embellished, if not wholly apocryphal.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="tendentious",
        pos="adj",
        prevalence_z=-0.30,
        zipf=2.92,
        ipa="/tɛnˈdɛnʃəs/",
        senses=(
            _SeedSense(
                gloss="Expressing or promoting a partisan, biased point of view rather than balanced inquiry.",
                example="The defense objected to the prosecutor's tendentious framing of the timeline.",
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="propinquity",
        pos="noun",
        prevalence_z=-0.56,
        zipf=2.36,
        ipa="/pɹəˈpɪŋkwɪti/",
        senses=(
            _SeedSense(
                gloss="The state of being close to someone or something in space, time, or kinship.",
                example="Geographic propinquity fostered lively trade between the two port cities.",
            ),
        ),
    ),
    _SeedCard(
        lemma="consanguinity",
        pos="noun",
        prevalence_z=-0.48,
        zipf=2.58,
        ipa="/ˌkɒnsæŋˈɡwɪnɪti/",
        senses=(
            _SeedSense(
                gloss="The quality of being descended from the same ancestor; blood relationship.",
                example="Inheritance statutes specify precise degrees of consanguinity.",
                tags=("law", "genetics"),
            ),
        ),
        topics=("law", "medicine"),
    ),
    _SeedCard(
        lemma="usufruct",
        pos="noun",
        prevalence_z=-0.82,
        zipf=2.14,
        ipa="/ˈjuːzjʊfɹʌkt/",
        senses=(
            _SeedSense(
                gloss="The legal right to enjoy the use and fruits of another's property without damaging or altering its substance.",
                example="Under civil law, the surviving spouse retained usufruct of the vineyard for life.",
                tags=("law",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="estoppel",
        pos="noun",
        prevalence_z=-0.64,
        zipf=2.74,
        ipa="/ɪˈstɒpəl/",
        senses=(
            _SeedSense(
                gloss="A legal principle that bars a party from asserting something contrary to their prior word or conduct.",
                example="The tenant invoked promissory estoppel after relying on the landlord's written pledge.",
                tags=("law",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="tortfeasor",
        pos="noun",
        prevalence_z=-0.78,
        zipf=2.38,
        ipa="/ˈtɔːɹtfiːzər/",
        senses=(
            _SeedSense(
                gloss="A person or entity who commits a civil wrong (tort) giving rise to legal liability.",
                example="Statutes on comparative fault apportion damages among multiple tortfeasors.",
                tags=("law",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="certiorari",
        pos="noun",
        prevalence_z=-0.58,
        zipf=2.84,
        ipa="/ˌsɜːɹʃiəˈɹɛəɹaɪ/",
        senses=(
            _SeedSense(
                gloss="A writ by which a higher court orders a lower court to deliver its record for judicial review.",
                example="The Supreme Court granted certiorari to resolve the split among circuit courts.",
                tags=("law",),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="iatrogenic",
        pos="adj",
        prevalence_z=-0.60,
        zipf=2.72,
        ipa="/aɪˌætɹəˈdʒɛnɪk/",
        senses=(
            _SeedSense(
                gloss="Relating to illness or injury inadvertently induced by medical examination or treatment.",
                example="Careful dosage monitoring reduced iatrogenic complications in elderly patients.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="idiopathic",
        pos="adj",
        prevalence_z=-0.46,
        zipf=2.98,
        ipa="/ˌɪdiəˈpæθɪk/",
        senses=(
            _SeedSense(
                gloss="Relating to a disease or condition that arises spontaneously with no identifiable cause.",
                example="After ruling out infection and toxin exposure, clinicians classified the neuropathy as idiopathic.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="prodromal",
        pos="adj",
        prevalence_z=-0.72,
        zipf=2.44,
        ipa="/pɹoʊˈdɹoʊməl/",
        senses=(
            _SeedSense(
                gloss="Relating to an early warning symptom that precedes the full onset of a disease.",
                example="Visual aura often acts as a prodromal sign of an approaching migraine.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="nosocomial",
        pos="adj",
        prevalence_z=-0.74,
        zipf=2.56,
        ipa="/ˌnɒsəˈkoʊmiəl/",
        senses=(
            _SeedSense(
                gloss="Originating or acquired inside a hospital or healthcare facility.",
                example="Strict hand-hygiene protocols sharply lowered rates of nosocomial infection.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="anhedonia",
        pos="noun",
        prevalence_z=-0.40,
        zipf=2.82,
        ipa="/ˌænhɪˈdoʊniə/",
        senses=(
            _SeedSense(
                gloss="Inability to experience pleasure from activities normally found enjoyable.",
                example="Persistent anhedonia is a core clinical feature evaluated during mood assessments.",
                tags=("medicine", "psychology"),
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="borborygmus",
        pos="noun",
        prevalence_z=-0.90,
        zipf=1.78,
        ipa="/ˌbɔːɹbəˈɹɪɡməs/",
        senses=(
            _SeedSense(
                gloss="A rumbling or gurgling noise produced by gas moving through the intestines.",
                example="An audible borborygmus broke the silence of the packed examination hall.",
                tags=("medicine",),
            ),
        ),
        topics=("medicine",),
        extra_inflections=("borborygmi",),
    ),
    _SeedCard(
        lemma="aporia",
        pos="noun",
        prevalence_z=-0.68,
        zipf=2.54,
        ipa="/əˈpɔːɹiə/",
        senses=(
            _SeedSense(
                gloss="An irresolvable internal contradiction or state of genuine philosophical perplexity.",
                example="Many early Platonic dialogues end in aporia, inviting readers to keep questioning.",
                tags=("philosophy",),
            ),
        ),
        topics=("philosophy", "literature"),
    ),
    _SeedCard(
        lemma="solipsism",
        pos="noun",
        prevalence_z=-0.20,
        zipf=3.12,
        ipa="/ˈsɒlɪpsɪzəm/",
        senses=(
            _SeedSense(
                gloss="The philosophical view that only one's own mind is sure to exist.",
                example="Critics argued that radical skepticism risked sliding into solipsism.",
                tags=("philosophy",),
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="epistemology",
        pos="noun",
        prevalence_z=-0.16,
        zipf=3.42,
        ipa="/ɪˌpɪstɪˈmɒlədʒi/",
        senses=(
            _SeedSense(
                gloss="The branch of philosophy investigating the nature, sources, and limits of human knowledge.",
                example="The seminar surveyed twentieth-century epistemology from logical positivism to reliabilism.",
                tags=("philosophy",),
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="deontology",
        pos="noun",
        prevalence_z=-0.44,
        zipf=2.76,
        ipa="/ˌdiːɒnˈtɒlədʒi/",
        senses=(
            _SeedSense(
                gloss="An ethical framework judging the morality of actions by adherence to duties and rules rather than consequences.",
                example="Kantian deontology forbids treating any rational agent merely as a means.",
                tags=("philosophy",),
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="hermeneutics",
        pos="noun",
        prevalence_z=-0.36,
        zipf=3.06,
        ipa="/ˌhɜːɹməˈnjuːtɪks/",
        senses=(
            _SeedSense(
                gloss="The theory and methodology of textual and historical interpretation.",
                example="Legal hermeneutics examines how statutory text interacts with historical intent.",
                tags=("philosophy", "literature"),
            ),
        ),
        topics=("philosophy", "literature", "law"),
    ),
    _SeedCard(
        lemma="idempotent",
        pos="adj",
        prevalence_z=-0.50,
        zipf=2.88,
        ipa="/ˌaɪdɛmˈpoʊtənt/",
        senses=(
            _SeedSense(
                gloss="Denoting an operation that produces the same result whether applied once or repeatedly.",
                example="Designing payment retries to be idempotent prevents accidental double billing.",
                tags=("computing", "mathematics"),
            ),
        ),
        topics=("computing",),
    ),
    _SeedCard(
        lemma="memoization",
        pos="noun",
        prevalence_z=-0.54,
        zipf=2.78,
        ipa="/ˌmɛmoʊaɪˈzeɪʃən/",
        senses=(
            _SeedSense(
                gloss="An optimization technique that caches the outputs of expensive pure function calls for repeated inputs.",
                example="Adding memoization reduced the recursive path-finder from exponential to polynomial time.",
                tags=("computing",),
            ),
        ),
        topics=("computing",),
    ),
    _SeedCard(
        lemma="homomorphism",
        pos="noun",
        prevalence_z=-0.66,
        zipf=2.74,
        ipa="/ˌhoʊməˈmɔːɹfɪzəm/",
        senses=(
            _SeedSense(
                gloss="A structure-preserving map between two algebraic structures such as groups or rings.",
                example="The determinant defines a multiplicative homomorphism from invertible matrices to nonzero scalars.",
                tags=("mathematics", "computing"),
            ),
        ),
        topics=("computing", "science"),
    ),
    _SeedCard(
        lemma="eigenvalue",
        pos="noun",
        prevalence_z=-0.28,
        zipf=3.18,
        ipa="/ˈaɪɡənˌvæljuː/",
        senses=(
            _SeedSense(
                gloss="A scalar factor by which a linear transformation scales a corresponding nonzero eigenvector.",
                example="The dominant eigenvalue of the transition matrix governs long-term growth.",
                tags=("mathematics", "computing"),
            ),
        ),
        topics=("computing", "science"),
    ),
    _SeedCard(
        lemma="ekphrasis",
        pos="noun",
        prevalence_z=-0.80,
        zipf=2.16,
        ipa="/ˈɛkfɹəsɪs/",
        senses=(
            _SeedSense(
                gloss="A vivid, detailed literary description of or commentary on a visual work of art.",
                example="Homer's account of the shield of Achilles is the archetype of classical ekphrasis.",
                tags=("literature",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="synecdoche",
        pos="noun",
        prevalence_z=-0.42,
        zipf=2.70,
        ipa="/sɪˈnɛkdəki/",
        senses=(
            _SeedSense(
                gloss="A figure of speech in which a part stands for the whole, or the whole stands for a part.",
                example="Referring to sailors as 'all hands on deck' is a classic example of synecdoche.",
                tags=("literature",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="bildungsroman",
        pos="noun",
        prevalence_z=-0.32,
        zipf=2.84,
        ipa="/ˈbɪldʊŋzɹoʊˌmɑːn/",
        senses=(
            _SeedSense(
                gloss="A novel tracing the psychological, moral, and intellectual maturation of a young protagonist.",
                example="Her debut book reimagined the traditional bildungsroman across three decades of migration.",
                tags=("literature",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="chiaroscuro",
        pos="noun",
        prevalence_z=-0.26,
        zipf=2.90,
        ipa="/kiˌɑːɹəˈskjʊəɹoʊ/",
        senses=(
            _SeedSense(
                gloss="The dramatic interplay of strong light and deep shadow in painting, photography, or prose.",
                example="Caravaggio used intense chiaroscuro to sculpt figures out of darkness.",
                tags=("art", "literature"),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="allopatric",
        pos="adj",
        prevalence_z=-0.70,
        zipf=2.40,
        ipa="/ˌæləˈpætɹɪk/",
        senses=(
            _SeedSense(
                gloss="Of biological populations or speciation, occurring in separate, non-overlapping geographic areas.",
                example="Rising sea levels split the archipelago's lizards into allopatric lineages.",
                tags=("biology",),
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="pleiotropy",
        pos="noun",
        prevalence_z=-0.76,
        zipf=2.36,
        ipa="/plaɪˈɒtɹəpi/",
        senses=(
            _SeedSense(
                gloss="The phenomenon in which a single gene influences two or more seemingly unrelated phenotypic traits.",
                example="Antagonistic pleiotropy may explain why traits helpful early in life carry late-life costs.",
                tags=("genetics",),
            ),
        ),
        topics=("science", "medicine"),
    ),
    _SeedCard(
        lemma="benthic",
        pos="adj",
        prevalence_z=-0.56,
        zipf=2.86,
        ipa="/ˈbɛnθɪk/",
        senses=(
            _SeedSense(
                gloss="Relating to or inhabiting the ecological region at the lowest floor of a sea or lake.",
                example="Deep-sea submersibles surveyed benthic communities clustered around thermal vents.",
                tags=("ecology",),
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="albedo",
        pos="noun",
        prevalence_z=-0.34,
        zipf=3.02,
        ipa="/ælˈbiːdoʊ/",
        senses=(
            _SeedSense(
                gloss="The proportion of incident light or radiation reflected by a planetary surface.",
                example="Fresh snow has a far higher albedo than dark ocean water.",
                tags=("physics", "astronomy"),
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="crepuscular",
        pos="adj",
        prevalence_z=-0.46,
        zipf=2.66,
        ipa="/kɹɪˈpʌskjʊlər/",
        senses=(
            _SeedSense(
                gloss="Resembling or relating to twilight; active primarily at dawn and dusk.",
                example="Deer are largely crepuscular, grazing along forest edges at first and last light.",
                tags=("zoology",),
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="petrichor",
        pos="noun",
        prevalence_z=-0.18,
        zipf=2.82,
        ipa="/ˈpɛtɹɪkɔːɹ/",
        senses=(
            _SeedSense(
                gloss="The earthy, pleasant scent produced when rain falls on warm, dry soil.",
                example="A sudden gust carried the unmistakable petrichor of an approaching summer storm.",
            ),
        ),
        topics=("science",),
    ),
    _SeedCard(
        lemma="liminal",
        pos="adj",
        prevalence_z=-0.14,
        zipf=3.34,
        ipa="/ˈlɪmɪnəl/",
        senses=(
            _SeedSense(
                gloss="Occupying a threshold or transitional position between two states or stages.",
                example="Airports at three in the morning have an eerie, liminal atmosphere.",
            ),
        ),
        topics=("literature", "philosophy"),
    ),
    _SeedCard(
        lemma="palimpsest",
        pos="noun",
        prevalence_z=-0.30,
        zipf=2.88,
        ipa="/ˈpælɪmpsɛst/",
        senses=(
            _SeedSense(
                gloss="A parchment or manuscript whose original writing was scraped away for reuse, leaving faint traces beneath.",
                example="Multispectral imaging revealed an erased treatise of Archimedes beneath the medieval palimpsest.",
            ),
            _SeedSense(
                gloss="Something bearing visible layers of earlier history or alterations.",
                example="The old quarter is an architectural palimpsest of Roman arches and steel storefronts.",
                parent_gloss="A parchment or manuscript whose original writing was scraped away for reuse, leaving faint traces beneath.",
                tags=("figurative",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="halcyon",
        pos="adj",
        prevalence_z=-0.16,
        zipf=3.14,
        ipa="/ˈhælsiən/",
        senses=(
            _SeedSense(
                gloss="Denoting a bygone period of time remembered as idyllically peaceful and prosperous.",
                example="Veteran printers looked back fondly on the halcyon days of hot-metal typesetting.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="numinous",
        pos="adj",
        prevalence_z=-0.50,
        zipf=2.64,
        ipa="/ˈnjuːmɪnəs/",
        senses=(
            _SeedSense(
                gloss="Having a strong spiritual or awe-inspiring quality; evoking the presence of the transcendent.",
                example="Standing beneath the vaulted cedar canopy produced a hush almost numinous in its calm.",
            ),
        ),
        topics=("philosophy", "literature"),
    ),
    _SeedCard(
        lemma="lachrymose",
        pos="adj",
        prevalence_z=-0.54,
        zipf=2.48,
        ipa="/ˈlækɹɪmoʊs/",
        senses=(
            _SeedSense(
                gloss="Tearful, mournful, or inclined to induce weeping.",
                example="The biographer avoided lachrymose sentimentality in favor of dry understatement.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="insouciant",
        pos="adj",
        prevalence_z=-0.38,
        zipf=2.66,
        ipa="/ɪnˈsuːsiənt/",
        senses=(
            _SeedSense(
                gloss="Showing a casual lack of concern; breezily indifferent and carefree.",
                example="With an insouciant shrug, he stepped onto the ferry just as the gangplank lifted.",
            ),
        ),
    ),
    _SeedCard(
        lemma="persiflage",
        pos="noun",
        prevalence_z=-0.84,
        zipf=1.96,
        ipa="/ˈpɜːɹsɪflɑːʒ/",
        senses=(
            _SeedSense(
                gloss="Light, gently mocking banter or frivolous teasing conversation.",
                example="Beneath their salon persiflage lay a genuine disagreement about the treaty.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="rodomontade",
        pos="noun",
        prevalence_z=-0.86,
        zipf=1.82,
        ipa="/ˌɹɒdəmɒnˈteɪd/",
        senses=(
            _SeedSense(
                gloss="Boastful, extravagant, or inflated talk; bluster.",
                example="Voters grew weary of campaign rodomontade unsupported by a single budget figure.",
            ),
        ),
    ),
    _SeedCard(
        lemma="tergiversate",
        pos="verb",
        prevalence_z=-0.82,
        zipf=1.92,
        ipa="/ˈtɜːɹdʒɪvəɹseɪt/",
        senses=(
            _SeedSense(
                gloss="To make conflicting or evasive statements; to desert a cause or shift sides.",
                example="Pressed for a clear vote, the committee chair continued to tergiversate.",
            ),
        ),
    ),
    # --- Additional mid-range words to ensure dense prevalence coverage -----
    _SeedCard(
        lemma="censure",
        pos="noun",
        prevalence_z=0.98,
        zipf=3.72,
        ipa="/ˈsɛnʃər/",
        senses=(
            _SeedSense(
                gloss="Strong formal disapproval or official reprimand.",
                example="The ethics board issued a public censure following the disclosure failure.",
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="tenuous",
        pos="adj",
        prevalence_z=1.02,
        zipf=3.90,
        ipa="/ˈtɛnjuəs/",
        senses=(
            _SeedSense(
                gloss="Very weak, slight, or insubstantial.",
                example="Only a tenuous link connected the two manuscripts.",
            ),
        ),
    ),
    _SeedCard(
        lemma="spurious",
        pos="adj",
        prevalence_z=0.78,
        zipf=3.68,
        ipa="/ˈspjʊəɹiəs/",
        senses=(
            _SeedSense(
                gloss="Not being what it purports to be; false, flawed, or statistically coincidental.",
                example="Adjusting for population size eliminated the spurious correlation.",
            ),
        ),
        topics=("science", "law"),
    ),
    _SeedCard(
        lemma="cogent",
        pos="adj",
        prevalence_z=0.62,
        zipf=3.40,
        ipa="/ˈkoʊdʒənt/",
        senses=(
            _SeedSense(
                gloss="Clear, logical, and compellingly convincing.",
                example="The dissent offered a cogent critique of the majority's statutory reading.",
            ),
        ),
        topics=("philosophy", "law"),
    ),
    _SeedCard(
        lemma="salient",
        pos="adj",
        prevalence_z=0.88,
        zipf=3.92,
        ipa="/ˈseɪliənt/",
        senses=(
            _SeedSense(
                gloss="Most noticeable, prominent, or important.",
                example="The summary highlighted the three most salient risks in the audit.",
            ),
        ),
    ),
    _SeedCard(
        lemma="pithy",
        pos="adj",
        prevalence_z=0.76,
        zipf=3.46,
        ipa="/ˈpɪθi/",
        senses=(
            _SeedSense(
                gloss="Concise and forcefully expressive.",
                example="Her pithy opening sentence captured the entire debate in nine words.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="trite",
        pos="adj",
        prevalence_z=1.00,
        zipf=3.62,
        ipa="/tɹaɪt/",
        senses=(
            _SeedSense(
                gloss="Overused and consequently lacking freshness or originality.",
                example="A fresh plot twist redeemed what might otherwise have been a trite premise.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="banal",
        pos="adj",
        prevalence_z=0.94,
        zipf=3.68,
        ipa="/bəˈnɑːl/",
        senses=(
            _SeedSense(
                gloss="So lacking in originality as to be obvious and dull.",
                example="The keynote offered banal slogans instead of concrete engineering milestones.",
            ),
        ),
    ),
    _SeedCard(
        lemma="prosaic",
        pos="adj",
        prevalence_z=0.60,
        zipf=3.34,
        ipa="/pɹəˈzeɪɪk/",
        senses=(
            _SeedSense(
                gloss="Commonplace, matter-of-fact, and lacking poetic imagination.",
                example="The actual cause of the flicker was far more prosaic: a loose brass screw.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="didactic",
        pos="adj",
        prevalence_z=0.46,
        zipf=3.38,
        ipa="/daɪˈdæktɪk/",
        senses=(
            _SeedSense(
                gloss="Intended to teach or instruct, often with an overly moralizing tone.",
                example="Readers preferred the subtle fable to his heavier didactic tracts.",
            ),
        ),
        topics=("literature", "philosophy"),
    ),
    _SeedCard(
        lemma="pedantic",
        pos="adj",
        prevalence_z=0.86,
        zipf=3.66,
        ipa="/pɪˈdæntɪk/",
        senses=(
            _SeedSense(
                gloss="Excessively concerned with minor rules, formalisms, or petty displays of book learning.",
                example="Correcting casual speech over split infinitives can sound pedantic.",
            ),
        ),
    ),
    _SeedCard(
        lemma="acrimony",
        pos="noun",
        prevalence_z=0.70,
        zipf=3.44,
        ipa="/ˈækɹɪmoʊni/",
        senses=(
            _SeedSense(
                gloss="Bitterness, sharpness, or ill feeling in speech or dispute.",
                example="The merger talks concluded without the acrimony observers had feared.",
            ),
        ),
    ),
    _SeedCard(
        lemma="chicanery",
        pos="noun",
        prevalence_z=0.42,
        zipf=3.16,
        ipa="/ʃɪˈkeɪnəɹi/",
        senses=(
            _SeedSense(
                gloss="The use of trickery or sophistry to achieve a political, financial, or legal purpose.",
                example="Investigators uncovered years of accounting chicanery behind the shell companies.",
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="panacea",
        pos="noun",
        prevalence_z=0.82,
        zipf=3.54,
        ipa="/ˌpænəˈsiːə/",
        senses=(
            _SeedSense(
                gloss="A supposed universal remedy or cure-all for every difficulty or disease.",
                example="No single software metric is a panacea for complex organizational debt.",
            ),
        ),
        topics=("medicine",),
    ),
    _SeedCard(
        lemma="apathy",
        pos="noun",
        prevalence_z=1.50,
        zipf=4.30,
        ipa="/ˈæpəθi/",
        senses=(
            _SeedSense(
                gloss="Lack of interest, enthusiasm, or emotional concern.",
                example="Low turnout reflected widespread voter apathy rather than endorsement of the incumbent.",
            ),
        ),
    ),
    _SeedCard(
        lemma="zealous",
        pos="adj",
        prevalence_z=1.20,
        zipf=3.92,
        ipa="/ˈzɛləs/",
        senses=(
            _SeedSense(
                gloss="Having or showing fervent energy and passionate devotion to a cause.",
                example="A zealous preservation group cataloged every limestone lintel in the district.",
            ),
        ),
    ),
    _SeedCard(
        lemma="fervent",
        pos="adj",
        prevalence_z=1.10,
        zipf=3.80,
        ipa="/ˈfɜːɹvənt/",
        senses=(
            _SeedSense(
                gloss="Having or displaying passionate intensity and warmth of feeling.",
                example="She remained a fervent advocate of open-access scientific publishing.",
            ),
        ),
    ),
    _SeedCard(
        lemma="cajole",
        pos="verb",
        prevalence_z=0.78,
        zipf=3.32,
        ipa="/kəˈdʒoʊl/",
        senses=(
            _SeedSense(
                gloss="To persuade someone to do something through sustained coaxing or gentle flattery.",
                example="He managed to cajole the reluctant pianist into playing one last encore.",
            ),
        ),
    ),
    _SeedCard(
        lemma="harangue",
        pos="verb",
        prevalence_z=0.52,
        zipf=3.18,
        ipa="/həˈɹæŋ/",
        senses=(
            _SeedSense(
                gloss="To lecture someone at length in an aggressive, critical, or bombastic manner.",
                example="The coach resisted the urge to harangue the squad after a narrow loss.",
            ),
        ),
    ),
    _SeedCard(
        lemma="exculpate",
        pos="verb",
        prevalence_z=-0.02,
        zipf=2.66,
        ipa="/ˈɛkskʌlpeɪt/",
        senses=(
            _SeedSense(
                gloss="To show or declare that someone is not guilty of wrongdoing; to clear of blame.",
                example="Time-stamped dispatch logs helped exculpate the engineer of negligence.",
                tags=("law", "formal"),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="inculcate",
        pos="verb",
        prevalence_z=-0.06,
        zipf=2.76,
        ipa="/ɪnˈkʌlkeɪt/",
        senses=(
            _SeedSense(
                gloss="To instill an idea, habit, or attitude through persistent instruction.",
                example="Apprenticeships were designed to inculcate patience alongside technical skill.",
            ),
        ),
    ),
    _SeedCard(
        lemma="dissemble",
        pos="verb",
        prevalence_z=0.08,
        zipf=2.84,
        ipa="/dɪˈsɛmbəl/",
        senses=(
            _SeedSense(
                gloss="To conceal one's true motives, feelings, or beliefs behind a false appearance.",
                example="Too candid to dissemble, she admitted immediately that the prototype had failed.",
            ),
        ),
    ),
    _SeedCard(
        lemma="gainsay",
        pos="verb",
        prevalence_z=-0.24,
        zipf=2.56,
        ipa="/ɡeɪnˈseɪ/",
        senses=(
            _SeedSense(
                gloss="To deny, contradict, or dispute a statement or fact.",
                example="Few historians would gainsay the significance of the maritime charts.",
                tags=("formal",),
            ),
        ),
        extra_inflections=("gainsaid", "gainsaying", "gainsays"),
    ),
    _SeedCard(
        lemma="abjure",
        pos="verb",
        prevalence_z=-0.28,
        zipf=2.54,
        ipa="/æbˈdʒʊəɹ/",
        senses=(
            _SeedSense(
                gloss="To solemnly renounce a belief, claim, or practice.",
                example="The charter required signatories to abjure private tolls along the canal.",
                tags=("formal", "law"),
            ),
        ),
        topics=("law",),
    ),
    _SeedCard(
        lemma="reify",
        pos="verb",
        prevalence_z=-0.10,
        zipf=2.96,
        ipa="/ˈɹiːɪfaɪ/",
        senses=(
            _SeedSense(
                gloss="To treat an abstract concept as if it were a concrete, tangible object.",
                example="Philosophers caution against reifying statistical averages into physical entities.",
                tags=("philosophy",),
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="attenuate",
        pos="verb",
        prevalence_z=0.38,
        zipf=3.36,
        ipa="/əˈtɛnjueɪt/",
        senses=(
            _SeedSense(
                gloss="To reduce the force, intensity, effect, or value of something.",
                example="Thick masonry walls attenuate high-frequency radio signals sharply.",
                tags=("physics", "medicine"),
            ),
        ),
        topics=("science", "medicine"),
    ),
    _SeedCard(
        lemma="corroborate",
        pos="verb",
        prevalence_z=1.15,
        zipf=4.04,
        ipa="/kəˈɹɒbəɹeɪt/",
        senses=(
            _SeedSense(
                gloss="To confirm or give independent support to a statement, theory, or finding.",
                example="Ice-core samples corroborate the tree-ring evidence of a cold sixteenth century.",
            ),
        ),
        topics=("law", "science"),
    ),
    _SeedCard(
        lemma="extrapolate",
        pos="verb",
        prevalence_z=1.08,
        zipf=3.96,
        ipa="/ɪkˈstɹæpəleɪt/",
        senses=(
            _SeedSense(
                gloss="To extend a known trend or data range to estimate unknown values beyond it.",
                example="Analysts hesitated to extrapolate annual demand from a single holiday weekend.",
            ),
        ),
        topics=("science", "computing"),
    ),
    _SeedCard(
        lemma="conflate",
        pos="verb",
        prevalence_z=0.90,
        zipf=3.98,
        ipa="/kənˈfleɪt/",
        senses=(
            _SeedSense(
                gloss="To combine two distinct concepts, texts, or sets of facts into one, often erroneously.",
                example="The article conflated correlation with direct causal proof.",
            ),
        ),
        topics=("philosophy",),
    ),
    _SeedCard(
        lemma="superfluous",
        pos="adj",
        prevalence_z=1.16,
        zipf=3.86,
        ipa="/suːˈpɜːɹfluəs/",
        senses=(
            _SeedSense(
                gloss="Unnecessary, especially through being more than enough.",
                example="Refactoring stripped out three hundred lines of superfluous boilerplate.",
            ),
        ),
    ),
    _SeedCard(
        lemma="redolent",
        pos="adj",
        prevalence_z=0.20,
        zipf=2.98,
        ipa="/ˈɹɛdələnt/",
        senses=(
            _SeedSense(
                gloss="Strongly reminiscent or suggestive of something.",
                example="The cedar-paneled reading room was redolent of an earlier century.",
            ),
            _SeedSense(
                gloss="Fragrant or smelling strongly of a particular aroma.",
                example="Air inside the bakery was redolent of cardamom and warm rye.",
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="verisimilitude",
        pos="noun",
        prevalence_z=0.14,
        zipf=2.94,
        ipa="/ˌvɛɹɪsɪˈmɪlɪtjuːd/",
        senses=(
            _SeedSense(
                gloss="The appearance of being true, real, or lifelike in fiction or art.",
                example="Period maps and authentic maritime slang lent the novel remarkable verisimilitude.",
                tags=("literature",),
            ),
        ),
        topics=("literature",),
    ),
    _SeedCard(
        lemma="schadenfreude",
        pos="noun",
        prevalence_z=0.68,
        zipf=3.44,
        ipa="/ˈʃɑːdənfɹɔɪdə/",
        senses=(
            _SeedSense(
                gloss="Pleasure derived by someone from another person's misfortune.",
                example="Rival studios watched the overhyped launch stumble with barely disguised schadenfreude.",
            ),
        ),
    ),
    _SeedCard(
        lemma="zeitgeist",
        pos="noun",
        prevalence_z=0.96,
        zipf=3.78,
        ipa="/ˈzaɪtɡaɪst/",
        senses=(
            _SeedSense(
                gloss="The defining intellectual, moral, and cultural climate of a particular era.",
                example="Minimalist architecture captured the postwar zeitgeist of functional optimism.",
            ),
        ),
        topics=("philosophy", "literature"),
    ),
)

# ---------------------------------------------------------------------------
# Near-Synonym / Semantic Interference Edges
# Each tuple: (card_id_a, card_id_b, similarity, is_wiktionary_syn)
# Inserted symmetrically in `neighbors` so either direction is fast to query.
# ---------------------------------------------------------------------------

SEED_NEIGHBOR_PAIRS: tuple[tuple[str, str, float, bool], ...] = (
    ("ephemeral#adj#e1#c1", "evanescent#adj#e1#c1", 0.89, True),
    ("ephemeral#adj#e1#c1", "fugacious#adj#e1#c1", 0.84, True),
    ("evanescent#adj#e1#c1", "fugacious#adj#e1#c1", 0.86, True),
    ("laconic#adj#e1#c1", "pithy#adj#e1#c1", 0.82, True),
    ("laconic#adj#e1#c1", "tacit#adj#e1#c1", 0.74, False),
    ("laconic#adj#e1#c1", "reticent#adj#e1#c1", 0.77, False),
    ("tacit#adj#e1#c1", "reticent#adj#e1#c1", 0.73, False),
    ("garrulous#adj#e1#c1", "loquacious#adj#e1#c1", 0.92, True),
    ("perspicacious#adj#e1#c1", "sagacious#adj#e1#c1", 0.87, True),
    ("obsequious#adj#e1#c1", "sycophant#noun#e1#c1", 0.83, False),
    ("parsimonious#adj#e1#c1", "penurious#adj#e1#c1", 0.85, True),
    ("parsimonious#adj#e1#c1", "frugal#adj#e1#c1", 0.81, True),
    ("penurious#adj#e1#c1", "frugal#adj#e1#c1", 0.72, False),
    ("recalcitrant#adj#e1#c1", "intransigent#adj#e1#c1", 0.86, True),
    ("recalcitrant#adj#e1#c1", "obdurate#adj#e1#c1", 0.84, True),
    ("recalcitrant#adj#e1#c1", "contumacious#adj#e1#c1", 0.88, True),
    ("intransigent#adj#e1#c1", "obdurate#adj#e1#c1", 0.87, True),
    ("obdurate#adj#e1#c1", "contumacious#adj#e1#c1", 0.80, False),
    ("capricious#adj#e1#c1", "mercurial#adj#e1#c1", 0.85, True),
    ("torpor#noun#e1#c1", "lassitude#noun#e1#c1", 0.86, True),
    ("torpor#noun#e1#c1", "apathy#noun#e1#c1", 0.74, False),
    ("assuage#verb#e1#c1", "mollify#verb#e1#c1", 0.87, True),
    ("assuage#verb#e1#c1", "placate#verb#e1#c1", 0.85, True),
    ("mollify#verb#e1#c1", "placate#verb#e1#c1", 0.91, True),
    ("assuage#verb#e1#c1", "ameliorate#verb#e1#c1", 0.78, False),
    ("obfuscate#verb#e1#c1", "equivocate#verb#e1#c1", 0.79, False),
    ("equivocate#verb#e1#c1", "prevaricate#verb#e1#c1", 0.88, True),
    ("prevaricate#verb#e1#c1", "tergiversate#verb#e1#c1", 0.83, True),
    ("prevaricate#verb#e1#c1", "dissemble#verb#e1#c1", 0.82, True),
    ("esoteric#adj#e1#c1", "recondite#adj#e1#c1", 0.89, True),
    ("esoteric#adj#e1#c1", "abstruse#adj#e1#c1", 0.85, True),
    ("recondite#adj#e1#c1", "abstruse#adj#e1#c1", 0.90, True),
    ("pellucid#adj#e1#c1", "limpid#adj#e1#c1", 0.91, True),
    ("pellucid#adj#e1#c1", "lucid#adj#e1#c1", 0.84, True),
    ("limpid#adj#e1#c1", "lucid#adj#e1#c1", 0.81, False),
    ("inchoate#adj#e1#c1", "nascent#adj#e1#c1", 0.83, True),
    ("putative#adj#e1#c1", "ostensible#adj#e1#c1", 0.78, False),
    ("fastidious#adj#e1#c1", "scrupulous#adj#e1#c1", 0.84, True),
    ("perfunctory#adj#e1#c1", "desultory#adj#e1#c1", 0.76, False),
    ("mendacious#adj#e1#c1", "spurious#adj#e1#c1", 0.75, False),
    ("veracity#noun#e1#c1", "probity#noun#e1#c1", 0.80, False),
    ("trite#adj#e1#c1", "banal#adj#e1#c1", 0.90, True),
    ("banal#adj#e1#c1", "prosaic#adj#e1#c1", 0.82, True),
    ("banal#adj#e1#c1", "jejune#adj#e1#c1", 0.77, False),
    ("zealous#adj#e1#c1", "fervent#adj#e1#c1", 0.86, True),
    ("placid#adj#e1#c1", "phlegmatic#adj#e1#c1", 0.75, False),
    ("metaphor#noun#e1#c1", "allegory#noun#e1#c1", 0.78, False),
    ("metaphor#noun#e1#c1", "synecdoche#noun#e1#c1", 0.76, False),
    ("irony#noun#e1#c1", "satire#noun#e1#c1", 0.79, False),
    ("diagnosis#noun#e1#c1", "prognosis#noun#e1#c1", 0.78, False),
    ("vituperative#adj#e1#c1", "acrimony#noun#e1#c1", 0.79, False),
    ("rodomontade#noun#e1#c1", "harangue#verb#e1#c1", 0.73, False),
    ("brook#noun#e1#c1", "river#noun#e1#c1", 0.80, False),
)

# ---------------------------------------------------------------------------
# Plausible English-like Pseudoword Lures (~48 lures across z = -0.90..+2.30)
# Format: (word, source_lemma, prevalence_z)
# ---------------------------------------------------------------------------

SEED_PSEUDOWORDS: tuple[tuple[str, str, float], ...] = (
    # Band +1.80 .. +2.35
    ("blinter", "winter", 2.30),
    ("tramble", "bridge", 2.22),
    ("flendon", "garden", 2.15),
    ("mardow", "shadow", 2.08),
    ("sarnel", "market", 2.00),
    ("plondow", "window", 1.92),
    ("crantol", "pattern", 1.85),
    # Band +1.20 .. +1.79
    ("strellic", "chronic", 1.72),
    ("prandic", "candid", 1.64),
    ("dralpine", "balance", 1.56),
    ("morspate", "statute", 1.48),
    ("glimpert", "verdict", 1.40),
    ("frendice", "nuance", 1.32),
    ("claspory", "memory", 1.24),
    # Band +0.60 .. +1.19
    ("brundage", "assuage", 1.14),
    ("trelucent", "reticent", 1.06),
    ("vernicous", "arduous", 0.98),
    ("calpridge", "precedent", 0.90),
    ("prentive", "salient", 0.82),
    ("scoldran", "catalyst", 0.74),
    ("thralic", "laconic", 0.66),
    # Band +0.00 .. +0.59
    ("fremulous", "garrulous", 0.56),
    ("plovish", "obdurate", 0.48),
    ("stravicate", "prevaricate", 0.40),
    ("drosquent", "loquacious", 0.32),
    ("mendalory", "desultory", 0.24),
    ("pelstrid", "pellucid", 0.16),
    ("corplative", "putative", 0.08),
    ("crespitude", "lassitude", 0.02),
    # Band -0.45 .. -0.01
    ("galpicious", "capricious", -0.05),
    ("trosciate", "attenuate", -0.12),
    ("sprenuous", "penurious", -0.18),
    ("halvory", "apocryphal", -0.24),
    ("plimest", "palimpsest", -0.30),
    ("nerculent", "redolent", -0.36),
    ("frondacious", "mendacious", -0.42),
    # Band -0.92 .. -0.46
    ("susrulent", "susurrus", -0.48),
    ("propinquent", "propinquity", -0.54),
    ("estropel", "estoppel", -0.60),
    ("iatrolith", "iatrogenic", -0.66),
    ("nosopectic", "nosocomial", -0.72),
    ("contumelic", "contumacious", -0.78),
    ("pleiotrism", "pleiotropy", -0.82),
    ("borborynt", "borborygmus", -0.86),
    ("tergivent", "tergiversate", -0.90),
    ("rodomastic", "rodomontade", -0.92),
)


def build_seed_catalog(
    db_path: str | Path,
    *,
    overwrite: bool = True,
) -> dict[str, int]:
    """Deterministically build a local seed `catalog.sqlite` at `db_path`.

    Returns a dictionary with row counts for each table.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and path.exists():
        path.unlink()

    conn = sqlite3.connect(str(path))
    try:
        init_catalog_schema(conn)
        card_ids: set[str] = set()
        lemmas_set: set[str] = set()
        sense_count = 0
        topic_count = 0
        inflection_pairs: set[tuple[str, str]] = set()

        with conn:
            # Insert primary cards first so foreign/parent references are clean
            ordered_cards = sorted(
                SEED_CARDS,
                key=lambda c: (0 if c.unlock_after_card_id is None else 1, c.card_id),
            )

            for card in ordered_cards:
                cid = card.card_id
                if cid in card_ids:
                    raise ValueError(f"Duplicate seed card_id: {cid}")
                card_ids.add(cid)
                lemmas_set.add(card.lemma)

                conn.execute(
                    """
                    INSERT INTO cards (
                        card_id, lemma, pos, etymology_num, cluster_idx,
                        prevalence_z, zipf, importance, ipa, unlock_after_card_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        card.lemma,
                        card.pos,
                        card.etymology_num,
                        card.cluster_idx,
                        card.prevalence_z,
                        card.zipf,
                        _compute_importance(card.zipf),
                        card.ipa,
                        card.unlock_after_card_id,
                    ),
                )

                for idx, sense in enumerate(card.senses, start=1):
                    sense_id = f"{cid}#s{idx}"
                    conn.execute(
                        """
                        INSERT INTO senses (
                            sense_id, card_id, sense_order, parent_gloss,
                            gloss, example_sentence, tags_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sense_id,
                            cid,
                            idx,
                            sense.parent_gloss,
                            sense.gloss,
                            sense.example,
                            json.dumps(list(sense.tags)),
                        ),
                    )
                    sense_count += 1

                for topic in card.topics:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO card_topics (card_id, topic)
                        VALUES (?, ?)
                        """,
                        (cid, topic.lower()),
                    )
                    topic_count += 1

                for form in _regular_inflections(card.lemma, card.pos):
                    inflection_pairs.add((form.lower(), card.lemma.lower()))
                for extra in card.extra_inflections:
                    inflection_pairs.add((extra.lower(), card.lemma.lower()))

            # Symmetric neighbor edges
            neighbor_count = 0
            for cid_a, cid_b, sim, is_syn in SEED_NEIGHBOR_PAIRS:
                if cid_a not in card_ids or cid_b not in card_ids:
                    raise ValueError(
                        f"Neighbor edge references unknown card: ({cid_a}, {cid_b})"
                    )
                for src, dst in ((cid_a, cid_b), (cid_b, cid_a)):
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO neighbors (
                            card_id, neighbor_card_id, similarity, is_wiktionary_syn
                        )
                        VALUES (?, ?, ?, ?)
                        """,
                        (src, dst, float(sim), int(bool(is_syn))),
                    )
                    neighbor_count += 1

            # Inflections
            for form, lemma in sorted(inflection_pairs):
                conn.execute(
                    "INSERT OR IGNORE INTO inflections (form, lemma) VALUES (?, ?)",
                    (form, lemma),
                )

            # Pseudoword lures
            lure_count = 0
            for idx, (word, source_lemma, prev_z) in enumerate(SEED_PSEUDOWORDS, start=1):
                w = word.lower()
                if w in lemmas_set:
                    raise ValueError(f"Pseudoword collides with real seed lemma: {w}")
                lure_id = f"lure_{idx:04d}_{w}"
                conn.execute(
                    """
                    INSERT INTO pseudowords (lure_id, word, source_lemma, prevalence_z)
                    VALUES (?, ?, ?, ?)
                    """,
                    (lure_id, w, source_lemma.lower(), float(prev_z)),
                )
                lure_count += 1

        return {
            "cards": len(card_ids),
            "senses": sense_count,
            "card_topics": topic_count,
            "neighbors": neighbor_count,
            "inflections": len(inflection_pairs),
            "pseudowords": lure_count,
        }
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the deterministic VerbaDiei dev/test catalog.sqlite."
    )
    parser.add_argument(
        "db_path",
        nargs="?",
        default="data/catalog.sqlite",
        help="Destination path for catalog.sqlite (default: data/catalog.sqlite)",
    )
    args = parser.parse_args(argv)
    counts = build_seed_catalog(Path(args.db_path), overwrite=True)
    print(f"Built seed catalog at {args.db_path}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
