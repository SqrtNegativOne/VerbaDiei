"""VerbaDiei Playtest Simulator & Interactive Agent-Playable CLI.

Allows both automated persona testing (feigning human ignorance at any target
vocabulary proficiency theta) and interactive card-by-card playtesting against
the real FastAPI application without ever touching the user's real profile DB.

Examples
--------
1. Automated persona simulation (Placement + 20 Study cards + quality audit):
   uv run python scripts/playtest_sim.py simulate --persona native --study-cards 20
   uv run python scripts/playtest_sim.py simulate --persona b2 --study-cards 15
   uv run python scripts/playtest_sim.py simulate --persona overclaimer --study-cards 15
   uv run python scripts/playtest_sim.py simulate --theta -0.5 --prior -0.5 --study-cards 20

2. Interactive turn-by-turn playthrough (AI agent or human playing card-by-card):
   uv run python scripts/playtest_sim.py play init --prior -1.1 --reset
   uv run python scripts/playtest_sim.py play next          # front ONLY (back hidden!)
   uv run python scripts/playtest_sim.py play flip          # reveal definition / decoy
   uv run python scripts/playtest_sim.py play grade good    # or again/hard/easy/fooled/not_fooled
   uv run python scripts/playtest_sim.py play undo
   uv run python scripts/playtest_sim.py play status
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

# Ensure backend package is importable when invoked as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from fastapi.testclient import TestClient

from verbadiei.api.app import create_app
from verbadiei.config import AppConfig


@dataclass(frozen=True)
class LearnerPersona:
    """Simulated human learner profile for feigning ignorance at a target level."""

    name: str
    description: str
    true_theta: float
    prior_guess: float | None
    tau: float = 0.5
    slip_rate: float = 0.03
    false_alarm_rate: float = 0.05


PERSONAS: dict[str, LearnerPersona] = {
    "b2": LearnerPersona(
        name="b2",
        description="Upper-intermediate (CEFR B2 / IELTS ~6.0)",
        true_theta=-2.16,
        prior_guess=-2.1,
        false_alarm_rate=0.08,
    ),
    "c1": LearnerPersona(
        name="c1",
        description="Advanced learner (CEFR C1 / IELTS ~7.5)",
        true_theta=-1.90,
        prior_guess=-1.9,
        false_alarm_rate=0.06,
    ),
    "native": LearnerPersona(
        name="native",
        description="Average adult native speaker",
        true_theta=-1.10,
        prior_guess=-1.1,
        false_alarm_rate=0.05,
    ),
    "well_read": LearnerPersona(
        name="well_read",
        description="Well-read adult / GRE verbal",
        true_theta=-0.50,
        prior_guess=-0.5,
        false_alarm_rate=0.04,
    ),
    "word_nerd": LearnerPersona(
        name="word_nerd",
        description="Lexicophile / advanced literary reader",
        true_theta=0.25,
        prior_guess=0.2,
        slip_rate=0.02,
        false_alarm_rate=0.03,
    ),
    "overclaimer": LearnerPersona(
        name="overclaimer",
        description="C1/C2 learner who overestimates level & clicks 'Knew it' on 35% of decoys",
        true_theta=-1.55,
        prior_guess=-0.3,
        slip_rate=0.02,
        false_alarm_rate=0.35,
    ),
}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _build_client(catalog_path: Path, user_db_path: Path) -> TestClient:
    cfg = AppConfig(
        data_dir=user_db_path.parent,
        catalog_db_path=catalog_path,
        user_db_path=user_db_path,
    )
    app = create_app(cfg)
    return TestClient(app)


def _format_card_front(resp: dict[str, Any]) -> str:
    status = resp.get("status")
    ctx = resp.get("context")
    if status == "pseudoword":
        return f"[{ctx.upper()} | FRONT] {resp.get('word')}"
    if status == "card":
        front = resp.get("front") or {}
        card = resp.get("card") or {}
        mode = front.get("mode", "word")
        word = front.get("display_word") or card.get("display_word") or card.get("lemma")
        pos_hint = front.get("pos_hint")
        header = f"{word} ({pos_hint})" if pos_hint else str(word)
        if mode == "sentence" and front.get("sentence"):
            return f"[{ctx.upper()} | FRONT] {header}\n    \"{front['sentence']}\""
        return f"[{ctx.upper()} | FRONT] {header}"
    return f"[{status}]"


def _format_card_back(resp: dict[str, Any]) -> str:
    status = resp.get("status")
    if status == "pseudoword":
        return (
            f"  [BACK] Made-up word! ('{resp.get('word')}')\n"
            "  Buttons: 'not_fooled' (Didn't fool me) | 'fooled' (Fooled me)"
        )
    if status != "card":
        return f"  [{status}]"
    card = resp.get("card") or {}
    ipa_raw = (card.get("ipa") or "").strip()
    ipa_fmt = f"  {ipa_raw}" if ipa_raw.startswith("/") else (f"  /{ipa_raw}/" if ipa_raw else "")
    lines = [
        f"  [BACK] {card.get('display_word')}  [{card.get('pos')}]"
        + ipa_fmt
        + f"  (z={card.get('prevalence_z'):+.2f}, imp={card.get('importance'):.3f}"
        + (f", domains={card.get('technical_domains')}" if card.get("technical_domains") else "")
        + ")"
    ]
    for idx, s in enumerate(card.get("senses") or [], 1):
        prefix = f"({s['parent_gloss']}) " if s.get("parent_gloss") else ""
        lines.append(f"    {idx}. {prefix}{s.get('gloss')}")
        if s.get("example_sentence"):
            lines.append(f"       e.g. \"{s['example_sentence']}\"")
    if card.get("notable_forms"):
        lines.append(f"    Forms: {', '.join(card['notable_forms'])}")
    if card.get("alt_spellings"):
        lines.append(f"    Alt spellings: {', '.join(card['alt_spellings'])}")
    previews = resp.get("interval_previews") or {}
    if previews:
        p_str = " | ".join(
            f"{k}: {v.get('label', '?')}" for k, v in previews.items()
        )
        lines.append(f"    Intervals: {p_str}")
    return "\n".join(lines)


def _audit_card(card: dict[str, Any], prev_lemma: str | None) -> list[str]:
    """Flag potential lexical or scheduling anomalies for playtest review."""
    flags: list[str] = []
    lemma = str(card.get("lemma") or "")
    senses = card.get("senses") or []
    gloss0 = str(senses[0].get("gloss") or "") if senses else ""
    if len(lemma) < 3:
        flags.append("SHORT(<3)")
    if prev_lemma and lemma == prev_lemma:
        flags.append("BACK-TO-BACK-LEMMA")
    low_g = gloss0.lower()
    if low_g.startswith(("alternative form of ", "alternative spelling of ", "alternative letter-case ")):
        flags.append("UNRESOLVED-ALT-STUB")
    if not senses:
        flags.append("EMPTY-SENSES")
    return flags


def run_simulation(args: argparse.Namespace) -> int:
    persona = PERSONAS[args.persona]
    true_theta = args.theta if args.theta is not None else persona.true_theta
    prior_guess = (
        None
        if args.skip_prior
        else (args.prior if args.prior is not None else persona.prior_guess)
    )
    slip = args.slip if args.slip is not None else persona.slip_rate
    fa_rate = args.false_alarm if args.false_alarm is not None else persona.false_alarm_rate
    rng = random.Random(args.seed)

    catalog_path = Path(args.catalog).resolve()
    if not catalog_path.is_file():
        print(f"ERROR: Catalog not found at {catalog_path}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="verbadiei_playtest_") as td:
        user_db = Path(td) / "playtest_user.sqlite"
        with _build_client(catalog_path, user_db) as client:
            if args.domains:
                client.patch(
                    "/api/settings",
                    json={"allowed_technical_domains": args.domains},
                )

            prior_resp = client.post(
                "/api/placement/prior",
                json={"theta_guess": prior_guess},
            )
            prior_resp.raise_for_status()
            p_data = prior_resp.json()

            print("=" * 76)
            print(
                f"PLAYTEST SIMULATION: persona={persona.name} "
                f"(true_theta={true_theta:+.2f}, prior={prior_guess}, "
                f"slip={slip:.2f}, false_alarm={fa_rate:.2f}, seed={args.seed})"
            )
            print(f"Initial posterior: theta={p_data['theta_mean']:+.2f} +/- {p_data['theta_sd']:.2f}")
            print("=" * 76)

            # --- Phase 1: Calibration ---
            print("\n--- PHASE 1: CALIBRATION ---")
            cal_real = 0
            cal_pw = 0
            cal_fooled = 0
            prev_lemma: str | None = None
            anomalies: list[str] = []

            for step in range(1, args.max_placement + 1):
                nxt = client.get("/api/next-card").json()
                status = nxt["status"]
                if nxt["context"] != "placement" or status in ("done", "empty"):
                    break

                if status == "pseudoword":
                    cal_pw += 1
                    fooled = rng.random() < fa_rate
                    if fooled:
                        cal_fooled += 1
                    gr = client.post(
                        "/api/grade",
                        json={
                            "kind": "pseudoword",
                            "lure_id": nxt["lure_id"],
                            "fooled": fooled,
                            "duration_ms": rng.randint(1200, 3200),
                        },
                    ).json()
                    verdict = "FOOLED" if fooled else "caught"
                    print(
                        f"  [{step:2d}] DECOY '{nxt['word']:16s}' -> {verdict:6s} | "
                        f"theta={gr['theta_mean']:+.2f} +/- {gr['theta_sd']:.2f}, g={gr['guess_g']:.3f}"
                    )
                    if gr["placement_complete"]:
                        break
                    continue

                card = nxt["card"]
                cal_real += 1
                d_w = -float(card["prevalence_z"])
                p_know = _sigmoid((true_theta - d_w) / persona.tau)
                p_pass = fa_rate + (1.0 - fa_rate - slip) * p_know
                knew = rng.random() < p_pass
                rating = "good" if knew else "again"
                flags = _audit_card(card, prev_lemma)
                if flags:
                    anomalies.append(f"cal#{step} {card['card_id']}: {','.join(flags)}")
                prev_lemma = card["lemma"]

                gr = client.post(
                    "/api/grade",
                    json={
                        "kind": "card",
                        "card_id": card["card_id"],
                        "rating": rating,
                        "duration_ms": rng.randint(1500, 4500),
                        "context": "placement",
                    },
                ).json()
                gloss0 = (card["senses"][0]["gloss"] if card["senses"] else "")[:58]
                flag_txt = f"  !! {','.join(flags)}" if flags else ""
                print(
                    f"  [{step:2d}] {card['display_word']:16s} ({card['pos']:4s}, z={card['prevalence_z']:+.2f}) "
                    f"p={p_know:.2f} -> {'KNEW  ' if knew else 'NOIDEA'} | "
                    f"theta={gr['theta_mean']:+.2f} +/- {gr['theta_sd']:.2f} | {gloss0}{flag_txt}"
                )
                if gr["placement_complete"]:
                    break

            # Complete post-placement setup so Study proceeds
            client.patch("/api/settings", json={"post_placement_setup_done": True})
            level = client.get("/api/level").json()
            print(
                f"\nCalibration finished in {cal_real} real + {cal_pw} decoys ({cal_fooled} fooled). "
                f"Estimated theta={level['theta_mean']:+.2f} +/- {level['theta_sd']:.2f} "
                f"(true={true_theta:+.2f}, err={level['theta_mean'] - true_theta:+.2f}) | "
                f"Est. vocab ~{level['estimated_vocab_size']:,} ({level['tier_title']})"
            )

            # --- Phase 2: Study ---
            print(f"\n--- PHASE 2: STUDY ({args.study_cards} cards) ---")
            study_cards_seen = 0
            study_knew = 0
            prev_lemma = None

            for step in range(1, args.study_cards + 1):
                nxt = client.get("/api/next-card", params={"extra": True}).json()
                if nxt["status"] != "card":
                    print(f"  [{step:2d}] Study stopped with status={nxt['status']}")
                    break
                card = nxt["card"]
                front = nxt.get("front") or {}
                study_cards_seen += 1
                d_w = -float(card["prevalence_z"])
                p_know = _sigmoid((true_theta - d_w) / persona.tau)
                p_pass = fa_rate * 0.3 + (1.0 - fa_rate * 0.3 - slip) * p_know
                knew = rng.random() < p_pass
                if knew:
                    study_knew += 1
                rating = "good" if knew else "again"
                flags = _audit_card(card, prev_lemma)
                if flags:
                    anomalies.append(f"study#{step} {card['card_id']}: {','.join(flags)}")
                prev_lemma = card["lemma"]

                gr = client.post(
                    "/api/grade",
                    json={
                        "kind": "card",
                        "card_id": card["card_id"],
                        "rating": rating,
                        "duration_ms": rng.randint(2500, 7500),
                        "context": "study",
                    },
                ).json()
                pos_hint = f"[{front['pos_hint']}]" if front.get("pos_hint") else ""
                gloss0 = (card["senses"][0]["gloss"] if card["senses"] else "")[:64]
                flag_txt = f"  !! {','.join(flags)}" if flags else ""
                print(
                    f"  [{step:2d}] {card['display_word']:16s} {pos_hint:6s} "
                    f"({card['pos']:4s}, z={card['prevalence_z']:+.2f}, imp={card['importance']:.3f}) "
                    f"p={p_know:.2f} -> {rating:5s} | {gloss0}{flag_txt}"
                )

            summary = client.get("/api/stats/session-summary").json()
            print("\n" + "=" * 76)
            print(
                f"SUMMARY: study_cards={study_cards_seen}, knew_rate="
                f"{(study_knew / max(study_cards_seen, 1)):.0%} (ideal frontier ~30-45%), "
                f"final_theta={summary['level']['theta_mean']:+.2f}, "
                f"anomalies={len(anomalies)}"
            )
            if anomalies:
                print("ANOMALIES FLAGGED:")
                for a in anomalies:
                    print(f"  - {a}")
            print("=" * 76)

    return 0


def run_interactive(args: argparse.Namespace) -> int:
    catalog_path = Path(args.catalog).resolve()
    user_db = Path(args.db).resolve()
    if not catalog_path.is_file():
        print(f"ERROR: Catalog not found at {catalog_path}", file=sys.stderr)
        return 1

    action = args.play_action
    if action == "init":
        if args.reset and user_db.exists():
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(user_db) + suffix)
                if p.exists():
                    p.unlink()
        user_db.parent.mkdir(parents=True, exist_ok=True)
        with _build_client(catalog_path, user_db) as client:
            resp = client.post(
                "/api/placement/prior",
                json={"theta_guess": args.prior},
            ).json()
            if args.domains:
                client.patch(
                    "/api/settings",
                    json={"allowed_technical_domains": args.domains},
                )
            if args.as_json:
                print(json.dumps(resp, indent=2))
            else:
                print(
                    f"Playtest DB ready at {user_db} | "
                    f"theta={resp['theta_mean']:+.2f} +/- {resp['theta_sd']:.2f}"
                )
        return 0

    with _build_client(catalog_path, user_db) as client:
        if action == "next":
            resp = client.get("/api/next-card", params={"extra": args.extra}).json()
            if args.as_json:
                # Hide back senses in JSON front view so an agent can genuinely feign ignorance!
                front_only = {
                    "status": resp["status"],
                    "context": resp["context"],
                    "is_new": resp["is_new"],
                    "card_id": resp["card"]["card_id"] if resp.get("card") else None,
                    "lure_id": resp.get("lure_id"),
                    "word": resp.get("word"),
                    "front": resp.get("front"),
                    "placement_progress": resp.get("placement_progress"),
                    "study_progress": resp.get("study_progress"),
                    "needs_post_placement_setup": resp.get("needs_post_placement_setup"),
                }
                print(json.dumps(front_only, indent=2))
            else:
                print(_format_card_front(resp))
                if resp.get("needs_post_placement_setup"):
                    print("  (Calibration complete! Run `play start-study` to begin Study.)")
        elif action == "flip":
            resp = client.get("/api/next-card", params={"extra": args.extra}).json()
            if args.as_json:
                print(json.dumps(resp, indent=2))
            else:
                print(_format_card_front(resp))
                print(_format_card_back(resp))
        elif action == "start-study":
            resp = client.patch(
                "/api/settings",
                json={"post_placement_setup_done": True},
            ).json()
            if args.as_json:
                print(json.dumps(resp, indent=2))
            else:
                lp = resp["level_profile"]
                print(
                    f"Study phase started! Level: {lp['tier_title']} "
                    f"(theta={lp['theta_mean']:+.2f}, ~{lp['estimated_vocab_size']:,} words)"
                )
        elif action == "grade":
            if not args.rating:
                print("ERROR: Provide rating (again|hard|good|easy|fooled|not_fooled)", file=sys.stderr)
                return 2
            cur = client.get("/api/next-card", params={"extra": args.extra}).json()
            if cur["status"] == "pseudoword":
                if args.rating not in ("fooled", "not_fooled"):
                    print(
                        "ERROR: Current card is a pseudoword; grade with 'fooled' or 'not_fooled'.",
                        file=sys.stderr,
                    )
                    return 2
                payload = {
                    "kind": "pseudoword",
                    "lure_id": cur["lure_id"],
                    "fooled": args.rating == "fooled",
                    "duration_ms": 2500,
                }
            elif cur["status"] == "card":
                if args.rating not in ("again", "hard", "good", "easy"):
                    print(
                        "ERROR: Current card is a real word; grade with again|hard|good|easy.",
                        file=sys.stderr,
                    )
                    return 2
                payload = {
                    "kind": "card",
                    "card_id": cur["card"]["card_id"],
                    "rating": args.rating,
                    "duration_ms": 3000,
                    "context": cur["context"],
                }
            else:
                print(f"Nothing to grade (status={cur['status']}).")
                return 0
            res = client.post("/api/grade", json=payload).json()
            if args.as_json:
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"Graded '{args.rating}' -> theta={res['theta_mean']:+.2f} +/- {res['theta_sd']:.2f}, "
                    f"g={res['guess_g']:.3f}, placement_complete={res['placement_complete']}"
                )
        elif action == "undo":
            res = client.post("/api/undo").json()
            print(json.dumps(res, indent=2) if args.as_json else f"Undo: {res}")
        elif action == "redo":
            res = client.post("/api/redo").json()
            print(json.dumps(res, indent=2) if args.as_json else f"Redo: {res}")
        elif action == "status":
            lvl = client.get("/api/level").json()
            nxt = client.get("/api/next-card").json()
            out = {
                "context": nxt["context"],
                "status": nxt["status"],
                "theta_mean": lvl["theta_mean"],
                "theta_sd": lvl["theta_sd"],
                "estimated_vocab_size": lvl["estimated_vocab_size"],
                "tier_title": lvl["tier_title"],
                "placement_progress": nxt.get("placement_progress"),
                "study_progress": nxt.get("study_progress"),
            }
            print(json.dumps(out, indent=2))
        elif action == "repl":
            print(
                "VerbaDiei interactive REPL ready. Commands: next | flip | grade <rating> | "
                "start-study | undo | redo | status | quit",
                flush=True,
            )
            cur_resp: dict[str, Any] | None = None
            for raw_line in sys.stdin:
                parts = raw_line.strip().split()
                if not parts:
                    continue
                cmd = parts[0].lower()
                if cmd in ("quit", "exit", "q"):
                    print("Bye!", flush=True)
                    break
                if cmd == "next":
                    extra_flag = args.extra or (len(parts) > 1 and parts[1] == "extra")
                    cur_resp = client.get("/api/next-card", params={"extra": extra_flag}).json()
                    print(_format_card_front(cur_resp), flush=True)
                    if cur_resp.get("needs_post_placement_setup"):
                        print("  (Calibration complete! Type `start-study` to begin Study.)", flush=True)
                elif cmd == "flip":
                    if cur_resp is None:
                        cur_resp = client.get("/api/next-card", params={"extra": args.extra}).json()
                    print(_format_card_back(cur_resp), flush=True)
                elif cmd == "start-study":
                    resp = client.patch("/api/settings", json={"post_placement_setup_done": True}).json()
                    lp = resp["level_profile"]
                    cur_resp = None
                    print(
                        f"Study phase started! Level: {lp['tier_title']} "
                        f"(theta={lp['theta_mean']:+.2f}, ~{lp['estimated_vocab_size']:,} words)",
                        flush=True,
                    )
                elif cmd == "grade" and len(parts) >= 2:
                    rating = parts[1].lower()
                    if cur_resp is None:
                        cur_resp = client.get("/api/next-card", params={"extra": args.extra}).json()
                    if cur_resp["status"] == "pseudoword":
                        payload = {
                            "kind": "pseudoword",
                            "lure_id": cur_resp["lure_id"],
                            "fooled": rating == "fooled",
                            "duration_ms": 2500,
                        }
                    elif cur_resp["status"] == "card":
                        payload = {
                            "kind": "card",
                            "card_id": cur_resp["card"]["card_id"],
                            "rating": rating,
                            "duration_ms": 3000,
                            "context": cur_resp["context"],
                        }
                    else:
                        print(f"Nothing to grade (status={cur_resp['status']}).", flush=True)
                        continue
                    res = client.post("/api/grade", json=payload).json()
                    cur_resp = None
                    print(
                        f"Graded '{rating}' -> theta={res['theta_mean']:+.2f} +/- {res['theta_sd']:.2f}, "
                        f"g={res['guess_g']:.3f}, placement_complete={res['placement_complete']}",
                        flush=True,
                    )
                elif cmd == "undo":
                    cur_resp = None
                    print(f"Undo: {client.post('/api/undo').json()}", flush=True)
                elif cmd == "redo":
                    cur_resp = None
                    print(f"Redo: {client.post('/api/redo').json()}", flush=True)
                elif cmd == "status":
                    lvl = client.get("/api/level").json()
                    nxt = client.get("/api/next-card").json()
                    print(
                        f"ctx={nxt['context']} status={nxt['status']} "
                        f"theta={lvl['theta_mean']:+.2f}+/-{lvl['theta_sd']:.2f} "
                        f"vocab~{lvl['estimated_vocab_size']:,} ({lvl['tier_title']})",
                        flush=True,
                    )
                else:
                    print(f"Unknown command: {raw_line.strip()}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="VerbaDiei Playtest Simulator & Interactive Agent-Playable CLI"
    )
    parser.add_argument(
        "--catalog",
        default="data/catalog.sqlite",
        help="Path to catalog.sqlite (default: data/catalog.sqlite)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sim = sub.add_parser("simulate", help="Run an automated simulated-human playthrough")
    sim.add_argument(
        "--persona",
        choices=sorted(PERSONAS.keys()),
        default="native",
        help="Built-in simulated learner persona (default: native)",
    )
    sim.add_argument("--theta", type=float, default=None, help="Override true learner theta")
    sim.add_argument("--prior", type=float, default=None, help="Override onboarding slider guess")
    sim.add_argument("--skip-prior", action="store_true", help="Skip onboarding slider")
    sim.add_argument("--slip", type=float, default=None, help="Override slip rate")
    sim.add_argument("--false-alarm", type=float, default=None, help="Override decoy false-alarm rate")
    sim.add_argument("--max-placement", type=int, default=45, help="Max placement cards")
    sim.add_argument("--study-cards", type=int, default=20, help="Number of Study cards to play")
    sim.add_argument("--domains", nargs="*", default=None, help="Optional enabled technical domains")
    sim.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")

    play = sub.add_parser("play", help="Interactive card-by-card playtest (front hidden until flip)")
    play.add_argument(
        "play_action",
        choices=["init", "next", "flip", "grade", "start-study", "undo", "redo", "status", "repl"],
    )
    play.add_argument("rating", nargs="?", default=None, help="Rating for 'grade'")
    play.add_argument(
        "--db",
        default="data/playtest_user.sqlite",
        help="Isolated playtest SQLite path (never touches data/user.sqlite)",
    )
    play.add_argument("--prior", type=float, default=None, help="Prior guess for 'init'")
    play.add_argument("--reset", action="store_true", help="Reset playtest DB on 'init'")
    play.add_argument("--domains", nargs="*", default=None, help="Opt-in technical domains on 'init'")
    play.add_argument("--extra", action="store_true", help="Bypass daily cap when fetching next card")
    play.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    args = parser.parse_args(argv)
    if args.cmd == "simulate":
        return run_simulation(args)
    return run_interactive(args)


if __name__ == "__main__":
    raise SystemExit(main())
