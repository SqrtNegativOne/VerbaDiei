#!/usr/bin/env python3
"""Download and verify open-source lexical datasets for VerbaDiei Pipeline v2.

Writes all downloaded and derived files into ``data/raw/`` (skipping files that
already exist and are non-empty).

Datasets:
1. Brysbaert, Martinez, & Reviriego (2025) — 417k GPT-4o Familiarity + Multilex
   (OSF c2yef, CC BY 4.0)
2. Brysbaert, Keuleers, & Mandera (2021) — L2 Non-Native English Prevalence
   Norms, 62k words (OSF gakre)
3. English Crowdsourcing Project (ECP) — Native Speaker word norms +
   stream-aggregated nonword false-alarm rates (OSF rpx87)
4. SUBTLEX-US (CDcount / Lg10CD, 74k words)
5. Brysbaert et al. (2014) Concreteness Ratings (40k words, CC BY 4.0)
6. NGSL (~2,800) & NAWL (~960) open-source core/academic wordlists
"""

from __future__ import annotations

import argparse
import io
import queue
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import httpx

USER_AGENT = "VerbaDiei-DatasetDownloader/1.0"
ECP_RAW_URL = "https://osf.io/download/6n92h/"
ECP_RAW_EXPECTED_BYTES = 1_751_699_251

DIRECT_DOWNLOADS: list[tuple[str, str]] = [
    (
        "Full_list_GPT4_familiarity_Multilex.xlsx",
        "https://osf.io/download/qazjk/",
    ),
    (
        "L2_English_prevalence_62k.xlsx",
        "https://osf.io/download/39t4w/",
    ),
    (
        "ECP_All_Native_Speakers_zRTs.xlsx",
        "https://osf.io/download/dcj8a/",
    ),
    (
        "Concreteness_ratings_Brysbaert_et_al_BRM.txt",
        "https://raw.githubusercontent.com/ArtsEngine/concreteness/master/Concreteness_ratings_Brysbaert_et_al_BRM.txt",
    ),
    (
        "ngsl.csv",
        "https://raw.githubusercontent.com/koba-ninkigumi/ngsl/master/NGSL-1.01.csv",
    ),
    (
        "nawl.csv",
        "https://raw.githubusercontent.com/koba-ninkigumi/ngsl/master/NAWL-1.0.csv",
    ),
]

SUBTLEX_ZIP_URL = (
    "https://www.ugent.be/pp/experimentele-psychologie/en/research/"
    "documents/subtlexus/subtlexus2.zip"
)
SUBTLEX_TXT_NAME = "SUBTLEXus74286wordstextversion.txt"


def download_file(client: httpx.Client, url: str, dest: Path) -> None:
    """Stream-download *url* to *dest* atomically, rejecting HTML error pages."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"SKIP (exists): {dest} ({dest.stat().st_size:,} bytes)", flush=True)
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} from {url}...", flush=True)
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        ct = resp.headers.get("content-type", "").lower()
        if "text/html" in ct:
            raise RuntimeError(f"Unexpected HTML response for {url} (content-type={ct})")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_bytes(65536):
                f.write(chunk)
    tmp.replace(dest)
    print(f"  Saved {dest} ({dest.stat().st_size:,} bytes)", flush=True)


def download_subtlex(client: httpx.Client, raw_dir: Path) -> None:
    """Download and extract SUBTLEX-US text table."""
    target = raw_dir / SUBTLEX_TXT_NAME
    if target.exists() and target.stat().st_size > 0:
        print(f"SKIP (exists): {target} ({target.stat().st_size:,} bytes)", flush=True)
        return

    zip_path = raw_dir / "subtlexus2.zip"
    download_file(client, SUBTLEX_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    zip_path.unlink(missing_ok=True)
    print(f"  Extracted {target} ({target.stat().st_size:,} bytes)", flush=True)


class _QueuedStreamReader(io.RawIOBase):
    """Thread-decoupled stream reader backed by a bounded byte-chunk queue."""

    def __init__(self, q: queue.Queue[bytes | BaseException | None]) -> None:
        self._q = q
        self._buf = bytearray()
        self._pos = 0
        self._eof = False

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        while self._pos >= len(self._buf):
            if self._eof:
                return 0
            item = self._q.get()
            if item is None:
                self._eof = True
                return 0
            if isinstance(item, BaseException):
                raise item
            self._buf = bytearray(item)
            self._pos = 0
        avail = len(self._buf) - self._pos
        n = min(len(b), avail)
        b[:n] = self._buf[self._pos : self._pos + n]
        self._pos += n
        return n


def build_ecp_nonwords(
    raw_dir: Path,
    max_compressed_mb: float | None = None,
    force: bool = False,
) -> Path:
    """Stream ECP ``raw-data.tar.gz`` and aggregate nonword false-alarm rates.

    Writes ``data/raw/ecp_nonwords.tsv`` with columns:
        spelling  nobs  n_false_alarms  false_alarm_rate  accuracy  rt_mean
    """
    dest = raw_dir / "ecp_nonwords.tsv"
    if not force and dest.exists() and dest.stat().st_size > 0:
        print(f"SKIP (exists): {dest} ({dest.stat().st_size:,} bytes)", flush=True)
        return dest

    q: queue.Queue[bytes | BaseException | None] = queue.Queue(maxsize=64)
    stop_event = threading.Event()
    stats_net = {"bytes": 0, "total": ECP_RAW_EXPECTED_BYTES}

    def _producer() -> None:
        timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
        try:
            with httpx.Client(
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": USER_AGENT},
            ) as client:
                with client.stream("GET", ECP_RAW_URL) as resp:
                    resp.raise_for_status()
                    cl = resp.headers.get("content-length")
                    if cl and cl.isdigit():
                        stats_net["total"] = int(cl)
                    for chunk in resp.iter_bytes(262144):
                        if stop_event.is_set():
                            break
                        stats_net["bytes"] += len(chunk)
                        q.put(chunk)
                        if (
                            max_compressed_mb is not None
                            and stats_net["bytes"] >= max_compressed_mb * 1e6
                        ):
                            break
            q.put(None)
        except BaseException as exc:  # noqa: BLE001
            q.put(exc)

    t_start = time.time()
    prod = threading.Thread(target=_producer, daemon=True)
    prod.start()

    # spelling (bytes) -> [nobs, n_false_alarms, rt_sum, rt_count]
    agg: dict[bytes, list[int]] = {}
    total_lines = 0
    nw_trials = 0
    last_log_t = t_start
    found_ld = False

    reader = io.BufferedReader(_QueuedStreamReader(q), buffer_size=524288)
    print(
        f"Streaming ECP raw-data.tar.gz ({ECP_RAW_EXPECTED_BYTES / 1e9:.2f} GB) "
        "to aggregate nonwords...",
        flush=True,
    )
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith("lexical-decision.csv"):
                    continue
                found_ld = True
                f = tf.extractfile(member)
                assert f is not None
                _header = f.readline()
                leftover = b""
                while True:
                    block = f.read(1 << 20)
                    if not block:
                        break
                    data = leftover + block
                    lines = data.split(b"\n")
                    leftover = lines.pop()
                    total_lines += len(lines)
                    for line in lines:
                        if b"\tN\t" not in line:
                            continue
                        parts = line.split(b"\t")
                        if len(parts) < 7 or parts[4] != b"N":
                            continue
                        acc_b = parts[6]
                        if acc_b == b"1":
                            is_fa = 0
                        elif acc_b == b"0":
                            is_fa = 1
                        else:
                            continue
                        nw_trials += 1
                        spelling = parts[3]
                        rt_b = parts[5]
                        rec = agg.get(spelling)
                        if rec is None:
                            if rt_b.isdigit():
                                agg[spelling] = [1, is_fa, int(rt_b), 1]
                            else:
                                agg[spelling] = [1, is_fa, 0, 0]
                        else:
                            rec[0] += 1
                            rec[1] += is_fa
                            if rt_b.isdigit():
                                rec[2] += int(rt_b)
                                rec[3] += 1

                    now = time.time()
                    if now - last_log_t >= 15.0:
                        dt = now - t_start
                        dl_mb = stats_net["bytes"] / 1e6
                        tot_mb = stats_net["total"] / 1e6
                        pct = 100.0 * dl_mb / max(tot_mb, 1.0)
                        rate = dl_mb / max(dt, 0.1)
                        eta = (tot_mb - dl_mb) / max(rate, 0.01)
                        print(
                            f"  [{dt:5.0f}s] {dl_mb:6.1f}/{tot_mb:.1f} MB ({pct:4.1f}%) "
                            f"@ {rate:.2f} MB/s | ETA {eta:.0f}s | "
                            f"trials={total_lines:,} nw={nw_trials:,} unique={len(agg):,}",
                            flush=True,
                        )
                        last_log_t = now
                # Done reading lexical-decision.csv; no need to drain remainder
                stop_event.set()
                break
    except (EOFError, tarfile.ReadError) as exc:
        if max_compressed_mb is None:
            raise
        print(f"  Stopped at cap ({max_compressed_mb} MB): {exc}", flush=True)
    finally:
        stop_event.set()

    if not found_ld or not agg:
        raise RuntimeError("Did not find nonword trials in ECP raw-data.tar.gz")

    tmp = dest.with_suffix(".tsv.part")
    rows = sorted(agg.items(), key=lambda kv: (-kv[1][0], kv[0]))
    with open(tmp, "w", encoding="utf-8", newline="\n") as out:
        out.write("spelling\tnobs\tn_false_alarms\tfalse_alarm_rate\taccuracy\trt_mean\n")
        for spelling_b, (nobs, n_fa, rt_sum, rt_cnt) in rows:
            sp = spelling_b.decode("utf-8", errors="replace").strip()
            if not sp:
                continue
            fa_rate = n_fa / nobs
            acc = 1.0 - fa_rate
            rt_mean = (rt_sum / rt_cnt) if rt_cnt > 0 else 0.0
            out.write(
                f"{sp}\t{nobs}\t{n_fa}\t{fa_rate:.6f}\t{acc:.6f}\t{rt_mean:.2f}\n"
            )
    tmp.replace(dest)
    dt = time.time() - t_start
    print(
        f"Saved {dest} ({dest.stat().st_size:,} bytes, {len(rows):,} unique nonwords, "
        f"{nw_trials:,} nonword trials in {dt:.1f}s)",
        flush=True,
    )
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory (default: data/raw)",
    )
    parser.add_argument(
        "--skip-ecp-nonwords",
        action="store_true",
        help="Skip streaming ECP raw-data.tar.gz to build ecp_nonwords.tsv",
    )
    parser.add_argument(
        "--force-ecp-nonwords",
        action="store_true",
        help="Rebuild ecp_nonwords.tsv even if it already exists",
    )
    parser.add_argument(
        "--ecp-max-mb",
        type=float,
        default=None,
        help="Optional compressed MB cap when streaming ECP raw-data.tar.gz (for testing)",
    )
    args = parser.parse_args(argv)

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for fname, url in DIRECT_DOWNLOADS:
            download_file(client, url, args.raw_dir / fname)
        download_subtlex(client, args.raw_dir)

    if not args.skip_ecp_nonwords:
        build_ecp_nonwords(
            args.raw_dir,
            max_compressed_mb=args.ecp_max_mb,
            force=args.force_ecp_nonwords,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
