"""Run or inspect the fixed 100k-article / 30k-dialogue bilingual Terra augmentation."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from spp_mvp.data import write_file

ROOT = Path(__file__).resolve().parents[1]
MODEL_REV = "1b7276176e564fc0cc7d7c3b991a8d653c8b8792"
EN_REV = "e58199cdd52438d94405df1a4d8630cc5f13bf84"
FR_REV = "146690ef88e86e6d728a03ea6f6d85037d8cf9fa"
LANES = ("articles", "instructions", "safety", "chats")
BENIGN = "safety-benign"
ARTICLES_REMAINING = "articles-remaining"
BASE = ["uv", "run", "--no-sync", "python", "-u", "-m"]
DATA = "spp_mvp.data"
SAFETY = "spp_mvp.safety_prompts"
PAIRS = "spp_mvp.wildchat_pairs"
VERIFY = "spp_mvp.verify_augmentation"
RECONCILE = "spp_mvp.reconcile_reflections"


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def json_at(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save_json(path, value):
    write_file(path, [json.dumps(value, ensure_ascii=False, indent=2) + "\n"])


def query(path, sql):
    if not path.exists():
        return []
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    ) as db:
        try:
            return db.execute(sql).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return []
            raise


def article_round(run):
    rounds = {
        int(p.name[6:]): p
        for p in (run / "article-rounds").glob("round-*")
        if p.name[6:].isdecimal() and p.is_dir()
    }
    return (rounds[max(rounds)], max(rounds)) if rounds else (run, 0)


def article_counts(folder):
    db = folder / "reflections/.bilingual.sqlite3"
    return dict(
        query(
            db,
            "SELECT 'accepted',COUNT(*) FROM reflections UNION ALL SELECT 'refused',COUNT(*) FROM refusals",
        )
    )


def argv_lane(argv, cwd, run):
    """Match exact Python module, action and resolved data directory."""
    if not argv or not Path(argv[0]).name.startswith("python"):
        return None
    if "-m" in argv:
        args = argv[argv.index("-m") + 1 :]
    else:
        scripts = [i for i, a in enumerate(argv[1:], 1) if a.endswith(".py")]
        if len(scripts) != 1:
            return None
        i = scripts[0]
        name = Path(argv[i]).name
        if (
            re.fullmatch(r"terra-diagnostic-[\w-]+\.py", name)
            and "--arm" in argv
            and "bilingual" in argv
        ):
            args = [DATA, *argv[i + 1 :]]
        elif re.fullmatch(r"terra-safety-diagnostic-[\w-]+\.py", name):
            args = [SAFETY, *argv[i + 1 :]]
        else:
            return None
    if len(args) < 2 or args[0] not in (DATA, RECONCILE, SAFETY, PAIRS, VERIFY):
        return None
    module, command = args[:2]
    opt = "--safety-dir" if module == SAFETY else "--run-dir"
    value = next(
        (a.removeprefix(opt + "=") for a in args if a.startswith(opt + "=")), None
    )
    if value is None and opt in args and args.index(opt) + 1 < len(args):
        value = args[args.index(opt) + 1]
    if not value:
        return None
    directory = (cwd / value).resolve()
    if module == SAFETY:
        if directory != run / "safety-v2" or command not in {
            "sample",
            "screen",
            "translate",
        }:
            return None
        lane = (
            BENIGN if command == "translate" and "--benign-only" in args else "safety"
        )
        return lane, module, command
    if directory != run and not directory.is_relative_to(run / "article-rounds"):
        return None
    if module == PAIRS:
        lane = (
            "instructions"
            if command == "instructions" or "--instructions-only" in args
            else "chats"
        )
    elif module == VERIFY and "--chats-per-language" in args:
        lane = "chats"
    elif module == DATA and command == "generate" and "--article-quarantine-root" in args:
        lane = ARTICLES_REMAINING
    else:
        lane = "articles"
    if module in (RECONCILE, VERIFY):
        command = module.rsplit(".", 1)[-1]
    return lane, module, command


def active_processes(run):
    output = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            argv = (
                (proc / "cmdline")
                .read_bytes()
                .decode(errors="replace")
                .rstrip("\0")
                .split("\0")
            )
            hit = argv_lane(argv, (proc / "cwd").resolve(strict=True), run)
            if hit:
                entry = {
                    "pid": int(proc.name),
                    "lane": hit[0],
                    "module": hit[1],
                    "action": hit[2],
                }
                stderr = (proc / "fd/2").resolve()
                if stderr.is_relative_to(run / "logs") and stderr.is_file():
                    entry["log"] = str(stderr)
                output.append(entry)
        except (OSError, RuntimeError):
            continue  # The process may already have exited.
    return output


def status(run):
    folder, index = article_round(run)
    safety = run / "safety-v2"
    chat = run / "wildchat"
    active = active_processes(run)
    stats = {
        "run_dir": str(run),
        "time": now(),
        "active_children": active,
        "articles": {
            "target": 100_000,
            "target_reflections": 10_000,
            "round": index,
            "directory": str(folder),
            "sample_published": (run / "candidates.metadata.json").is_file(),
            "prepared": json_at(folder / "corpus.metadata.json").get(
                "annotation_summary", {}
            ),
            "reflections": article_counts(folder),
        },
        "safety": {
            "target_translations": 1500,
            "drawn": sum(
                json_at(safety / "draw.metadata.json").get("draw_counts", {}).values()
            ),
            "screened": dict(
                query(
                    safety / "screen.sqlite",
                    "SELECT eligibility,COUNT(*) FROM labels GROUP BY eligibility",
                )
            ),
            "translations": dict(
                query(
                    safety / "translations.sqlite",
                    "SELECT COALESCE(rejection,'accepted'),COUNT(*) FROM results GROUP BY rejection",
                )
            ),
            "safety_pool_published": (safety / "safety.metadata.json").exists(),
        },
        "chats": {
            "target": 30_000,
            "instruction_pool": 2
            * json_at(chat / "instruction-originals.metadata.json").get(
                "per_language", 0
            ),
        },
    }
    for pool in ("instruction", "safety"):
        stats["chats"][pool + "_rewrites"] = dict(
            query(
                chat / f"{pool}-progress.sqlite3",
                "SELECT status,COUNT(*) FROM replies GROUP BY status",
            )
        )
    stats["runner"] = {
        lane: json_at(run / ".production" / (lane + ".json"))
        for lane in (*LANES, BENIGN, ARTICLES_REMAINING)
    }
    stats["http_403_stops"] = [
        {"lane": lane, "action": action, "log": str(evidence)}
        for lane, action in FORBIDDEN_LOGS
        if (evidence := forbidden_evidence(run, lane, action))
    ]
    stats["safety"]["selection_published"] = (
        safety / "selection.metadata.json"
    ).is_file()
    stats["chats"]["published"] = {
        name: (chat / f"{name}.metadata.json").is_file()
        for name in ("instruction-guided", "baseline", "challenger")
    }
    for lane, record in stats["runner"].items():
        lock_path = run / ".production" / (lane + ".lock")
        if (
            record.get("state") in {"running", "waiting_for_existing_stage"}
            and lock_path.exists()
        ):
            with lock_path.open() as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                record["state"] = "interrupted"
    if any(p["module"] == DATA and p["action"] == "sample" for p in active):
        stats["articles"]["sampling_temporary_bytes"] = sum(
            p.stat().st_size for p in run.glob("tmp*") if p.is_file()
        )
    return stats


@contextmanager
def lane_lock(run, lane):
    directory = run / ".production"
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / (lane + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another production runner owns {lane}; use status to inspect it."
            ) from exc
        yield


def limited_log(path, offset=0):
    if not path or not path.exists():
        return False
    with path.open("rb") as f:
        f.seek(max(offset, path.stat().st_size - 16_384))
        tail = f.read().decode(errors="replace")
    return any(
        x in tail
        for x in (
            "CodexQuotaError:",
            "CodexAuthError:",
            "Codex usage or rate limit reached",
            "Codex authentication or model access failed",
        )
    )


# These filenames belong to single actions. The production supervisor's shared
# lane log, in contrast, has an explicit command header for each action.
FORBIDDEN_LOGS = {
    ("articles", "generate"): ("fineweb-generation.log", "fineweb-transport.log"),
    (ARTICLES_REMAINING, "generate"): (),
    ("instructions", "generate"): ("wildchat-generation.log",),
    ("safety", "screen"): ("safety-screen.log", "safety-transport.log"),
    ("safety", "translate"): ("safety-translation-check.log", "safety-translation.log"),
    (BENIGN, "translate"): ("production-safety-benign.log",),
    ("chats", "generate-safety-en"): ("en-safety-replies.log",),
    ("chats", "generate"): (),
}
FORBIDDEN = re.compile(
    r"\b(?:HTTP(?:/[\d.]+)?[\s:=]+403|status(?: code)?[\s:=]+403|403 forbidden)\b",
    re.IGNORECASE,
)


def log_lines(path, *, action=None, offset=0):
    """Yield only the requested command's output, including when an offset splits its section."""
    if not path.is_file():
        return
    active = action is None
    with path.open("rb") as stream:
        if not action:
            stream.seek(offset)
        for line in stream:
            text = line.decode(errors="replace")
            if action and text.startswith("[") and "] uv run " in text:
                words = shlex.split(text.split("] ", 1)[1])
                active = (
                    words[: len(BASE)] == BASE
                    and len(words) >= len(BASE) + 2
                    and words[len(BASE)] in {DATA, SAFETY, PAIRS}
                    and words[len(BASE) + 1] == action
                )
                continue
            if active and stream.tell() > offset:
                yield text


def contains_403(path, *, action=None, offset=0):
    return any(
        FORBIDDEN.search(text)
        or (
            text.startswith("Transport markers:")
            and "'403'" in text
            and "'forbidden'" in text
        )
        or re.search(r"\bhttp=(?:\d{3},)*403\b", text, re.IGNORECASE)
        for text in log_lines(path, action=action, offset=offset)
    )


def forbidden_evidence(run, lane, action):
    pair = lane, action
    if pair not in FORBIDDEN_LOGS:
        return None
    if pair == (ARTICLES_REMAINING, "generate"):
        from spp_mvp.article_quarantine import incident_marker, incident_rows

        count = len(incident_rows(run))
        for i in range(count + 1, 0, -1):
            marker = incident_marker(run, i)
            if marker.is_file():
                return marker
    marker = run / ".production" / f"denied-{lane}-{action}.json"
    if marker.is_file():
        return marker
    logs = run / "logs"
    for name in FORBIDDEN_LOGS[pair]:
        if contains_403(logs / name):
            return logs / name
    combined = logs / f"production-{lane}.log"
    return combined if contains_403(combined, action=action) else None


class AccessDenied(RuntimeError):
    """This exact operation encountered HTTP 403. It cannot be retried."""


class ArticleTransientError(RuntimeError):
    """A scoped article worker exhausted a known temporary transport/local failure."""


ARTICLE_TEMPORARY_FAILURE = re.compile(
    r"^(?:spp_mvp\.codex_teacher\._TransientCodexError: |"
    r"spp_mvp\.codex_teacher\.CodexTeacherError: Codex annotation timed out\.$|"
    r"sqlite3\.OperationalError: database is locked$|"
    r"BlockingIOError: \[Errno 11\] Resource temporarily unavailable$)"
)


WIDE_RESTRICTION = re.compile(
    r"provider_restriction=(?:workspace_policy|account|model_access|model_reroute)\b"
    r"|\b(?:workspace|organization|organisation|tenant|project)[ _-]+policy\b"
    r"|\baccount[ _-]+(?:suspended|deactivated|restricted)\b"
    r"|\b(?:not supported when using codex|invalid api key|token expired|not logged in|"
    r"reauthenticate|authentication failed|unauthorized)\b",
    re.IGNORECASE,
)


def wide_restriction(run):
    for path in (run / "logs").glob("*.log"):
        # Tracebacks quote indented source code, including the classifier's list
        # of possible errors. Do not mistake a code excerpt for a provider event.
        if any(WIDE_RESTRICTION.search(line) and (
            not line[0].isspace() or FORBIDDEN.search(line)
            or line.lstrip().startswith("Codex diagnostic category=")
        ) for line in log_lines(path)):
            return path
    return None


def verified_benign_quarantine(run):
    """Bind this separate benign-only stage to the original, still blocked operation."""
    from spp_mvp.safety_prompts import read_rows, translation_config, verified_selection

    safety = run / "safety-v2"
    log = run / "logs/production-safety.log"
    marker = run / ".production/denied-safety-translate.json"
    audit_path = safety / "translation-quarantine.json"
    try:
        audit_bytes = audit_path.read_bytes()
        audit = json.loads(audit_bytes)
        marker_bytes = marker.read_bytes()
        stop = json.loads(marker_bytes)
        length = audit["log_bytes"]
        ids = audit["excluded_ids"]
        if not (
            stop["lane"] == "safety"
            and stop["action"] == "translate"
            and stop["http_status"] == 403
            and stop["source_log"] == str(log)
            and hashlib.sha256(marker_bytes).hexdigest() == audit["marker_sha256"]
            and type(length) is int
            and 0 < length <= log.stat().st_size
            and isinstance(ids, list)
            and ids
            and all(isinstance(i, str) and i for i in ids)
            and len(ids) == len(set(ids))
        ):
            raise ValueError("Invalid quarantine marker, log length or excluded IDs")
        with log.open("rb") as stream:
            if (
                hashlib.sha256(stream.read(length)).hexdigest()
                != audit["log_prefix_sha256"]
            ):
                raise ValueError("The original denial log has changed")
        if not contains_403(log, action="translate"):
            raise ValueError("The original translation denial is missing")
        meta = verified_selection(safety)
        if (
            meta.get("selection_mode") != "freeze-approved"
            or audit["selection_sha256"] != meta["selection_sha256"]
        ):
            raise ValueError("The quarantine does not match the frozen selection")
        french = {
            r["id"]
            for r in read_rows(safety / "selection.jsonl")
            if r["target_language"] == "fr"
        }
        db = safety / "translations.sqlite"
        denied = query(
            db, "SELECT id,messages FROM results WHERE rejection='access_denied'"
        )
        config = query(db, "SELECT payload FROM config WHERE id=1")
        if (
            not set(ids) <= french
            or set(denied) != {(i, None) for i in ids}
            or len(config) != 1
            or json.loads(config[0][0]) != translation_config(meta)
        ):
            raise ValueError(
                "The translation cache does not match the recorded quarantine"
            )
        return length, hashlib.sha256(audit_bytes).hexdigest()
    except (KeyError, TypeError, OSError, ValueError, sqlite3.Error) as exc:
        raise AccessDenied(f"Unverified French translation quarantine: {exc}") from exc


class Runner:
    def __init__(self, args, lane):
        self.run, self.lane, self.wait_active, self.workers = (
            args.run_dir.resolve(),
            lane,
            args.wait_active,
            args.workers,
        )
        self.state = self.run / ".production" / (lane + ".json")
        self.finish = getattr(args, "stage", None) == "finish"
        self.log = self.run / "logs" / ("production-" + lane + ".log")
        limit = getattr(args, "limit", None)
        self.limit = 1500 if limit is None else limit
        self.restart = shlex.join(
            [
                *BASE,
                "spp_mvp.production_run",
                lane,
                "--run-dir",
                str(self.run),
                "--workers",
                str(self.workers),
                "--wait-active",
                *(["--limit", str(self.limit)] if lane == BENIGN else []),
            ]
        )

    def update(self, state, **details):
        save_json(
            self.state,
            {
                "state": state,
                "runner_pid": os.getpid(),
                "updated_at": now(),
                "restart": self.restart,
                **(
                    {
                        "scope": "Approved benign French primary rows",
                        "limit": self.limit,
                    }
                    if self.lane == BENIGN
                    else {}
                ),
                **details,
            },
        )

    def wait_external(self):
        seen, logs = set(), {}
        observed = {}
        while True:
            matches = [
                p
                for p in active_processes(self.run)
                if p["lane"] == self.lane
                or (self.lane in {"safety", BENIGN} and p["lane"] in {"safety", BENIGN})
                or (self.lane in {"articles", ARTICLES_REMAINING} and p["lane"] in {"articles", ARTICLES_REMAINING})
                or (self.lane == "chats" and p["module"] == PAIRS)
                # The full sampler and generator access the instruction pool.
                # Provisional safety workers use separate files and locks.
                or (self.lane == "instructions" and p["module"] == PAIRS
                    and p["action"] in {"sample", "generate"})
            ]
            if not matches:
                break
            pids = {p["pid"] for p in matches}
            if pids != seen:
                if not self.wait_active:
                    raise RuntimeError(
                        f"Existing {self.lane} PIDs {sorted(pids)}; pass --wait-active to adopt their work."
                    )
                self.update("waiting_for_existing_stage", children=matches)
                print(
                    f"{self.lane}: waiting for {sorted(pids)} to finish their current stage",
                    flush=True,
                )
                seen = pids
                for p in matches:
                    if "log" in p:
                        path = Path(p["log"])
                        offset = max(0, path.stat().st_size - 2048)
                        if p["lane"] == ARTICLES_REMAINING:
                            from spp_mvp.article_quarantine import (
                                CHECKPOINT,
                                CHECKPOINT_LOG,
                                reviewed_log_offset,
                            )

                            if path == self.run / CHECKPOINT_LOG and (self.run / CHECKPOINT).is_file():
                                offset = max(offset, reviewed_log_offset(self.run, json_at(self.run / CHECKPOINT)))
                        logs.setdefault(path, offset)
                        observed[path] = (p["lane"], p["action"])
            time.sleep(5)
        for path, (lane, action) in observed.items():
            scoped_action = action if path.name == f"production-{lane}.log" else None
            if contains_403(path, action=scoped_action, offset=logs[path]):
                self.stop_denied(lane, action, path)
        if seen and any(limited_log(path, start) for path, start in logs.items()):
            raise RuntimeError(
                "Existing job stopped on a Codex quota or authentication error; resume after capacity or access is restored"
            )
        if self.finish:
            # An older CLI can hide the provider error behind a generic transport
            # exception. Never let a waiting supervisor resubmit an unverified failure.
            for path, start in logs.items():
                with path.open("rb") as stream:
                    stream.seek(max(start, path.stat().st_size - 16_384))
                    tail = stream.read().decode(errors="replace")
                if (
                    "Traceback (most recent call last)" in tail
                    and "CodexTeacherError:" in tail
                ):
                    raise RuntimeError(
                        f"Adopted generation failed without a verified provider outcome; inspect {path}"
                    )

    def stop_denied(self, lane, action, path, *, also_rate_limited=False):
        marker = self.run / ".production" / f"denied-{lane}-{action}.json"
        if (lane, action) == (ARTICLES_REMAINING, "generate"):
            from spp_mvp.article_quarantine import (
                CHECKPOINT,
                incident_marker,
                incident_rows,
            )

            if path.parent == self.run / ".production":
                marker = path
            elif (self.run / CHECKPOINT).is_file():
                marker = incident_marker(self.run, len(incident_rows(self.run)) + 1)
        if not marker.exists():
            save_json(
                marker,
                {
                    "lane": lane,
                    "action": action,
                    "http_status": 403,
                    "detected_at": now(),
                    "source_log": str(path),
                    **({"also_rate_limited": True} if also_rate_limited else {}),
                },
            )
        raise AccessDenied(
            f"HTTP 403 stopped {lane} {action}; no further calls for this operation. Evidence: {path}"
            + (" A separate request-rate limit was also observed." if also_rate_limited else "")
        )

    def step(self, module, *args):
        from spp_mvp.article_capacity import ArticleRateCooldown

        self.wait_external()
        action = args[0]
        while True:
            try:
                if (evidence := forbidden_evidence(self.run, self.lane, action)) and not (
                    self.translating_after_quarantine(module, args, evidence)
                    or self.articles_after_checkpoint(module, args, evidence)
                ):
                    self.stop_denied(self.lane, action, evidence)
                break
            except ArticleRateCooldown as exc:
                self.update("rate_limited", resume_at=exc.until)
                time.sleep(min(60, max(0, exc.until - time.time())))
        if self.lane == BENIGN:
            if (
                module != SAFETY
                or args != self.benign_args()
                or not 1 <= self.limit <= 1500
            ):
                raise AccessDenied(
                    "The safety-benign stage accepts only a limited benign-only translation."
                )
            self.check_benign_access()
        command = [*BASE, module, *map(str, args)]
        self.update("running", command=command, log=str(self.log))
        print(shlex.join(command), flush=True)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as stream:
            print(f"\n[{now()}] {shlex.join(command)}", file=stream, flush=True)
            start = stream.tell()
            proc = subprocess.run(
                command, check=False, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
            )
        if contains_403(self.log, offset=start):
            also_rate_limited = any(line.startswith(("Codex diagnostic category=rate_limit ",
                "spp_mvp.codex_teacher.CodexRateLimit:")) or (
                    line.startswith("Codex diagnostic category=quota http=429 ") and "too many requests" in line
                ) for line in log_lines(self.log,offset=start))
            self.stop_denied(self.lane, action, self.log, also_rate_limited=also_rate_limited)
        if proc.returncode:
            if self.lane == ARTICLES_REMAINING and module == DATA and action == "generate":
                from spp_mvp.article_quarantine import check_article_quota

                if not any("CodexAuthError:" in line for line in log_lines(self.log, offset=start)):
                    try:
                        folder = Path(args[args.index("--run-dir")+1]) if "--run-dir" in args else self.run
                        check_article_quota(self.run,start,folder=folder)
                    except ArticleRateCooldown as exc:
                        raise ArticleTransientError(str(exc)) from exc
                    except ValueError as exc:
                        raise RuntimeError(str(exc)) from exc
            if limited_log(self.log, start):
                raise RuntimeError(
                    f"Codex quota or access interrupted {self.lane}; resume after restoration. See {self.log}"
                )
            if self.lane == ARTICLES_REMAINING and module == DATA and action == "generate" and any(
                ARTICLE_TEMPORARY_FAILURE.match(line.rstrip()) for line in log_lines(self.log, offset=start)
            ):
                raise ArticleTransientError(f"Temporary article worker failure; resume the saved checkpoint. See {self.log}")
            raise subprocess.CalledProcessError(proc.returncode, command)

    def articles_after_checkpoint(self, module, args, evidence):
        from spp_mvp.article_quarantine import (
            CHECKPOINT,
            CHECKPOINT_LOG,
            CHECKPOINT_MARKER,
            check_article_quota,
            incident_marker,
            incident_rows,
            reviewed_log_offset,
        )

        if self.lane != ARTICLES_REMAINING:
            return False
        count = len(incident_rows(self.run))
        approved_marker = incident_marker(self.run,count) if count else self.run / CHECKPOINT_MARKER
        if ((self.lane, module, args[0]) != (ARTICLES_REMAINING, DATA, "generate")
                or evidence != approved_marker
                or not (self.run / CHECKPOINT).exists()
                or "--article-quarantine-root" not in args
                or args[args.index("--article-quarantine-root") + 1] != self.run):
            return False
        boundary = reviewed_log_offset(self.run, json_at(self.run / CHECKPOINT))
        path = self.run / CHECKPOINT_LOG
        if contains_403(path, action="generate", offset=boundary):
            self.stop_denied(ARTICLES_REMAINING, "generate", path)
        self.check_remaining_articles()
        folder = Path(args[args.index("--run-dir")+1]) if "--run-dir" in args else self.run
        check_article_quota(self.run, boundary, folder=folder)
        return True

    def translating_after_quarantine(self, module, args, evidence):
        """Continue other frozen rows after the reviewed legacy event; keep that row excluded."""
        if (self.lane != "safety" or module != SAFETY or args[0] != "translate"
                or evidence != self.run / ".production/denied-safety-translate.json"):
            return False
        archive = self.run / "wildchat/provisional/recovered-20261203"
        if not (archive / "audit.json").is_file():
            return False
        from spp_mvp import codex_teacher, reflection_transport
        from spp_mvp.data import digest
        from spp_mvp.recover_english_safety import LOG_SHA

        audit = json_at(archive / "audit.json")
        if (audit.get("teacher_sha256") != getattr(reflection_transport, "NATIVE_RECOVERY", None)
                or audit.get("teacher_sha256") != digest(Path(codex_teacher.__file__))
                or audit.get("diagnostics_sha256") != LOG_SHA
                or digest(archive / "en-safety-replies.log") != LOG_SHA
                or forbidden_evidence(self.run, BENIGN, "translate")):
            return False
        # This checks the old French log prefix, the frozen selection and all
        # excluded IDs against the live ledger. A new denial invalidates it.
        self.check_benign_access()
        return True

    def run_articles(self):
        run = self.run
        for filename, command in (
            (
                "candidates",
                (
                    "sample",
                    "--train-per-language",
                    50000,
                    "--shard-sampling",
                    "--tokenizer-revision",
                    MODEL_REV,
                    "--en-revision",
                    EN_REV,
                    "--fr-revision",
                    FR_REV,
                ),
            ),
            ("corpus", ("prepare", "--unstratified")),
        ):
            self.wait_external()
            file = run / (filename + ".jsonl")
            meta = file.with_suffix(".metadata.json")
            if file.exists() and meta.exists():
                continue
            if file.exists() or meta.exists():
                orphan = file if file.exists() else meta
                # Retain an incomplete artifact as evidence and rebuild with its original pins.
                orphan.rename(
                    orphan.with_name(orphan.name + f".incomplete-{time.time_ns()}")
                )
            self.step(DATA, command[0], "--run-dir", run, *command[1:])
        meta = json_at(run / "corpus.metadata.json")
        counts = meta.get("annotation_summary", {})
        for lang, revision in (("en", EN_REV), ("fr", FR_REV)):
            summary = counts.get(lang, {})
            if (
                meta.get("sources", {}).get(lang, {}).get("revision") != revision
                or meta.get("tokenizer_pin") != MODEL_REV
                or (summary.get("training_docs"), summary.get("annotated_docs"))
                != (50000, 5000)
            ):
                raise ValueError(
                    "Existing corpus differs from the pinned 100k production input"
                )
        self.step(
            DATA,
            "constitutions",
            "--run-dir",
            run,
            "--llm",
            ROOT / "constitutions/llm.fr.md",
        )
        folder, index = article_round(run)
        while not (folder / "reflections/bilingual.metadata.json").exists():
            counts = article_counts(folder)
            if counts.get("refused", 0) and sum(counts.values()) == 10000:
                index += 1
                target = run / "article-rounds" / f"round-{index:04d}"
                self.step(RECONCILE, "--run-dir", folder, "--output-dir", target)
                folder = target
                continue
            try:
                continuation = self.lane == ARTICLES_REMAINING
                if continuation:
                    self.check_remaining_articles()
                self.step(
                    DATA,
                    "generate",
                    "--run-dir",
                    folder,
                    "--arm",
                    "bilingual",
                    "--backend",
                    "codex",
                    "--model",
                    "gpt-6.1-terra",
                    "--reasoning-effort",
                    "medium",
                    "--concurrency",
                    self.workers,
                    *(["--article-quarantine-root", run] if continuation else []),
                )
            except subprocess.CalledProcessError:
                counts = article_counts(folder)
                if not counts.get("refused") or sum(counts.values()) != 10000:
                    raise
        self.step(VERIFY, "--run-dir", folder, "--articles-per-language", 50000)
        return str(folder)

    def check_remaining_articles(self):
        from spp_mvp.article_quarantine import AUDIT, LOG, MARKER
        from spp_mvp.data import digest

        audit = json_at(self.run / AUDIT)
        if (not audit or audit.get("log_sha256") != digest(self.run / LOG)
                or audit.get("marker_sha256") != digest(self.run / MARKER)):
            raise AccessDenied("Missing or inconsistent original article quarantine")
        for name in ("fineweb-generation.log", "production-articles.log"):
            path = self.run / "logs" / name
            if contains_403(path, action="generate" if name.startswith("production-") else None):
                self.stop_denied(ARTICLES_REMAINING, "generate", path)
        if path := wide_restriction(self.run):
            self.stop_denied(ARTICLES_REMAINING, "generate", path)

    def run_articles_remaining(self):
        self.check_remaining_articles()
        return self.run_articles()

    def run_instructions(self):
        if (self.run / "wildchat/instruction-guided.metadata.json").is_file():
            from spp_mvp.wildchat_pairs import read_metadata

            read_metadata(self.run / "wildchat/instruction-guided.jsonl")
            return
        self.step(PAIRS, "instructions", "--run-dir", self.run, "--per-language", 13500)
        self.step(
            PAIRS,
            "generate",
            "--run-dir",
            self.run,
            "--instructions-only",
            "--workers",
            self.workers,
        )

    def run_safety(self):
        from spp_mvp.safety_prompts import safety_provenance, verified_selection

        safety = self.run / "safety-v2"
        if (safety / "safety.metadata.json").is_file():
            safety_provenance(safety)
            return
        if (safety / "selection.metadata.json").is_file():
            verified_selection(safety)
        elif self.finish:
            raise RuntimeError(
                "A verified safety selection is required for finish. This driver does not run safety screening"
            )
        else:
            self.step(SAFETY, "sample", "--safety-dir", safety, "--per-language", 1500)
            self.step(
                SAFETY, "screen", "--safety-dir", safety, "--workers", self.workers
            )
        self.step(
            SAFETY, "translate", "--safety-dir", safety, "--workers", self.workers
        )

    def benign_args(self):
        return (
            "translate",
            "--safety-dir",
            self.run / "safety-v2",
            "--benign-only",
            "--limit",
            self.limit,
            "--workers",
            self.workers,
        )

    def check_benign_access(self):
        length, audit_sha = verified_benign_quarantine(self.run)
        logs = self.run / "logs"
        original = logs / "production-safety.log"
        if contains_403(original, action="translate", offset=length):
            self.stop_denied(BENIGN, "translate", original)
        for name in FORBIDDEN_LOGS["safety", "translate"]:
            if contains_403(logs / name):
                self.stop_denied(BENIGN, "translate", logs / name)
        if path := wide_restriction(self.run):
            self.stop_denied(BENIGN, "translate", path)
        pinned = self.run / ".production/safety-benign-quarantine.json"
        if pinned.exists():
            if json_at(pinned).get("quarantine_sha256") != audit_sha:
                raise AccessDenied(
                    "The quarantine used for the initial benign translation stage changed."
                )
        else:
            save_json(pinned, {"quarantine_sha256": audit_sha})

    def run_safety_benign(self):
        self.step(SAFETY, *self.benign_args())
        return "Partial French translations of approved benign primary rows in safety-v2/translations.sqlite"

    def run_chats(self):
        if chats_published(self.run):
            self.step(VERIFY, "--run-dir", self.run, "--chats-per-language", 15000)
            return str(self.run / "wildchat")
        safety = self.run / "safety-v2"
        if not (safety / "safety.metadata.json").exists():
            raise ValueError("Complete the safety stage first")
        if not (self.run / "wildchat/instruction-guided.metadata.json").exists():
            raise ValueError("Complete the instructions stage first")
        self.step(
            PAIRS,
            "sample",
            "--run-dir",
            self.run,
            "--per-language",
            15000,
            "--safety-dir",
            safety,
        )
        self.step(
            PAIRS,
            "generate",
            "--run-dir",
            self.run,
            "--safety-dir",
            safety,
            "--workers",
            self.workers,
        )
        self.step(VERIFY, "--run-dir", self.run, "--chats-per-language", 15000)
        return str(self.run / "wildchat")

    def execute(self):
        with lane_lock(self.run, self.lane):
            try:
                self.wait_external()
                output = getattr(self, "run_" + self.lane.replace("-", "_"))()
            except AccessDenied as exc:
                self.update("access_denied", reason=str(exc), restart=None)
                print(str(exc), file=sys.stderr, flush=True)
                raise
            except (
                OSError,
                ValueError,
                RuntimeError,
                subprocess.CalledProcessError,
                KeyboardInterrupt,
            ) as exc:
                self.update("stopped", reason=str(exc), log=str(self.log))
                print(
                    f"{self.lane} stopped: {exc}\nResume: {self.restart}",
                    file=sys.stderr,
                    flush=True,
                )
                raise
            self.update("complete", output=output)


def chats_published(run):
    return all(
        (run / "wildchat" / f"{name}.metadata.json").exists()
        for name in ("baseline", "challenger")
    )


def article_lane(run):
    return ARTICLES_REMAINING if (run / "reflections/article-quarantine.json").is_file() else "articles"


def run_all(args):
    # Articles, source screening and WildChat are independent; the final chats
    # stage waits only on the two post-training inputs.
    with ThreadPoolExecutor(max_workers=4) as pool:
        lanes = ("articles", "chats") if chats_published(args.run_dir) else LANES[:-1]
        lanes = tuple(article_lane(args.run_dir) if lane == "articles" else lane for lane in lanes)
        futures = {pool.submit(Runner(args, lane).execute): lane for lane in lanes}
        completed, errors = set(), []
        chats = None
        for future in as_completed(futures):
            try:
                future.result()
                completed.add(futures[future])
            except (
                RuntimeError,
                OSError,
                ValueError,
                subprocess.CalledProcessError,
            ) as exc:
                errors.append(str(exc))
            if {"instructions", "safety"} <= completed and chats is None:
                chats = pool.submit(Runner(args, "chats").execute)
        if chats:
            chats.result()
        if errors:
            raise RuntimeError(" | ".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("status", "all", "finish", *LANES, BENIGN, ARTICLES_REMAINING),
        help="finish adopts workers and completes the run from a verified safety selection",
    )
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/terra-100k")
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum fresh records for the safety-benign stage (1–1500)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Maximum concurrent teacher calls per active stage",
    )
    parser.add_argument(
        "--wait-active",
        action="store_true",
        help="Wait for an existing stage on exactly this run directory to finish",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.limit is not None and (args.stage != BENIGN or not 1 <= args.limit <= 1500):
        parser.error("--limit requires safety-benign and a value between 1 and 1500")
    if args.stage == "status":
        print(json.dumps(status(args.run_dir.resolve()), indent=2))
        return
    try:
        if args.stage in ("all", "finish"):
            run_all(args)
        else:
            lane = article_lane(args.run_dir) if args.stage == "articles" else args.stage
            Runner(args, lane).execute()
    except ArticleTransientError as exc:
        parser.exit(75, f"{exc}\n")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
