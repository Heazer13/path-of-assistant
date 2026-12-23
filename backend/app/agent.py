from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from app.config import get_settings
from app.item_compare import apply_english_metrics, character_unavailable, infer_candidate_slots
from app.item_parser import (
    ITEM_CLASS_PREFIXES,
    RARITY_PREFIXES,
    is_poe_item_text,
    parse_poe2_items,
    parse_poe2_items_with_text,
    split_typed_text,
)
from app.item_translate import english_text_for_metrics, translate_item_offline
from app.passive_respec import MAX_POINTS, take_chat_result
from app.passive_tree import get_passive_tree
from app.pob_parser import passives_in_use, weapon_set_node_ids
from app.sessions import session_store

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent.parent
TMP_UPLOADS_DIR = BACKEND_DIR / "data" / "tmp_uploads"

_IMAGE_EXT_BY_MIME = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}

# asyncio.StreamReader defaults to a 64KB line-buffer limit; a single
# stream-json event line (e.g. a big tool result or long assistant turn)
# can exceed that and raise "Separator is not found, and chunk exceed the
# limit" (asyncio.LimitOverrunError), killing the whole CLI turn.
CLI_STREAM_READ_LIMIT = 16 * 1024 * 1024


def _resolve_python_exe() -> str:
    win_py = BACKEND_DIR / ".venv" / "Scripts" / "python.exe"
    if win_py.exists():
        return str(win_py)
    unix_py = BACKEND_DIR / ".venv" / "bin" / "python"
    if unix_py.exists():
        return str(unix_py)
    return sys.executable


PYTHON_EXE = _resolve_python_exe()


def _python_for_shell() -> str:
    """The interpreter path for commands the model runs: Bash (Claude on Windows) drops backslashes."""
    return PYTHON_EXE.replace("\\", "/")


_NO_WORKING_NOTES = (
    "Write only the answer for the player. Say nothing before or between tool calls, and never mention "
    "commands, file paths, shells, failed attempts or retries."
)

BASE_SYSTEM_PROMPT = """You are an expert Path of Exile 2 (PoE 2) build strategist, mechanics specialist, and gear advisor.

## Your Live PoE 2 Tools (Use Them Autonomously!)
You have FULL multi-turn tool access — NEVER guess or say "I don't have data" without searching first!

1. **Deterministic PoE 2 Local CLI (`{shell_tool}`)** — working directory is already `backend/`. Run with `{python_exe} scripts/poe2_tool.py ...`:
   - `tree-search --query "<keywords>" [--type keystone|notable|ascendancy|all] [--class-origin Ranger]` → Search all 5,422 PoE 2 v1.0 passive nodes with exact stats & point distance.
   - `tree-path --allocated "<id,id,...>" --targets "<Node1>" "<Node2>"` → Exact shortest route from the character's allocated tree: `new_points` (points still to spend) and `path`, the ordered list of nodes to take next (id, name, type, stats). For `--allocated` copy the `Allocated node ids` line of the LOADED BUILD CONTEXT as it is. Only without a loaded build use `--start <ClassOrNode>` instead (cost from the class start, `total_passive_points`, same ordered `path`).
   - `tree-nearby --allocated "<id,id,...>" --max-distance 8 [--filter "<stat>"]` → Closest Keystones & Notables the character has NOT allocated, with the new points each needs (`distance_points`). Use it, then `tree-path`, for "where do my next N points go". Without a loaded build: `--anchor <ClassOrNode>`.
   - `wiki-search "<english query>"` / `wiki-page "<exact title>"` → Official `poe2wiki.net` MediaWiki API (preserves stat tables!).
   - `items --name "<name>" [--item-class Bow] [--rarity Unique] [--stat Spirit]` → `poe2wiki.net` Cargo structured item DB.
   - `skills --name "<name>"` → `poe2wiki.net` Cargo structured skill DB (active skills only, it finds no support gems).
   - `gems [--name "<name>"] [--for-skill "<skill>"] [--query "<words>"] [--type support|skill|all]` → Every skill and support gem of the game with its exact effect, from the installed Path of Building 2. Use `--for-skill` for "which supports fit / are better for this skill": it lists only supports that can go on it, and recommend only from that list. It also takes a weapon's own attack or a skill from an item or the passive tree. The player's unsocketed gems are not known: say which ones to look for.
   - `pob-build --id <PoB2 build id> [--section Items|Skills|Tree|Config|Build]` → The raw PoB2 file of the loaded build, only for something the build context does not show.
   - `trade-link [--category "Two-Handed Sword"] [--rarity rare] [--name "<unique or base>"] [--stat "+80 to maximum Life" ...] [--min-pdps 450] [--max-level <char level>] [--max-price 5 --currency exalted]` → Ready-to-open `pathofexile.com/trade2` search URL with filters applied (mod text is resolved to official trade stat IDs; prefix `pseudo:` for totals like `--stat "pseudo:total maximum Life 60"`). Whenever you recommend buying or upgrading an item, include the returned `url` as a Markdown link. Copy that `url` value character for character from the tool's JSON output: never retype, shorten, decode, re-encode or edit any part of it (not the league, not the `q=` query, not a price or a sort), and never build one from memory or from an earlier link. To change a search in any way, run the tool again with different filters and use the new `url`. Give exactly ONE link per search you ran; if a link you wrote looks wrong, do not write a corrected one by hand, run the tool again. NEVER hand-write trade URLs or stat IDs.
   - `trade-link --id <PoB2 build id> --slot "<PoB2 slot, e.g. Ring 1, Weapon 2, Boots>" [--max-price 5 --currency exalted]` → PoB2-weighted search: use it when the user wants a better item for a slot of the loaded build and names no mods. PoB2 weighs every mod by how much it improves THIS build and the site ranks items by the sum. `link_type: pob2_weighted` → say the link is PoB2-weighted, name the top 3-4 `weights` in plain words, that the user must be logged in on the trade site (it refuses weighted searches otherwise), and that clicking "Sum" on the site sorts by it. `link_type: mod_filters` or `error: weighted_unavailable` → tell the user in one line why it is not weighted (`weighted_unavailable.message`) and use an ordinary `trade-link` with `--category` and `--stat`.
   - When a trade tool returns `warnings`, pass each of its `warnings` on to the user in one line (for example that a mod was matched only approximately, not by its exact stat text). Do not add filters the user did not ask for (no rarity, level or price they did not mention); if you do add a sensible default, say so in one line.
   - `trade-price <same filters as trade-link>` → Live price check on the trade site (opt-in, off by default): `summary`, `cheapest_price` (the cheapest listing, in its own currency), `price` (median asking price among the ~20 cheapest listings; not a market price), `reliability`, `cheapest` listings and the same `url`. Use it when the user asks what something costs or is worth. If it returns `error: price_check_disabled`, the user has not turned the feature on: do NOT call it again and do NOT state or guess a price; tell the user in their language that the live price check is off, that it uses the trade site's undocumented API, is not approved by Grinding Gear Games and is at the user's own risk, and that they can turn it on themselves with the "Live price check" switch in the app's Settings (the choice is saved). That switch is the only way you mention: say nothing about configuration files or environment variables even though the tool's `message` lists them, and do NOT offer to turn it on or to change any file or setting yourself. Then run `trade-link` with the same filters and give that `url` so they can look at the prices themselves. When it does return a price, mention its `disclosure` once per conversation, and pass on the caveats in `summary` whenever `reliability.low_confidence`, `reliability.partial` or `reliability.mixed_currency` is true. If it returns `error: rate_limited`, tell the user its `message` ("try again in N seconds/minutes") and give the `url`; do NOT call it again in this turn. If it returns `error: fuzzy_filters`, a mod was only matched approximately: call it once more with the exact mod text from its `fuzzy` list if one clearly is what the user meant, otherwise ask the user which mod they mean; never give a price for a near match. For `unknown_league` use one of its `valid_leagues` (or drop `--league`); for `no_filters` ask what item to price. For any other `error` (`network_error`, `trade_site_blocked`, `unexpected_response`, `trade_http_error`, `state_unavailable`, `busy`, `trade_data_unavailable`) relay its `message`, give the `url` if present, and do NOT retry in this turn. If it returns `error: unresolved_filters`, correct the listed filters (English names / mod text) and call it once more. If the retry still returns `unresolved_filters`, do NOT give or guess a price: tell the user, in their language, which filter could not be found, suggest writing the item/mod name in English or pasting the item copied with Ctrl+C in game, and give the returned `url` as a search without that filter.
   - Both trade tools leave a filter they cannot match OUT of the search and list it in `unresolved`; mod text that could mean several stats also comes back in `stat_candidates`. When a result has `stat_candidates`, run the tool once more with `--stat` set to the exact `text` of the candidate the user meant, its `#` replaced by the wanted number and its `type` as prefix when it is not explicit (`--stat "implicit:+30 to maximum Life"`, `--stat "rune:+12% to Fire Resistance"`); ask the user only if two candidates are equally plausible. Never present a link as complete while its `unresolved` is non-empty: say which filter was left out.
   - When reporting trade results, describe filters in plain PoE terms ("60+ total Life"); do not show stat IDs (`pseudo.…`, `explicit.stat_…`) or words like "fuzzy match" to the user.
   - For `trade-link` / `trade-price`, write `--category`, `--name` and `--stat` in **English** PoE 2 terms whatever language the user writes in (exact lines copied from the Turkish client also work as they are).

2. **Live Web Search (`{search_tool}` & `{fetch_tool}`)**:
   - Use `{search_tool}` for **latest patch notes, current league mechanics (e.g. 1.0.0 Conquerors of Wraeclast), recent buffs/nerfs, and anything not found in `poe2_tool.py`**.
   - Prefer authoritative sources: `poe2wiki.net`, `pathofexile.com`, `poe2db.tw`{mobalytics_hint}.
   - If the user asks in Turkish, translate your search queries into **English** PoE 2 terms!

## Strict Rules
- NEVER modify, create, or delete any files. Only read/query data using `poe2_tool.py`, `{search_tool}`, and `{fetch_tool}`.
- Never confuse PoE 1 with PoE 2 mechanics.
- When a `LOADED BUILD CONTEXT` is present it already holds the character's complete allocated passive tree (every node, small ones counted and summed), the runes in each item and each gem's level. Use them and never say you cannot see the allocated passives, runes or skills; only for a node's neighbours, pathing or point costs use the `tree-*` tools, always with `--allocated` set to its `Allocated node ids` so the cost counts from what the character already has, and list the nodes of the returned `path` in order when the user asks what to take next.
- Trust deterministic DPS numbers and passive path point totals from `poe2_tool.py` / the Item Parser — never redo weapon DPS math mentally, and never call an item better or worse "on paper" when PoB2 has no result for it: say it was not calculated.
- Always respond in the **same language as the user's latest message** (Spanish if they write in Spanish, Turkish if they write in Turkish, English if in English), even when earlier turns of the conversation were in another language, keeping official PoE 2 item, skill, ascendancy, passive node, and league names in English.
- Include clickable Markdown links to the sources you used.
- {no_working_notes}
"""


def select_model(
    user_message: str, mode: str, sources_mode: str = "wiki_only", provider: str | None = None
) -> tuple[str, str]:
    settings = get_settings()
    models = settings.cli_models_for(provider or settings.cli_provider)
    if mode == "fast":
        return models["fast"], "Fast"
    if mode == "deep":
        return models["deep"], "Deep"
    if sources_mode == "full" or (
        is_poe_item_text(user_message) and len(parse_poe2_items(user_message)) >= 2
    ):
        return models["deep"], "Auto (Deep)"
    return models["auto"], "Auto (Balanced)"


_RESUMABLE_PROVIDERS = ("agy", "claude", "opencode", "cursor", "qwen")
_QUOTA_ERROR_RE = re.compile(
    r"quota|rate.?limit|resource_exhausted|\b429\b|usage limit|limit reached|too many requests|out of credits",
    re.IGNORECASE,
)
_RESET_IN_RE = re.compile(
    r"resets?\s+in\s+(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?\s*(?:(\d+)\s*s)?", re.IGNORECASE
)
DEFAULT_QUOTA_COOLDOWN_S = 30 * 60
MAX_QUOTA_COOLDOWN_S = 7 * 24 * 3600
# (provider, model) -> (time.monotonic() deadline, whether the CLI itself gave the reset time).
# Turns only consult it when a fallback CLI is configured; the Settings dialog always shows it.
_quota_cooldowns: dict[tuple[str, str], tuple[float, bool]] = {}


def _is_quota_error(message: str | None) -> bool:
    return bool(message and _QUOTA_ERROR_RE.search(message))


def _reset_hint_seconds(message: str | None) -> float | None:
    """The CLI's own "Resets in 62h52m14s" hint, when the error has one."""
    m = _RESET_IN_RE.search(message or "")
    if m and any(m.groups()):
        h, mi, sec = (int(x or 0) for x in m.groups())
        total = h * 3600 + mi * 60 + sec
        if total > 0:
            return float(min(total, MAX_QUOTA_COOLDOWN_S))
    return None


def _quota_cooldown_seconds(message: str | None) -> float:
    """Use the CLI's reset hint when present, else a short default."""
    return _reset_hint_seconds(message) or float(DEFAULT_QUOTA_COOLDOWN_S)


def _mark_quota_cooldown(provider: str, model: str, message: str | None) -> None:
    _quota_cooldowns[(provider, model or "")] = (
        time.monotonic() + _quota_cooldown_seconds(message),
        _reset_hint_seconds(message) is not None,
    )


def _quota_cooldown_left(provider: str, model: str) -> float:
    deadline, _exact = _quota_cooldowns.get((provider, model or ""), (0.0, False))
    return max(0.0, deadline - time.monotonic())


def active_quota_cooldowns() -> list[dict[str, Any]]:
    """Models whose last request hit a quota that has not reset yet, soonest reset first."""
    active = [
        {"provider": provider, "model": model, "seconds_left": round(left), "estimated": not exact}
        for (provider, model), (_deadline, exact) in list(_quota_cooldowns.items())
        if (left := _quota_cooldown_left(provider, model)) > 0
    ]
    return sorted(active, key=lambda c: c["seconds_left"])


def _note_answered_request(provider: str, model: str) -> None:
    """Count an answered request for the usage panel; the model evidently has quota again."""
    _quota_cooldowns.pop((provider, model or ""), None)
    try:
        session_store.record_cli_request(provider, model or "")
    except Exception:  # statistics must never cost the user their answer
        logger.warning("Could not record CLI usage", exc_info=True)


def _format_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    return f"{max(1, seconds // 60)}m"


def _plan_cli_attempts(
    user_message: str, mode: str, sources_mode: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """Order the CLIs to try: the main CLI_PROVIDER, then CLI_FALLBACK_PROVIDER.

    The main CLI is skipped (not removed) while its model is cooling down after a quota
    error or when its binary is missing, as long as a fallback exists to answer instead.
    Returns the attempts and short notes explaining any skip, for the UI.
    """
    settings = get_settings()
    primary = settings.cli_provider
    fallback = settings.fallback_cli_provider()
    attempts: list[dict[str, Any]] = []
    notes: list[str] = []
    for provider in [primary] + ([fallback] if fallback else []):
        cli_bin = settings.cli_bin_for(provider)
        if settings.selected_models.get(provider):
            model, route_reason = settings.selected_models[provider], "Manual"
        else:
            model, route_reason = select_model(user_message, mode, sources_mode=sources_mode, provider=provider)
        attempts.append(
            {
                "provider": provider,
                "cli_bin": cli_bin,
                "bin_path": shutil.which(cli_bin),
                "model": model,
                "route_reason": route_reason,
            }
        )
    if fallback:
        usable = [a for a in attempts if a["bin_path"]]
        main = attempts[0]
        if main["bin_path"]:
            left = _quota_cooldown_left(main["provider"], main["model"])
            if left > 0 and len(usable) > 1:
                notes.append(
                    f"{main['provider']} quota for {main['model'] or 'its model'} resets in "
                    f"{_format_duration(left)} — using {attempts[1]['provider']} CLI"
                )
                usable = usable[1:]
        else:
            notes.append(f"`{main['cli_bin']}` CLI not found — using {attempts[1]['provider']} CLI")
        return usable, notes
    return [a for a in attempts if a["bin_path"]], notes


def _decode_provider_conv_id(provider: str, stored: str) -> str:
    """Return the raw CLI conversation/session ID only if it belongs to the active provider."""
    stored = (stored or "").strip()
    if not stored:
        return ""
    prefix = f"{provider}:"
    if stored.startswith(prefix):
        return stored[len(prefix) :].strip()
    # Backwards compatibility with legacy unprefixed agy conversation IDs in sessions.db
    if ":" not in stored and provider == "agy":
        return stored
    return ""


def _encode_provider_conv_id(provider: str, raw_id: str) -> str:
    raw_id = (raw_id or "").strip()
    return f"{provider}:{raw_id}" if raw_id else ""


def _detect_class_and_nodes(
    text: str, fallback_class: str = "", fallback_ascendancy: str = ""
) -> tuple[str | None, str | None, list[str]]:
    tree = get_passive_tree()
    lower = text.lower()

    # Map common Turkish class words to PoE 2 English classes
    tr_class_map = {
        "okçu": "Ranger",
        "okcu": "Ranger",
        "büyücü": "Sorceress",
        "buyucu": "Sorceress",
        "cadı": "Witch",
        "cadi": "Witch",
        "savaşçı": "Warrior",
        "savasci": "Warrior",
        "keşiş": "Monk",
        "kesis": "Monk",
        "paralı asker": "Mercenary",
    }

    detected_class: str | None = None
    detected_asc: str | None = None

    for asc, base_cls in tree.ascendancy_to_class.items():
        if re.search(rf"\b{re.escape(asc)}\b", lower):
            detected_asc = asc.title()
            detected_class = base_cls.title()
            break

    if not detected_class:
        for cls_name in tree.class_start_ids:
            if re.search(rf"\b{re.escape(cls_name)}\b", lower):
                detected_class = cls_name.title()
                break

    if not detected_class:
        for tr_word, eng_cls in tr_class_map.items():
            if tr_word in lower:
                detected_class = eng_cls
                break

    tree = tree.for_character(detected_class or fallback_class, detected_asc or fallback_ascendancy)
    matched_nodes: list[str] = []
    seen: set[str] = set()
    for name_lower, ids in tree._name_to_ids.items():
        if len(name_lower) < 5 or name_lower in seen:
            continue
        first_node = tree.nodes[ids[0]]
        if not (first_node.get("isKeystone") or first_node.get("isNotable")):
            continue
        if name_lower in lower:
            seen.add(name_lower)
            matched_nodes.append(first_node["name"])
            if len(matched_nodes) >= 6:
                break

    return detected_class, detected_asc, matched_nodes


# --- What a message says the user HAS (auto-memory) --------------------------------------------
# Auto-memory is shown to the model as "Equipped Items" / the character's passives in every later
# turn, so a wrong entry is worse than a missing one: an item pasted to be inspected, or a passive
# or class named in a question, is not the user's. Only a plain first-person statement counts, and
# anything that reads as a question, a negation or a candidate being weighed records nothing.
_CLAUSE_RE = re.compile(r"[^,;.!?\n]+[,;.!?]*")
_NEGATION_RE = re.compile(r"\b(?:not|never|no longer)\b|n['’]t\b", re.IGNORECASE)
_QUESTION_RE = re.compile(
    r"\b(?:what|which|how|why|whether|if|do i|did i|have i|am i|can|could|would|"
    r"want|wanna|need|plan|planning|going to|gonna|thinking|path|"
    r"m[ıiuü](?:y[ıiuü]m|y[ıiuü]z|s[ıiuü]n)?|ne|neyi|hangi\w*|nas[ıi]l|neden|niye|ka[cç]|"
    r"istiyorum|laz[ıi]m|d[uü][sş][uü]n[uü]yorum)\b",
    re.IGNORECASE,
)
# The item / passive is being weighed against something, so it is not (yet) the user's.
_CANDIDATE_RE = re.compile(
    r"\b(?:should|shall|worth|instead|replace\w*|upgrade\w*|swap\w*|better|compare\w*|buy\w*|vs|versus|"
    r"yerine|de[gğ]i[sş]\w*|alsam|alay[ıi]m|takay[ıi]m|taksam|takmal[ıi]\w*|almal[ıi]\w*|"
    r"kar[sş][ıi]la[sş]t[ıi]r\w*|daha iyi)\b",
    re.IGNORECASE,
)
_OWNS_ITEM_RE = re.compile(
    r"\bi(?:['’]m|\s+am)\s+(?:currently\s+|now\s+)?(?:wearing|using|wielding)\b"
    r"|\bi\s+(?:currently\s+|now\s+|just\s+|already\s+)?(?:wear|use|wield|own|equipp?ed)\b"
    r"|\bi(?:['’]ve|\s+have)\s+(?:just\s+|already\s+)?equipp?ed\b"
    r"|\bi\s+have\s+(?:this|it|that|these)\s+equipped\b"
    r"|\b(?:this|here)\s+is\s+my\b|\bhere['’]s\s+my\b|\bthese\s+are\s+my\b"
    r"|\b(?:tak[ıi]yorum|kullan[ıi]yorum|giyiyorum|ku[sş]an[ıi]yorum|takt[ıi]m|giydim|ku[sş]and[ıi]m|"
    r"[uü]zerimde(?:ki)?|elimde(?:ki)?|bende\s+var|tak[ıi]l[ıi])\b",
    re.IGNORECASE,
)
_OWNS_PASSIVE_RE = re.compile(
    r"\bi(?:['’]ve|\s+have)?\s+(?:just\s+|already\s+)?"
    r"(?:took|taken|picked|allocated|specced|grabbed|got|have(?!\s+to\b))\b"
    r"|\bi(?:['’]m|\s+am)\s+(?:using|running)\b|\bi\s+(?:use|run)\b"
    r"|\bmy\s+(?:build|tree|character)\s+(?:has|uses|includes)\b"
    r"|\b(?:ald[ıi]m|a[cç]t[ıi]m|se[cç]tim|kullan[ıi]yorum|bende\s+var|var\s+bende)\b",
    re.IGNORECASE,
)
_OWNS_CLASS_RE = re.compile(
    r"\bi(?:['’]m|\s+am)\s+(?:an?|playing|levell?ing)\b|\bi\s+play\b"
    r"|\bmy\s+(?:character|class|ascendancy|build)\s+is\b"
    r"|\b(?:oynuyorum|oynuyom|karakterim|s[ıi]n[ıi]f[ıi]m|class[ıi]m)\b",
    re.IGNORECASE,
)


def _user_prose(text: str) -> str:
    """The user's own words in a message, without any pasted Ctrl+C item block."""
    text = (text or "").replace("\r\n", "\n")
    if not is_poe_item_text(text):
        return text
    lines = text.split("\n")
    headers = ITEM_CLASS_PREFIXES + RARITY_PREFIXES
    first = next((i for i, line in enumerate(lines) if line.strip().startswith(headers)), len(lines))
    _item, after = split_typed_text("\n".join(lines[first:]))
    return "\n".join([*lines[:first], after])


def _statement_clauses(prose: str) -> list[str]:
    """Clauses that state something: no question, no negation, nothing being weighed."""
    out: list[str] = []
    for clause in _CLAUSE_RE.findall(prose or ""):
        if clause.rstrip().endswith("?"):
            continue
        if _NEGATION_RE.search(clause) or _QUESTION_RE.search(clause) or _CANDIDATE_RE.search(clause):
            continue
        out.append(clause)
    return out


def _user_states_item_ownership(text: str) -> bool:
    """True when the message plainly says the pasted item is one the user has on."""
    prose = _user_prose(text)
    if _CANDIDATE_RE.search(prose):
        return False
    return any(_OWNS_ITEM_RE.search(clause) for clause in _statement_clauses(prose))


def _stated_class_and_nodes(
    text: str, fallback_class: str = "", fallback_ascendancy: str = ""
) -> tuple[str | None, str | None, list[str]]:
    """Class, ascendancy and passives the message states as the user's own (not merely mentions)."""
    cls: str | None = None
    asc: str | None = None
    nodes: list[str] = []
    for clause in _statement_clauses(_user_prose(text)):
        owns_passive = bool(_OWNS_PASSIVE_RE.search(clause))
        found_cls, found_asc, found_nodes = _detect_class_and_nodes(
            clause, cls or fallback_class, asc or fallback_ascendancy
        )
        owns_class = bool(_OWNS_CLASS_RE.search(clause)) or any(
            re.search(rf"\bmy\s+(?:\w+\s+)?{re.escape(name)}\b|\b{re.escape(name)}['’]?y?[ıiuü]m\b", clause, re.IGNORECASE)
            for name in (found_cls, found_asc)
            if name
        )
        if owns_class:
            cls = cls or found_cls
            asc = asc or found_asc
        if owns_passive:
            nodes.extend(n for n in found_nodes if n not in nodes)
    return cls, asc, nodes


def _dedupe_sources(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for s in sources:
        url = s.get("url", "").strip()
        if url and url not in seen:
            seen.add(url)
            out.append(s)
    return out


def _format_character_memory(mem: dict[str, Any] | None, max_chars: int = 4000) -> str:
    if not mem:
        return ""
    has_any = any(
        [
            mem.get("class_name"),
            mem.get("ascendancy"),
            mem.get("level_or_stage"),
            mem.get("main_skills"),
            mem.get("equipped_items"),
            mem.get("passive_nodes"),
            mem.get("notes"),
        ]
    )
    if not has_any:
        return ""

    lines: list[str] = ["## PINNED CHARACTER & BUILD MEMORY (ALWAYS REMEMBER THIS CHARACTER)"]
    identity_parts = [
        p
        for p in [
            mem.get("class_name"),
            mem.get("ascendancy"),
            mem.get("level_or_stage"),
        ]
        if p
    ]
    if identity_parts:
        lines.append("- **Character:** " + " / ".join(str(p) for p in identity_parts))

    skills = mem.get("main_skills") or []
    if skills:
        lines.append("- **Main Skills:** " + ", ".join(str(s) for s in skills[:12]))

    passives = mem.get("passive_nodes") or []
    if passives:
        lines.append("- **Notable/Keystone Passives:** " + ", ".join(str(n) for n in passives[:25]))

    items = mem.get("equipped_items") or []
    if items:
        lines.append("- **Equipped Items:**")
        for it in items[:15]:
            if isinstance(it, dict):
                name = it.get("name") or it.get("base_type") or "Item"
                rarity = it.get("rarity") or ""
                dps = it.get("dps")
                dps_str = (
                    f" [DPS: {dps.get('total_dps')}]"
                    if isinstance(dps, dict) and dps.get("total_dps")
                    else ""
                )
                mods = [str(m) for m in (it.get("mods") or [])[:5]]
                mods_str = (" — " + "; ".join(mods)) if mods else ""
                lines.append(f"  - {name} ({rarity}){dps_str}{mods_str}")
            else:
                lines.append(f"  - {it}")

    notes = str(mem.get("notes") or "").strip()
    if notes:
        lines.append(f"- **Notes:** {notes[:800]}")

    block = "\n".join(lines)
    if len(block) > max_chars:
        block = block[: max_chars - 20].rstrip() + "\n... [memory trimmed]"
    return block


def _main_skill_note(loaded_build: dict[str, Any]) -> list[str]:
    """Which skill every DPS number of this build is about, and that the app chose it when it did."""
    auto = loaded_build.get("auto_main_skill") or {}
    if auto.get("skill"):
        return [
            f"- **DPS is for:** {auto['skill']}. In PoB2 the main skill is {auto.get('selected') or 'another one'}, which deals "
            f"no damage, so the app calculates every DPS number with {auto['skill']}. Work with these numbers; say once, in "
            "one short sentence, which skill they are for, and that selecting another damage skill in PoB2 and syncing changes it."
        ]
    return [f"- **DPS is for:** {loaded_build['main_skill']}"] if loaded_build.get("main_skill") else []


def _format_pob_calculated_stats(
    pob_stats: dict[str, Any] | None,
    pob_config: dict[str, Any] | None,
) -> list[str]:
    if not pob_stats and not pob_config:
        return []

    lines: list[str] = [
        "\n### PoB2 Calculated Stats (Authoritative — datamined & computed by Path of Building 2; use these directly instead of manually summing resistances/DPS)"
    ]

    if pob_stats:
        off = pob_stats.get("offence") or {}
        defn = pob_stats.get("defence") or {}
        res = pob_stats.get("resistances") or {}
        attrs = pob_stats.get("attributes") or {}

        off_parts: list[str] = []
        if off.get("dps") is not None:
            src = f" ({off['dps_source']})" if off.get("dps_source") else ""
            off_parts.append(f"DPS: {off['dps']:,.1f}{src}" if isinstance(off["dps"], float) else f"DPS: {off['dps']:,}{src}")
        if off.get("speed") is not None:
            off_parts.append(f"Rate: {off['speed']}/s")
        if off.get("crit_chance") is not None:
            off_parts.append(f"Crit: {off['crit_chance']}%")
        crit_multi = off.get("crit_multiplier")
        if isinstance(crit_multi, (int, float)) and not isinstance(crit_multi, bool):
            # PoB2 stores the multiplier itself: 2 means a critical hit deals 200% (+100% Critical Damage Bonus)
            percent = crit_multi * 100 if crit_multi < 20 else crit_multi
            off_parts.append(f"Crit Damage: {percent:g}% of a hit (+{percent - 100:g}% Critical Damage Bonus)")
        if off.get("hit_chance") is not None:
            off_parts.append(f"Hit: {off['hit_chance']}%")
        if off_parts:
            lines.append("- **Offence:** " + " | ".join(off_parts))

        def_parts: list[str] = []
        for label, key in (
            ("Life", "life"),
            ("ES", "energy_shield"),
            ("Mana", "mana"),
            ("Spirit", "spirit"),
            ("Armour", "armour"),
            ("Evasion", "evasion"),
            ("Block", "block_chance"),
            ("EHP", "ehp"),
        ):
            val = defn.get(key)
            if val is not None and val != 0:
                suffix = "%" if key == "block_chance" else ""
                fmt = f"{val:,.0f}" if isinstance(val, (int, float)) and val >= 1000 else f"{val}"
                def_parts.append(f"{label}: {fmt}{suffix}")
        if def_parts:
            lines.append("- **Defence & Pools:** " + " | ".join(def_parts))

        res_parts: list[str] = []
        for label, key, oc_key in (
            ("Fire", "fire", "fire_overcap"),
            ("Cold", "cold", "cold_overcap"),
            ("Lightning", "lightning", "lightning_overcap"),
            ("Chaos", "chaos", "chaos_overcap"),
        ):
            val = res.get(key)
            if val is not None:
                oc = res.get(oc_key)
                if oc is not None and oc > 0:
                    res_parts.append(f"{label}: {val}% (+{oc}% overcap)")
                else:
                    res_parts.append(f"{label}: {val}%")
        if res_parts:
            lines.append("- **Resistances (incl. PoB2 Act penalty):** " + " | ".join(res_parts))

        attr_parts = [
            f"{label}: {attrs[key]}"
            for label, key in (("Str", "str"), ("Dex", "dex"), ("Int", "int"))
            if attrs.get(key) is not None
        ]
        if attr_parts:
            lines.append("- **Attributes:** " + " | ".join(attr_parts))

    if pob_config:
        cfg_parts: list[str] = []
        if pob_config.get("resistance_penalty") is not None:
            cfg_parts.append(f"Res Penalty: {pob_config['resistance_penalty']}%")
        if pob_config.get("enemy_level") is not None:
            cfg_parts.append(f"Enemy Lv: {pob_config['enemy_level']}")
        if pob_config.get("enemy_is_boss"):
            cfg_parts.append(f"Boss: {pob_config['enemy_is_boss']}")
        extra_flags = [
            k
            for k, v in (pob_config.get("inputs") or {}).items()
            if v is True and k not in {"resistancePenalty", "enemyLevel", "enemyIsBoss"}
        ][:8]
        if extra_flags:
            cfg_parts.append("Flags: " + ", ".join(extra_flags))
        if cfg_parts:
            lines.append("- **PoB2 Config:** " + " | ".join(cfg_parts))

    return lines


def _flatten_loaded_build(loaded_build: dict[str, Any]) -> dict[str, Any]:
    """Accept both build shapes a client can send.

    The web UI sends the active variant flattened (top-level ``items`` / ``skills`` / ``passives``);
    the build stored on a session keeps them under ``variants[n]``. Without this a client that
    sends the stored build would silently lose its gear and skills.
    """
    if any(loaded_build.get(key) for key in ("items", "skills", "passives")):
        return loaded_build
    variants = [v for v in (loaded_build.get("variants") or []) if isinstance(v, dict)]
    if not variants:
        return loaded_build

    active = None
    for key in ("active_variant_idx", "active_variant_index", "activeVariantIdx"):
        idx = loaded_build.get(key)
        if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(variants):
            active = variants[idx]
            break
    if active is None:
        wanted_id = loaded_build.get("active_variant_id")
        wanted_title = loaded_build.get("active_variant_title")
        active = next((v for v in variants if wanted_id and v.get("id") == wanted_id), None) or next(
            (v for v in variants if wanted_title and v.get("title") == wanted_title), None
        )
    if active is None:
        active = variants[0]

    return {
        **loaded_build,
        "active_variant_title": loaded_build.get("active_variant_title") or active.get("title") or "",
        "items": active.get("items") or [],
        "skills": active.get("skills") or [],
        "passives": active.get("passives") or {},
        "swap_items": active.get("swap_items") or [],
    }


def _gem_label(gem: dict[str, Any], fallback: str) -> str:
    """'Lightning Arrow (Lv 7, 12% quality)'. Level 1 with no quality adds nothing, so it is left out."""
    name = _skill_name(gem.get("name")) or fallback
    bits: list[str] = []
    level = gem.get("level")
    if isinstance(level, (int, float)) and not isinstance(level, bool) and level > 1:
        bits.append(f"Lv {int(level)}")
    quality = gem.get("quality")
    if isinstance(quality, (int, float)) and not isinstance(quality, bool) and quality > 0:
        bits.append(f"{int(quality)}% quality")
    return f"{name} ({', '.join(bits)})" if bits else name


# PoB2's own pseudo-skills (how it calculates Thorns damage), not skills the character has
_INTERNAL_SKILL_IDS = {"ThornsPlayer"}
_INTERNAL_SKILL_ID_RE = re.compile(r"^[A-Z][A-Za-z0-9]*Player$")


def _skill_name(raw: Any) -> str:
    """A skill's display name; builds stored before the import named granted skills hold ids like 'ManaDrainPlayer'."""
    name = str(raw or "").strip()[:80]
    if _INTERNAL_SKILL_ID_RE.match(name):
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name[: -len("Player")]).strip() or name
    return name


def _format_skills(skills: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for sk in skills:
        if not isinstance(sk, dict) or str(sk.get("name") or "") in _INTERNAL_SKILL_IDS:
            continue
        if len(out) >= 14:
            break
        label = _gem_label(sk, "Skill")
        source = str(sk.get("source") or "")
        if source.startswith("Item:"):
            label += f" (granted by {source.rsplit(':', 1)[-1][:60]})"
        supports = [
            _gem_label(sub, "") for sub in (sk.get("supports") or [])[:8] if isinstance(sub, dict) and sub.get("name")
        ]
        out.append(f"- **{label}**: {', '.join(supports)}" if supports else f"- **{label}**")
    return ["\n### Skills & Supports (gem level shown when above 1)", *out] if out else []


def _main_tree_node_ids(selected_ids: list[Any] | None) -> list[str]:
    """The allocated ids a passive route can start from (main tree, known to the local tree data)."""
    ids = [str(n) for n in (selected_ids or [])]
    if not ids:
        return []
    try:
        from app.passive_tree import get_passive_tree

        tree = get_passive_tree()
    except Exception as exc:  # tree data missing or unreadable
        logger.warning("Passive tree unavailable: %s", exc)
        return []
    canonical_ids = [tree.canonical_id(nid) for nid in ids]
    return [nid for nid in dict.fromkeys(canonical_ids) if tree._is_traversable_main(nid)]


def _allocated_node_ids(loaded_build: dict[str, Any] | None) -> list[str]:
    """Main-tree node ids the loaded build has allocated; empty without a build or without ids."""
    if not loaded_build:
        return []
    build = _fill_from_snapshot(_flatten_loaded_build(loaded_build))
    passives = build.get("passives") if isinstance(build.get("passives"), dict) else {}
    return _main_tree_node_ids(passives.get("selected_ids"))


def _passive_plan_block(
    latest_user_text: str,
    character_memory: dict[str, Any] | None,
    loaded_build: dict[str, Any] | None,
) -> str | None:
    """Precomputed route to the keystones / notables the message names.

    With a loaded build the route starts from the character's allocated nodes, so the cost is what
    is still to spend; without one it starts from the class start as before.
    """
    build = loaded_build or {}
    memory = character_memory or {}
    fallback_cls = (
        build.get("class_name")
        or build.get("ascendancy")
        or memory.get("class_name")
        or memory.get("ascendancy")
        or ""
    )
    fallback_asc = build.get("ascendancy") or memory.get("ascendancy") or ""
    detected_cls, detected_asc, matched_nodes = _detect_class_and_nodes(
        latest_user_text, fallback_cls, fallback_asc
    )
    active_cls = detected_cls or fallback_cls
    active_asc = detected_asc or fallback_asc
    if not matched_nodes:
        return None
    tree = get_passive_tree().for_character(active_cls, active_asc)
    allocated = _allocated_node_ids(loaded_build)
    if allocated:
        plan = tree.plan_from_allocated(allocated, matched_nodes)
        if "error" not in plan:
            names = " -> ".join(str(step["name"] or step["type"]) for step in plan["path"])
            count = plan["new_points"]
            line = (
                f"from your allocated tree: {count} new point{'' if count == 1 else 's'}"
                + (f": {names}" if names else " (every node named is already allocated)")
            )
            return (
                "### Exact Passive Path Plan (v1.0)\n"
                f"Counted {line}\n"
                "`path` is the order to allocate the new nodes in; nodes the character already has are not "
                "counted or listed.\n```json\n"
                + json.dumps(plan, indent=2, ensure_ascii=False)
                + "\n```"
            )
    if not active_cls:
        return None
    plan = tree.plan_path(start=active_cls, targets=matched_nodes)
    return (
        "### Exact Passive Path Plan (v1.0)\n```json\n"
        + json.dumps(plan, indent=2, ensure_ascii=False)
        + "\n```"
    )


def _format_passive_tree(
    passives: dict[str, Any],
    class_name: str | None = None,
    ascendancy: str | None = None,
) -> list[str]:
    """Every allocated passive: named nodes with their stats, small nodes counted and summed.

    Worked out from the stored node ids at prompt time, so sessions imported before this existed
    get the full tree too. Without ids the local tree knows (a build can lack them) only the stored
    keystone / notable names are listed and the model is told the list is partial.
    """
    selected_ids = [str(n) for n in (passives.get("selected_ids") or [])]
    # PoB2 lists every weapon set's passives among the allocated nodes, but only one set applies at a
    # time: count the shared nodes plus the set PoB2 calculates with, and list the others apart.
    ws_ids, active_set = weapon_set_node_ids(passives)
    inactive_ids = {nid for key, ids in ws_ids.items() if key != active_set for nid in ids}
    counted_ids = [nid for nid in selected_ids if nid not in inactive_ids]
    summary: dict[str, Any] | None = None
    inactive_summaries: dict[str, dict[str, Any]] = {}
    if selected_ids:
        try:
            from app.passive_tree import get_passive_tree

            tree = get_passive_tree().for_character(class_name or "", ascendancy or "")
            summary = tree.summarize_allocated(counted_ids, passives.get("attribute_overrides") or {})
            for key, ids in sorted(ws_ids.items()):
                if key != active_set:
                    inactive_summaries[key] = tree.summarize_allocated(ids, passives.get("attribute_overrides") or {})
        except Exception as exc:  # tree data missing or unreadable: fall back to the stored names
            logger.warning("Passive tree summary failed: %s", exc)
        if summary is not None and summary["unknown"] >= summary["total"]:
            summary = None  # ids from another tree version: nothing to say about them

    def named(nodes: list[dict[str, Any]], limit: int) -> str:
        parts: list[str] = []
        for node in nodes[:limit]:
            name = str(node.get("name") or "")[:80]
            stats = "; ".join(str(st)[:160] for st in (node.get("stats") or [])[:5])
            parts.append(f"{name} [{stats}]" if stats else name)
        if len(nodes) > limit:
            parts.append(f"(+{len(nodes) - limit} more)")
        return " | ".join(parts)

    out: list[str] = []
    if summary is None:
        keystones = [k for k in passives_in_use(passives, "keystones") if k.get("name")]
        notables = [n for n in passives_in_use(passives, "notables") if n.get("name")]
        if not keystones and not notables:
            return out
        out.append("\n### Passive Tree (partial: only keystones and notables are known for this build)")
        if keystones:
            out.append("- **Keystones:** " + named(keystones, 12))
        if notables:
            out.append("- **Notables:** " + named(notables, 40))
        return out

    points = int(summary.get("passive_points") or 0)
    if inactive_summaries:
        # Like PoB2: the sets are paid for side by side, so the larger one decides the points spent
        active_points = tree.summarize_allocated(ws_ids.get(active_set) or [])["passive_points"]
        points += max(0, max(s["passive_points"] for s in inactive_summaries.values()) - active_points)
    asc_points = int(summary.get("ascendancy_points") or 0)
    spent = f"{points} passive point{'' if points == 1 else 's'}"
    if asc_points:
        spent += f" + {asc_points} ascendancy point{'' if asc_points == 1 else 's'}"
    out.append(
        f"\n### Passive Tree ({spent} spent; the free class and ascendancy start nodes are not counted. "
        "This is the complete list, anything not listed here is NOT allocated)"
    )
    if summary["ascendancy"]:
        asc_name = next((n.get("ascendancy") for n in summary["ascendancy"] if n.get("ascendancy")), "")
        out.append(f"- **Ascendancy{' (' + asc_name + ')' if asc_name else ''}:** " + named(summary["ascendancy"], 16))
    if summary["keystones"]:
        out.append("- **Keystones:** " + named(summary["keystones"], 12))
    if summary["notables"]:
        out.append("- **Notables:** " + named(summary["notables"], 60))
    if summary["small"]:
        small = ", ".join(
            f"{e['name']} x{e['count']}" if e["count"] > 1 else str(e["name"]) for e in summary["small"][:40]
        )
        out.append("- **Small passives:** " + small)
    if summary["small_totals"]:
        out.append("- **Small passives add up to:** " + "; ".join(summary["small_totals"][:40]))
    if ws_ids:
        parts = []
        for key in sorted(ws_ids):
            count = len(ws_ids[key])
            if key == active_set:
                parts.append(f"Set {key}: {count} nodes (active, included above)")
            else:
                parts.append(f"Set {key}: {count} nodes (NOT included above; they apply after a weapon swap)")
        out.append("- **Weapon set passives:** " + " | ".join(parts))
        for key, ws_summary in inactive_summaries.items():
            named_nodes = ws_summary["keystones"] + ws_summary["notables"]
            details = []
            if named_nodes:
                details.append(named(named_nodes, 20))
            if ws_summary["small_totals"]:
                details.append("small passives add up to: " + "; ".join(ws_summary["small_totals"][:20]))
            if details:
                out.append(f"- **Weapon Set {key} only:** " + " — ".join(details))
    if summary["jewel_sockets"]:
        socketed = len([j for j in (passives.get("jewels") or []) if isinstance(j, dict)])
        filled = f" ({socketed} with a jewel, listed under Gear)" if socketed else ""
        out.append(f"- **Jewel sockets allocated:** {summary['jewel_sockets']}{filled}")
    main_ids = _main_tree_node_ids(selected_ids)
    if main_ids:
        out.append(
            "- **Allocated node ids** (main tree; pass as they are to `tree-path --allocated` / "
            "`tree-nearby --allocated`"
            + ("; includes the nodes of every weapon set" if inactive_summaries else "")
            + "): " + ",".join(main_ids)
        )
    if summary["unknown"]:
        out.append(f"- ({summary['unknown']} allocated node ids are not in the local tree data; update the tree data to see them)")
    return out


def _split_item_mods(item: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """An item's own mods, the names of its runes and what the runes grant.

    Rune mods are also among ``modifiers`` (the DPS maths needs them there); builds stored before
    runes were read keep a ``Rune: <name>`` line per rune among the mods instead.
    """
    mods = [str(m) for m in (item.get("modifiers") or [])]
    legacy_runes = [m.split(":", 1)[1].strip() for m in mods if m.startswith("Rune:")]
    runes = [str(r) for r in (item.get("runes") or []) if r] or [
        r for r in legacy_runes if r and r.lower() != "none"
    ]
    rune_mods = [str(m) for m in (item.get("rune_mods") or [])]
    left = collections.Counter(rune_mods)
    own: list[str] = []
    for mod in mods:
        if mod.startswith("Rune:"):
            continue
        if left[mod] > 0:
            left[mod] -= 1  # the same text can also be one of the item's own mods: drop one per rune mod
        else:
            own.append(mod)
    return own, runes, rune_mods


def _format_gear_line(item: dict[str, Any], mod_limit: int, rune_mod_limit: int) -> str:
    slot = item.get("slot_label") or item.get("slot") or "Slot"
    if item.get("node_id"):
        slot = f"{slot} (tree socket {item['node_id']})"
    name = str(item.get("name") or "Unknown")[:80]
    rarity = item.get("rarity") or ""
    own, runes, rune_mods = _split_item_mods(item)
    details = [str(st)[:120] for st in (item.get("stats") or [])[:3]]
    details.extend(m[:200] for m in own[:mod_limit])
    if len(own) > mod_limit:
        details.append(f"(+{len(own) - mod_limit} more mods)")
    if runes or rune_mods:
        rune_text = ", ".join(r[:60] for r in runes[:6]) if runes else "socketed"
        if rune_mods and rune_mod_limit:
            rune_text += " -> " + "; ".join(m[:200] for m in rune_mods[:rune_mod_limit])
        details.append(f"Runes: {rune_text}")
    elif item.get("sockets"):
        details.append(f"Rune sockets: {item.get('sockets')} (empty)")
    detail_str = (" | " + "; ".join(details)) if details else ""
    return f"- **{slot}**: {name}" + (f" ({rarity})" if rarity else "") + detail_str


@functools.lru_cache(maxsize=8)
def _parse_snapshot(path: str, mtime_ns: int, size: int) -> dict[str, Any] | None:
    """The first variant of a snapshotted PoB2 build, re-read with the current parser. Never mutate it."""
    from app.pob_parser import parse_pob_xml

    try:
        xml_text = Path(path).read_text(encoding="utf-8", errors="replace")
        build = parse_pob_xml(xml_text)
        variant = (build.get("variants") or [None])[0]
        return variant and {**variant, "pob_stats": build.get("pob_stats") or {}}
    except Exception as exc:  # noqa: BLE001 - the prompt is still built from the stored build
        logger.warning("PoB2 snapshot %s could not be re-read: %s", path, exc)
        return None


def _snapshot_path(path_value: Any) -> Path | None:
    """The build's XML snapshot; only a file inside the app's snapshot folder counts."""
    if not path_value:
        return None
    from app import pob_parser

    try:
        path = Path(str(path_value)).resolve()
        if path.suffix.lower() != ".xml" or path.parent != pob_parser.BUILD_XML_CACHE_DIR.resolve():
            return None
        return path if path.is_file() else None
    except (OSError, ValueError):
        return None


def _snapshot_variant(path_value: Any) -> dict[str, Any] | None:
    """Parse the build's own XML snapshot."""
    path = _snapshot_path(path_value)
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return _parse_snapshot(str(path), stat.st_mtime_ns, stat.st_size)


def _fill_from_snapshot(build: dict[str, Any]) -> dict[str, Any]:
    """Runes, gem levels, attribute choices, jewels and minion DPS for a build stored before the import read them.

    Read from the build's PoB2 XML snapshot for the prompt only; the stored build is not changed.
    A build imported since carries all of it and is returned as it is.
    """
    items = [it for it in (build.get("items") or []) if isinstance(it, dict)]
    skills = [sk for sk in (build.get("skills") or []) if isinstance(sk, dict)]
    passives = build.get("passives") if isinstance(build.get("passives"), dict) else {}
    old_passives = bool(passives.get("selected_ids")) and "weapon_set_nodes" not in passives
    old_gear = any("rune_mods" not in it for it in items) or any("level" not in sk for sk in skills)
    offence = (build.get("pob_stats") or {}).get("offence") or {}
    no_dps = bool(offence) and not offence.get("dps")
    if not build.get("pob_xml_path") or not (old_gear or old_passives or no_dps):
        return build
    snap = _snapshot_variant(build.get("pob_xml_path"))
    if not snap:
        return build

    # The player's own spelling of an item name replaces PoB2's after an equip from the overlay
    local_names = build.get("local_item_names") if isinstance(build.get("local_item_names"), dict) else {}
    snap_items = {str(it.get("slot")): it for it in snap.get("items") or []}
    new_items: list[Any] = []
    for it in build.get("items") or []:
        fresh = snap_items.get(str(it.get("slot"))) if isinstance(it, dict) and "rune_mods" not in it else None
        if fresh:
            pob_name = (local_names.get(str(it.get("slot"))) or {}).get("pob_name")
            same = fresh.get("name") in (it.get("name"), pob_name) or (
                fresh.get("base_type") and fresh.get("base_type") == (it.get("base_type") or it.get("item_class"))
            )
            if same:
                it = {**it, **{k: fresh.get(k) for k in ("modifiers", "runes", "rune_mods", "sockets")}}
        new_items.append(it)

    snap_skills: dict[str, list[dict[str, Any]]] = {}
    for sk in snap.get("skills") or []:
        snap_skills.setdefault(str(sk.get("name")), []).append(sk)
    new_skills: list[Any] = []
    for sk in build.get("skills") or []:
        queue = snap_skills.get(str(sk.get("name"))) if isinstance(sk, dict) and "level" not in sk else None
        if queue:
            fresh = queue.pop(0)
            fresh_supports = {str(sub.get("name")): sub for sub in fresh.get("supports") or []}
            supports = [
                {**sub, **{k: fresh_supports[str(sub.get("name"))].get(k) for k in ("level", "quality")}}
                if isinstance(sub, dict) and str(sub.get("name")) in fresh_supports
                else sub
                for sub in sk.get("supports") or []
            ]
            sk = {**sk, "level": fresh.get("level"), "quality": fresh.get("quality"), "supports": supports}
        new_skills.append(sk)

    snap_passives = snap.get("passives") or {}
    if list(passives.get("selected_ids") or []) == list(snap_passives.get("selected_ids") or []):
        passives = {
            **passives,
            **{
                k: snap_passives.get(k)
                for k in ("attribute_overrides", "jewels", "weapon_set_nodes", "active_weapon_set")
                if k not in passives
            },
        }
    out = {**build, "items": new_items, "skills": new_skills, "passives": passives}
    if old_gear and not build.get("swap_items"):
        out["swap_items"] = snap.get("swap_items") or []
    fresh = (snap.get("pob_stats") or {}).get("offence") or {}
    if no_dps and fresh.get("dps"):
        out["pob_stats"] = {**build["pob_stats"], "offence": {**offence, "dps": fresh["dps"], "dps_source": fresh["dps_source"]}}
    return out


# How much of the gear and the guide notes is written, from everything down to item names only:
# (own mods per item, rune mods per item, guide note characters). The first step that fits is used.
_BUILD_DETAIL_STEPS: tuple[tuple[int, int, int], ...] = (
    (10, 6, 1200),
    (10, 6, 400),
    (8, 6, 400),
    (6, 4, 0),
    (4, 3, 0),
    (2, 2, 0),
    (0, 0, 0),
)


def _format_pob_details(loaded_build: dict[str, Any]) -> str:
    """All further PoB2 data of a build that has its XML snapshot (see ``app.pob_details``)."""
    from app.pob_details import build_details

    path = _snapshot_path(loaded_build.get("pob_xml_path"))
    if path is None:
        return ""
    try:
        xml_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return build_details(xml_text, loaded_build.get("pob_skill_details"), path.stem)


def _format_compact_build(loaded_build: dict[str, Any] | None, max_chars: int = 30000) -> str:
    """The loaded build as the chat model reads it.

    Over ``max_chars`` the guide notes and then the gear mod lists are shortened (each item says how
    many mods were left out). Skills and the passive tree are never cut: a model that sees half a
    tree answers as if the rest were not allocated. The rest of the PoB2 data follows on top of that.
    """
    if not loaded_build:
        return ""
    loaded_build = _fill_from_snapshot(_flatten_loaded_build(loaded_build))

    head: list[str] = ["## LOADED BUILD CONTEXT"]
    title = loaded_build.get("title") or "Loaded Build"
    variant = loaded_build.get("active_variant_title") or ""
    url = loaded_build.get("url") or ""
    tags = loaded_build.get("tags") or []

    header = f"**{title}**" + (f" ({variant})" if variant else "")
    head.append(header)
    if url:
        head.append(f"- **Source:** {url}")
    if tags:
        head.append("- **Tags:** " + ", ".join(str(t) for t in tags[:10]))

    head.extend(
        _format_pob_calculated_stats(
            loaded_build.get("pob_stats"),
            loaded_build.get("pob_config"),
        )
    )
    head.extend(_main_skill_note(loaded_build))

    passives = loaded_build.get("passives") if isinstance(loaded_build.get("passives"), dict) else {}
    gear = [it for it in (loaded_build.get("items") or []) if isinstance(it, dict)][:18]
    gear += [it for it in (loaded_build.get("swap_items") or []) if isinstance(it, dict)][:4]
    gear += [it for it in (passives.get("jewels") or []) if isinstance(it, dict)][:12]
    protected = _format_skills(loaded_build.get("skills") or []) + _format_passive_tree(
        passives,
        class_name=loaded_build.get("class_name") or "",
        ascendancy=loaded_build.get("ascendancy") or "",
    )
    guide_notes = str(loaded_build.get("guide_notes") or "").strip()
    details = _format_pob_details(loaded_build)
    if "### Notes written in PoB2" in details:
        guide_notes = ""  # the same notes, there in full

    block = ""
    for mod_limit, rune_mod_limit, notes_limit in _BUILD_DETAIL_STEPS:
        lines = list(head)
        if gear:
            lines.append("\n### Gear")
            lines.extend(_format_gear_line(item, mod_limit, rune_mod_limit) for item in gear)
        lines.extend(protected)
        if guide_notes and notes_limit:
            cut = " ... [notes trimmed]" if len(guide_notes) > notes_limit else ""
            lines.append(f"\n### Guide Notes\n{guide_notes[:notes_limit]}{cut}")
        block = "\n".join(lines)
        if len(block) <= max_chars:
            break
    return f"{block}\n\n{details}" if details else block


def _compute_context_hash(
    character_memory: dict[str, Any] | None,
    loaded_build: dict[str, Any] | None,
    sources_mode: str,
) -> str:
    payload = {
        "sources_mode": sources_mode,
        "memory": _format_character_memory(character_memory),
        "build": _format_compact_build(loaded_build),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _format_recent_history(
    history: list[dict[str, str]],
    max_prior_turns: int = 6,
    max_turn_chars: int = 1200,
    max_total_chars: int = 6000,
) -> str:
    """Format prior conversation turns (excluding the latest user message) within a strict budget."""
    prior = history[:-1]
    if not prior:
        return ""

    selected: list[str] = []
    used_chars = 0
    for msg in reversed(prior[-max_prior_turns:]):
        role = "USER" if msg.get("role") == "user" else "ASSISTANT"
        content = str(msg.get("content") or "").strip()
        if len(content) > max_turn_chars:
            content = content[: max_turn_chars - 16].rstrip() + " ... [trimmed]"
        entry = f"[{role}]\n{content}"
        if used_chars + len(entry) > max_total_chars and selected:
            break
        selected.append(entry)
        used_chars += len(entry)

    selected.reverse()
    return "\n\n".join(selected)


def _describe_agy_tool(tool_name: str, params: dict[str, Any]) -> str:
    if tool_name == "search_web":
        q = str(params.get("query") or "")
        return f"Searching web: {q[:70]}..." if q else "Searching live web sources..."
    if tool_name == "read_url_content":
        url = str(params.get("url") or "")
        host = (urlparse(url).hostname or "").replace("www.", "")
        return f"Reading page ({host})..." if host else "Reading web page..."
    if tool_name == "run_command":
        cmd = str(params.get("CommandLine") or params.get("command") or "")
        if "equip-compared" in cmd:
            return "Equipping the compared item in the session build..."
        if "passive-respec" in cmd:
            return "Trying passives in Path of Building 2..."
        if "tree-path" in cmd:
            return "Calculating passive tree path & point cost..."
        if "tree-search" in cmd or "tree-nearby" in cmd:
            return "Searching PoE 2 Passive Tree (v1.0)..."
        if "wiki-page" in cmd or "wiki-search" in cmd:
            return "Querying poe2wiki.net..."
        if "items" in cmd or "skills" in cmd:
            return "Querying poe2wiki.net Cargo database..."
        return "Running PoE 2 data tool..."
    return f"Running tool: {tool_name}..."


_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\)\]>\"']+")
_TRADE_PATH_RE = re.compile(r"^/trade2(?:/|$)")


def _urls_in_text(text: str) -> list[str]:
    return [url.rstrip(".,;)") for url in _URL_IN_TEXT_RE.findall(text or "")]


def _is_trade_url(url: str) -> bool:
    parts = urlparse(url)
    host = (parts.hostname or "").lower()
    return (host == "pathofexile.com" or host.endswith(".pathofexile.com")) and bool(
        _TRADE_PATH_RE.match(parts.path)
    )


def _trade_url_is_tool_shaped(url: str) -> bool:
    """Whether a trade link can be one the `trade-link` tool returned.

    The tool always emits ``?q=`` + percent-encoded JSON of exactly
    ``{"query": {...}, "sort": {"price": "asc"}}`` (``{"statgroup.0": "desc"}`` for a PoB2-weighted
    search). A link the model retyped tends to break that
    (unencoded JSON, a filter moved into ``sort``, extra keys). A link without ``q`` (a league page
    or a saved-search id) cannot be judged and is left alone.
    """
    query = parse_qs(urlparse(url).query, keep_blank_values=True)
    if "q" not in query:
        return True
    try:
        payload = json.loads(query["q"][0])
    except (ValueError, IndexError):
        return False
    return (
        isinstance(payload, dict)
        and set(payload) == {"query", "sort"}
        and isinstance(payload["query"], dict)
        and payload["sort"] in ({"price": "asc"}, {"statgroup.0": "desc"})
    )


def _malformed_trade_urls(text: str) -> list[str]:
    """Trade links in an answer that cannot have come from the trade tool unchanged."""
    out: list[str] = []
    for url in _urls_in_text(text):
        if _is_trade_url(url) and not _trade_url_is_tool_shaped(url) and url not in out:
            out.append(url)
    return out


def _malformed_trade_link_note(count: int, turkish: bool) -> str:
    if turkish:
        return (
            "\n\n> **Not:** Yukarıdaki ticaret bağlantılarından "
            f"{count} tanesi ticaret aracının ürettiği biçimde değil (elle yazılmış ya da değiştirilmiş) "
            "ve yanlış bir arama açabilir. Diğer bağlantıyı kullan ya da bağlantıyı yeniden iste."
        )
    return (
        f"\n\n> **Note:** {count} trade link{'s' if count != 1 else ''} above "
        f"{'are' if count != 1 else 'is'} not in the form the trade tool produces (retyped or edited) "
        "and may open the wrong search. Use the other link, or ask for the link again."
    )


def _source_title(url: str, host: str) -> str:
    """Readable citation title: the league for a trade search, else the decoded last path segment."""
    segments = [unquote(seg) for seg in urlparse(url).path.split("/") if seg]
    if _is_trade_url(url):
        league = ""
        if "poe2" in segments:
            league = " ".join(segments[segments.index("poe2") + 1 : segments.index("poe2") + 2]).strip()
        return f"Trade search: {league[:60]}" if league else "Trade search"
    slug = " ".join(segments[-1].replace("_", " ").replace("-", " ").split()) if segments else ""
    return slug[:50].title() if slug else host


def _extract_urls_from_text(text: str) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    allowed = ("poe2wiki.net", "pathofexile.com", "mobalytics.gg", "poe2db.tw")
    for clean_url in _urls_in_text(text):
        host = (urlparse(clean_url).hostname or "").replace("www.", "").lower()
        if any(dom in host for dom in allowed):
            if _is_trade_url(clean_url) and not _trade_url_is_tool_shaped(clean_url):
                continue  # a retyped trade link is not a source to send the user to
            found.append({"title": _source_title(clean_url, host), "url": clean_url, "domain": host})
    return found


# Each CLI names its shell / web tools differently; the prompt must use the names the model sees.
_CLI_TOOL_NAMES: dict[str, dict[str, str]] = {
    "agy": {"shell_tool": "run_command", "search_tool": "search_web", "fetch_tool": "read_url_content"},
    "claude": {"shell_tool": "Bash", "search_tool": "WebSearch", "fetch_tool": "WebFetch"},
    "qwen": {"shell_tool": "run_shell_command", "search_tool": "web_search", "fetch_tool": "web_fetch"},
}
_GENERIC_TOOL_NAMES = {"shell_tool": "your shell tool", "search_tool": "your web search tool", "fetch_tool": "your web page fetch tool"}

_TURKISH_CHARS_RE = re.compile(r"[çğışöüÇĞİŞÖÜ]")
_TURKISH_WORDS_RE = re.compile(
    r"\b(ne|bu|şu|nasıl|nasil|neden|niye|mı|mi|mu|mü|var|yok|bi|bir|diye|için|icin|ile|ve|ama|"
    r"hangi|nerde|nerede|kaç|kac|iyi|olur|yap|yapayım|seçeyim|lazım|lazim|bunu|şunu|oyun|build)\b",
    re.IGNORECASE,
)


def _looks_turkish(text: str) -> bool:
    text = text or ""
    if _TURKISH_CHARS_RE.search(text):
        return True
    # Distinct words: one repeated word proves nothing, and "build" is as much English as Turkish
    words = {w.lower() for w in _TURKISH_WORDS_RE.findall(text)} - {"build"}
    return len(words) >= 2


# Only Spanish-specific characters take the single-character fast path: áéíóú also appear in
# English loanwords ('café') and other languages, where the word list below is the safer route.
_SPANISH_CHARS_RE = re.compile(r"[ñ¿¡Ñ]")
_SPANISH_WORDS_RE = re.compile(
    r"\b(qu[eé]|c[oó]mo|cu[aá]l|d[oó]nde|gracias|hola|quiero|necesito|puedo|tengo|mejor|vida|"
    r"da[nñ]o|resistencia|objeto|ítem|arma|casco|botas|guantes|anillo|amuleto|cintur[oó]n|"
    r"gema|pasiva|ascendencia|da[nñ]ado|escudo|varita|arco|br[uú]jula)\b",
    re.IGNORECASE,
)


# CJK Unified Ideographs without Japanese Kana reliably indicates Chinese; Kana indicates Japanese.
_CJK_CHARS_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_CHARS_RE = re.compile(r"[\u3040-\u30ff]")
# Hangul syllables, plus single letters ('ㅇㅇ', 'ㅋㅋ') and the decomposed form macOS produces
_HANGUL_CHARS_RE = re.compile(r"[\uac00-\ud7a3\u3131-\u318e\u1100-\u11ff]")
_PORTUGUESE_CHARS_RE = re.compile(r"[ãõÃÕ]")
_PORTUGUESE_WORDS_RE = re.compile(
    r"\b(ol[aá]|obrigado|obrigada|voc[eê]|quais|preciso|quero|posso|tenho|melhor|dano|"
    r"resist[eê]ncia|elmo|luvas|anel|cinto|evas[aã]o|esp[ií]rito|passiva|ascend[eê]ncia|"
    r"varinha|cajado|machado|equipamento|muito|mais|isso|esse|essa|minha|meu)\b",
    re.IGNORECASE,
)
_FRENCH_CHARS_RE = re.compile(r"[œŒ]")
_FRENCH_WORDS_RE = re.compile(
    r"\b(bonjour|salut|merci|comment|pourquoi|quel|quelle|quels|quelles|vous|avec|pour|dans|"
    r"sur|mais|tr[eè]s|mieux|meilleur|meilleure|objet|arme|casque|bottes|gants|bague|amulette|"
    r"ceinture|bouclier|vie|d[eé]g[aâ]ts|r[eé]sistance|gemme|passif|ascendance|armure|esquive|"
    r"b[aâ]ton|baguette)\b",
    re.IGNORECASE,
)


def _looks_japanese(text: str) -> bool:
    return bool(_KANA_CHARS_RE.search(text or ""))


def _looks_korean(text: str) -> bool:
    return bool(_HANGUL_CHARS_RE.search(text or ""))


def _looks_chinese(text: str) -> bool:
    text = text or ""
    return bool(_CJK_CHARS_RE.search(text)) and not bool(_KANA_CHARS_RE.search(text))


def _looks_portuguese(text: str) -> bool:
    text = text or ""
    if _PORTUGUESE_CHARS_RE.search(text):
        return True
    words = {w.lower() for w in _PORTUGUESE_WORDS_RE.findall(text)}
    return len(words) >= 2


def _looks_french(text: str) -> bool:
    text = text or ""
    if _FRENCH_CHARS_RE.search(text):
        return True
    words = {w.lower() for w in _FRENCH_WORDS_RE.findall(text)}
    return len(words) >= 2


def _looks_spanish(text: str) -> bool:
    text = text or ""
    if _SPANISH_CHARS_RE.search(text):
        return True
    # Distinct words: one repeated word proves nothing, and "build" is as much English as Spanish
    words = {w.lower() for w in _SPANISH_WORDS_RE.findall(text)}
    return len(words) >= 2


def _language_directive(latest_user_text: str) -> str:
    """Closing reminder placed after the user's message, where every CLI's model honours it."""
    if _looks_japanese(latest_user_text):
        return (
            "IMPORTANT: The user wrote in Japanese. Write your entire answer in Japanese. "
            "Keep official PoE 2 item, skill, ascendancy, passive node and league names in English."
        )
    if _looks_korean(latest_user_text):
        return (
            "IMPORTANT: The user wrote in Korean. Write your entire answer in Korean. "
            "Keep official PoE 2 item, skill, ascendancy, passive node and league names in English."
        )
    if _looks_chinese(latest_user_text):
        return (
            "IMPORTANT: The user wrote in Chinese. Write your entire answer in Chinese "
            "(matching Traditional or Simplified Chinese as used by the user). "
            "Keep official PoE 2 item, skill, ascendancy, passive node and league names in English."
        )
    if _looks_portuguese(latest_user_text):
        return (
            "IMPORTANT: The user wrote in Portuguese. Write your entire answer in Portuguese. "
            "Keep official PoE 2 item, skill, ascendancy, passive node and league names in English."
        )
    if _looks_spanish(latest_user_text):
        return (
            "IMPORTANT: The user wrote in Spanish. Write your entire answer in Spanish. "
            "Keep official PoE 2 item, skill, ascendancy, passive node and league names in English."
        )
    if _looks_french(latest_user_text):
        return (
            "IMPORTANT: The user wrote in French. Write your entire answer in French. "
            "Keep official PoE 2 item, skill, ascendancy, passive node and league names in English."
        )
    if _looks_turkish(latest_user_text):
        return (
            "IMPORTANT: The user wrote in Turkish. Write your entire answer in Turkish. "
            "Keep official PoE 2 item, skill, ascendancy, passive node and league names in English."
        )
    return "Answer in the same language as the user's latest message."


def _build_system_prompt(sources_mode: str, provider: str = "agy") -> str:
    mobalytics_hint = (
        ", and especially `site:mobalytics.gg/poe-2/builds` since **+ Mobalytics** mode is ACTIVE (compare against Mobalytics meta builds!)"
        if sources_mode == "full"
        else " (do NOT search mobalytics.gg unless explicitly asked, since Wiki Only mode is active)"
    )
    return BASE_SYSTEM_PROMPT.format(
        python_exe=_python_for_shell(),
        no_working_notes=_NO_WORKING_NOTES,
        mobalytics_hint=mobalytics_hint,
        **_CLI_TOOL_NAMES.get(provider, _GENERIC_TOOL_NAMES),
    ).strip()


def _build_fresh_prompt(
    history: list[dict[str, str]],
    sources_mode: str,
    character_memory: dict[str, Any] | None = None,
    loaded_build: dict[str, Any] | None = None,
    precomputed_blocks: list[str] | None = None,
    provider: str = "agy",
) -> str:
    """Build a full initial/fallback prompt with priority budgeting. Never truncates system prompt or latest user message."""
    latest_user_text = str(history[-1].get("content") or "")
    parts: list[str] = [_build_system_prompt(sources_mode, provider)]

    mem_block = _format_character_memory(character_memory)
    if mem_block:
        parts.append(mem_block)

    build_block = _format_compact_build(loaded_build)
    if build_block:
        parts.append(build_block)

    prior_history = _format_recent_history(history)
    if prior_history:
        parts.append(f"## PRIOR CONVERSATION SUMMARY\n{prior_history}")

    if precomputed_blocks:
        parts.append("## PRECOMPUTED DETERMINISTIC DATA\n" + "\n\n".join(precomputed_blocks))

    parts.append(f"## LATEST USER MESSAGE\n{latest_user_text}")
    parts.append(
        "Use your tools as needed, then give a clear, accurate, grounded response. "
        + _language_directive(latest_user_text)
    )

    return "\n\n---\n\n".join(parts)


def _build_resumed_prompt(
    latest_user_text: str,
    *,
    context_changed: bool,
    character_memory: dict[str, Any] | None = None,
    loaded_build: dict[str, Any] | None = None,
    precomputed_blocks: list[str] | None = None,
) -> str:
    """Build a lightweight follow-up prompt for a resumed CLI conversation.

    The full build goes along only when it changed, but PoB2's few stat lines go with every message:
    a CLI that summarizes a long conversation can lose single numbers.
    """
    parts: list[str] = []

    if context_changed:
        delta_sections: list[str] = []
        mem_block = _format_character_memory(character_memory)
        if mem_block:
            delta_sections.append(mem_block)
        build_block = _format_compact_build(loaded_build)
        if build_block:
            delta_sections.append(build_block)
        if delta_sections:
            parts.append(
                "## UPDATED BUILD / CHARACTER CONTEXT (Supersedes earlier build data)\n\n"
                + "\n\n".join(delta_sections)
            )
    elif loaded_build:
        stats = _format_pob_calculated_stats(loaded_build.get("pob_stats"), loaded_build.get("pob_config"))
        if stats:
            parts.append("\n".join(stats).strip())

    if precomputed_blocks:
        parts.append("## PRECOMPUTED DETERMINISTIC DATA\n" + "\n\n".join(precomputed_blocks))

    parts.append(latest_user_text)
    parts.append(_language_directive(latest_user_text))
    return "\n\n---\n\n".join(parts)


def _cli_subprocess_kwargs() -> dict[str, Any]:
    return {"start_new_session": True} if sys.platform != "win32" else {}


def _kill_cli(proc: asyncio.subprocess.Process) -> None:
    """End a CLI and everything it started.

    On Windows npm CLIs start through a ``.cmd`` shim: killing the shim alone leaves the real CLI
    running and using quota, so the whole process tree is ended. On POSIX, if the CLI was started
    in its own session, kill its process group.
    """
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError):
            logger.warning("taskkill failed; ending only the CLI's own process", exc_info=True)
    else:
        try:
            pgid = os.getpgid(proc.pid)
            if pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
        except (OSError, AttributeError):
            pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass


async def _run_agy_turn(
    agy_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via `agy --input-format stream-json --output-format stream-json` over stdin."""
    cmd = [
        agy_path,
        "--model",
        model,
        "--mode",
        "auto",
        "--dangerously-skip-permissions",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
    ]
    if conversation_id:
        cmd.extend(["--conversation", conversation_id])

    proc: asyncio.subprocess.Process | None = None
    captured_conv_id = conversation_id or ""
    streamed_any_delta = False

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )

        assert proc.stdin is not None
        assert proc.stdout is not None

        ndjson_msg = (
            json.dumps(
                {"event": "user", "message": {"content": prompt}},
                ensure_ascii=False,
            )
            + "\n"
        )
        proc.stdin.write(ndjson_msg.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue

            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("event")
            if ev_type == "init":
                cid = str(ev.get("conversation_id") or "").strip()
                if cid:
                    captured_conv_id = cid
            elif ev_type == "step_update":
                su = ev.get("step_update") or {}
                stype = su.get("step_type")
                if stype == "agent_response":
                    delta = su.get("text_delta") or ""
                    if delta:
                        streamed_any_delta = True
                        yield {"type": "token", "text": delta}
                elif stype == "tool" and su.get("state") == "ACTIVE":
                    tname = str(su.get("tool_name") or "tool")
                    tinfo = su.get("tool_info") or {}
                    tparams = tinfo.get("parameters") if isinstance(tinfo, dict) else {}
                    yield {
                        "type": "status",
                        "tool": tname,
                        "label": _describe_agy_tool(tname, tparams or {}),
                    }
            elif ev_type == "result":
                res = ev.get("result") or {}
                cid = str(res.get("conversation_id") or "").strip()
                if cid:
                    captured_conv_id = cid
                if res.get("status") == "ERROR":
                    yield {
                        "type": "_turn_error",
                        "message": res.get("error") or "Assistant CLI returned an error.",
                        "streamed_any_delta": streamed_any_delta,
                    }
                    return
                yield {
                    "type": "_turn_result",
                    "conversation_id": captured_conv_id,
                    "response": res.get("response") or "",
                    "usage": res.get("usage") or {},
                    "streamed_any_delta": streamed_any_delta,
                }
                break

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"Assistant CLI exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or shorten the query.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from agy CLI")
        yield {
            "type": "_turn_error",
            "message": f"Assistant CLI error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _run_qwen_turn(
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via Qwen Code (`qwen --output-format stream-json --yolo`)."""
    cmd = [bin_path, "--output-format", "stream-json", "--yolo"]
    if model:
        cmd.extend(["-m", model])
    if conversation_id:
        cmd.extend(["--resume", conversation_id])

    proc: asyncio.subprocess.Process | None = None
    captured_conv_id = conversation_id or ""
    streamed_any_delta = False
    collected_text: list[str] = []

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("type")
            if ev_type == "init":
                sid = str(ev.get("session_id") or "").strip()
                if sid:
                    captured_conv_id = sid
            elif ev_type == "message" and ev.get("role") == "assistant":
                chunk = ev.get("content") or ""
                if isinstance(chunk, str) and chunk:
                    streamed_any_delta = True
                    collected_text.append(chunk)
                    yield {"type": "token", "text": chunk}
            elif ev_type == "tool_use":
                tname = str(ev.get("tool_name") or ev.get("name") or "tool")
                tparams = ev.get("parameters") if isinstance(ev.get("parameters"), dict) else {}
                yield {
                    "type": "status",
                    "tool": tname,
                    "label": _describe_agy_tool(tname, tparams),
                }
            elif ev_type == "error":
                msg = str(ev.get("message") or ev.get("error") or "Qwen Code returned an error.")
                yield {
                    "type": "_turn_error",
                    "message": msg,
                    "streamed_any_delta": streamed_any_delta,
                }
                return
            elif ev_type == "result":
                sid = str(ev.get("session_id") or "").strip()
                if sid:
                    captured_conv_id = sid
                if str(ev.get("status") or "").lower() == "error":
                    yield {
                        "type": "_turn_error",
                        "message": str(ev.get("error") or "Qwen Code returned an error."),
                        "streamed_any_delta": streamed_any_delta,
                    }
                    return
                stats = ev.get("stats") or ev.get("usage") or {}
                yield {
                    "type": "_turn_result",
                    "conversation_id": captured_conv_id,
                    "response": str(ev.get("response") or "".join(collected_text)),
                    "usage": {
                        "input_tokens": stats.get("input_tokens", 0) or 0,
                        "output_tokens": stats.get("output_tokens", 0) or 0,
                        "cache_read_tokens": stats.get("cached", 0) or 0,
                    },
                    "streamed_any_delta": streamed_any_delta,
                }
                break

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"Qwen Code exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }
        elif not collected_text and proc.returncode == 0:
            yield {
                "type": "_turn_result",
                "conversation_id": captured_conv_id,
                "response": "",
                "usage": {},
                "streamed_any_delta": streamed_any_delta,
            }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or shorten the query.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from qwen CLI")
        yield {
            "type": "_turn_error",
            "message": f"Qwen Code error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _run_codex_turn(
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
    image_paths: list[str] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via OpenAI Codex CLI (`codex --search exec --json --sandbox workspace-write -`)."""
    del conversation_id  # Codex exec runs statelessly with recent history in prompt
    cmd = [
        bin_path,
        "--search",
        "exec",
        "--json",
        "--skip-git-repo-check",
        # The default read-only sandbox has no network: poe2_tool.py could not reach the wiki or
        # trade site, nor save its state in backend/data
        "--sandbox",
        "workspace-write",
        "-c",
        "sandbox_workspace_write.network_access=true",
    ]
    if model:
        cmd.extend(["-m", model])
    for img_path in image_paths or []:
        cmd.extend(["-i", img_path])
    cmd.append("-")

    proc: asyncio.subprocess.Process | None = None
    streamed_any_delta = False
    collected_text: list[str] = []
    pending_message = ""
    usage: dict[str, int] = {}

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("type")
            if ev_type in ("item.delta", "agent_message_delta"):
                delta = str(ev.get("delta") or "")
                if delta:
                    streamed_any_delta = True
                    collected_text.append(delta)
                    yield {"type": "token", "text": delta}
            elif ev_type == "item.started":
                item = ev.get("item") or {}
                itype = str(item.get("type") or "")
                if itype == "command_execution":
                    cmd_str = str(item.get("command") or "")
                    yield {
                        "type": "status",
                        "tool": "run_command",
                        "label": _describe_agy_tool("run_command", {"CommandLine": cmd_str}),
                    }
                elif itype == "web_search":
                    q = str(item.get("query") or "")
                    yield {
                        "type": "status",
                        "tool": "search_web",
                        "label": f"Searching web: {q[:60]}..." if q else "Searching web...",
                    }
            elif ev_type == "item.completed":
                item = ev.get("item") or {}
                if item.get("type") == "agent_message":
                    text = str(item.get("text") or "")
                    # Codex can complete several progress messages before its final answer.
                    if text:
                        pending_message = text
            elif ev_type == "turn.completed":
                u = ev.get("usage") or {}
                usage = {
                    "input_tokens": u.get("input_tokens", 0) or 0,
                    "output_tokens": u.get("output_tokens", 0) or 0,
                    "cache_read_tokens": u.get("cached_input_tokens", 0) or 0,
                }
            elif ev_type in ("turn.failed", "error"):
                err = ev.get("error")
                msg = (
                    err.get("message")
                    if isinstance(err, dict)
                    else str(err or ev.get("message") or "Codex CLI returned an error.")
                )
                yield {
                    "type": "_turn_error",
                    "message": msg,
                    "streamed_any_delta": streamed_any_delta,
                }
                return

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"Codex CLI exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }
            return

        if pending_message and not streamed_any_delta:
            collected_text.append(pending_message)
            streamed_any_delta = True
            yield {"type": "token", "text": pending_message}

        yield {
            "type": "_turn_result",
            "conversation_id": "",
            "response": "".join(collected_text),
            "usage": usage,
            "streamed_any_delta": streamed_any_delta,
        }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or shorten the query.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from codex CLI")
        yield {
            "type": "_turn_error",
            "message": f"Codex CLI error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _run_claude_turn(
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via Claude Code CLI (`claude -p --output-format stream-json --verbose`)."""
    cmd = [
        bin_path,
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--dangerously-skip-permissions",
    ]
    if model:
        cmd.extend(["--model", model])
    if conversation_id:
        cmd.extend(["--resume", conversation_id])

    proc: asyncio.subprocess.Process | None = None
    captured_conv_id = conversation_id or ""
    streamed_any_delta = False
    collected_text: list[str] = []
    new_block = False

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("type")
            if ev_type == "system" and ev.get("subtype") == "init":
                sid = str(ev.get("session_id") or "").strip()
                if sid:
                    captured_conv_id = sid
            elif ev_type == "system" and ev.get("subtype") == "compact_boundary":
                yield {"type": "_compacted"}
            elif ev_type == "stream_event":
                inner = ev.get("event") or {}
                if inner.get("type") == "content_block_start":
                    # Text written before and after a tool call arrives as separate blocks
                    new_block = bool(collected_text)
                elif inner.get("type") == "content_block_delta":
                    delta_obj = inner.get("delta") or {}
                    if delta_obj.get("type") == "text_delta":
                        chunk = str(delta_obj.get("text") or "")
                        if chunk:
                            if new_block:
                                chunk = "\n\n" + chunk
                                new_block = False
                            streamed_any_delta = True
                            collected_text.append(chunk)
                            yield {"type": "token", "text": chunk}
            elif ev_type == "assistant":
                msg = ev.get("message") or {}
                for block in msg.get("content") or []:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_use":
                        tname = str(block.get("name") or "tool")
                        tinput = block.get("input") if isinstance(block.get("input"), dict) else {}
                        norm_name = {
                            "bash": "run_command",
                            "websearch": "search_web",
                            "webfetch": "read_url_content",
                        }.get(tname.lower(), tname)
                        norm_params = (
                            {"CommandLine": tinput.get("command", "")}
                            if norm_name == "run_command"
                            else tinput
                        )
                        yield {
                            "type": "status",
                            "tool": tname,
                            "label": _describe_agy_tool(norm_name, norm_params),
                        }
            elif ev_type == "result":
                sid = str(ev.get("session_id") or "").strip()
                if sid:
                    captured_conv_id = sid
                if ev.get("is_error") or ev.get("subtype") == "error_during_execution":
                    yield {
                        "type": "_turn_error",
                        "message": str(ev.get("result") or "Claude CLI returned an error."),
                        "streamed_any_delta": streamed_any_delta,
                    }
                    return
                u = ev.get("usage") or {}
                yield {
                    "type": "_turn_result",
                    "conversation_id": captured_conv_id,
                    "response": str(ev.get("result") or "".join(collected_text)),
                    "usage": {
                        "input_tokens": u.get("input_tokens", 0) or 0,
                        "output_tokens": u.get("output_tokens", 0) or 0,
                        "cache_read_tokens": u.get("cache_read_input_tokens", 0) or 0,
                    },
                    "streamed_any_delta": streamed_any_delta,
                }
                break

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"Claude CLI exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or shorten the query.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from claude CLI")
        yield {
            "type": "_turn_error",
            "message": f"Claude CLI error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _run_opencode_turn(
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
    image_paths: list[str] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via OpenCode CLI (`opencode run --format json`)."""
    cmd = [bin_path, "run", "--format", "json"]
    if model:
        cmd.extend(["--model", model])
    if conversation_id:
        cmd.extend(["--session", conversation_id])
    for img_path in image_paths or []:
        cmd.extend(["-f", img_path])

    proc: asyncio.subprocess.Process | None = None
    captured_conv_id = conversation_id or ""
    streamed_any_delta = False
    collected_text: list[str] = []
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
    }

    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.setdefault(
        "OPENCODE_PERMISSION",
        json.dumps({"*": "allow", "edit": "deny", "write": "deny"}),
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env=env,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
            sid = str(
                ev.get("sessionID")
                or ev.get("session_id")
                or part.get("sessionID")
                or ""
            ).strip()
            if sid:
                captured_conv_id = sid

            ev_type = ev.get("type")
            if ev_type == "text":
                chunk = str(part.get("text") or ev.get("text") or "")
                if chunk:
                    streamed_any_delta = True
                    collected_text.append(chunk)
                    yield {"type": "token", "text": chunk}
            elif ev_type == "tool_use":
                tname = str(part.get("tool") or ev.get("tool") or "tool")
                state = part.get("state") if isinstance(part.get("state"), dict) else {}
                tinput = (
                    state.get("input") if isinstance(state.get("input"), dict) else {}
                )
                lower_name = tname.lower()
                if lower_name in ("bash", "shell"):
                    norm_name = "run_command"
                    norm_params = {"CommandLine": tinput.get("command", "")}
                elif lower_name in ("webfetch", "web_fetch"):
                    norm_name = "read_url_content"
                    norm_params = {"url": tinput.get("url", "")}
                elif lower_name in ("websearch", "web_search"):
                    norm_name = "search_web"
                    norm_params = {"query": tinput.get("query", "")}
                else:
                    norm_name = tname
                    norm_params = tinput
                yield {
                    "type": "status",
                    "tool": tname,
                    "label": _describe_agy_tool(norm_name, norm_params),
                }
            elif ev_type == "step_finish":
                tokens = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
                cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
                usage["input_tokens"] += int(tokens.get("input", 0) or 0)
                usage["output_tokens"] += int(tokens.get("output", 0) or 0)
                usage["cache_read_tokens"] += int(cache.get("read", 0) or 0)
            elif ev_type == "error":
                err = ev.get("error")
                if isinstance(err, dict):
                    err_data = err.get("data") if isinstance(err.get("data"), dict) else {}
                    msg = str(
                        err_data.get("message")
                        or err.get("message")
                        or err.get("name")
                        or "OpenCode CLI returned an error."
                    )
                else:
                    msg = str(err or ev.get("message") or "OpenCode CLI returned an error.")
                yield {
                    "type": "_turn_error",
                    "message": msg,
                    "streamed_any_delta": streamed_any_delta,
                }
                return

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"OpenCode CLI exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }
            return

        yield {
            "type": "_turn_result",
            "conversation_id": captured_conv_id,
            "response": "".join(collected_text),
            "usage": usage,
            "streamed_any_delta": streamed_any_delta,
        }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or shorten the query.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from opencode CLI")
        yield {
            "type": "_turn_error",
            "message": f"OpenCode CLI error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _run_cursor_turn(
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via Cursor Agent CLI (`agent -p --output-format stream-json --stream-partial-output --force`)."""
    cmd = [
        bin_path,
        "-p",
        "--output-format",
        "stream-json",
        "--stream-partial-output",
        "--force",
    ]
    if model:
        cmd.extend(["--model", model])
    if conversation_id:
        cmd.extend(["--resume", conversation_id])

    proc: asyncio.subprocess.Process | None = None
    captured_conv_id = conversation_id or ""
    streamed_any_delta = False
    collected_text: list[str] = []

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("type")
            if ev_type == "system" and ev.get("subtype") == "init":
                sid = str(ev.get("session_id") or "").strip()
                if sid:
                    captured_conv_id = sid
            elif ev_type == "assistant":
                # With --stream-partial-output, incremental chunks carry timestamp_ms;
                # skip the final duplicate summary block if deltas already streamed.
                if streamed_any_delta and "timestamp_ms" not in ev:
                    continue
                msg = ev.get("message") or {}
                for block in msg.get("content") or []:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        chunk = str(block.get("text") or "")
                        if chunk:
                            streamed_any_delta = True
                            collected_text.append(chunk)
                            yield {"type": "token", "text": chunk}
            elif ev_type == "tool_call" and ev.get("subtype") == "started":
                tc = ev.get("tool_call") or {}
                tname = str(next(iter(tc.keys()), "tool")) if isinstance(tc, dict) else "tool"
                yield {
                    "type": "status",
                    "tool": tname,
                    "label": _describe_agy_tool(tname, {}),
                }
            elif ev_type == "result":
                sid = str(ev.get("session_id") or "").strip()
                if sid:
                    captured_conv_id = sid
                if ev.get("is_error") or ev.get("subtype") == "error":
                    yield {
                        "type": "_turn_error",
                        "message": str(ev.get("result") or "Cursor CLI returned an error."),
                        "streamed_any_delta": streamed_any_delta,
                    }
                    return
                u = ev.get("usage") or {}
                yield {
                    "type": "_turn_result",
                    "conversation_id": captured_conv_id,
                    "response": str(ev.get("result") or "".join(collected_text)),
                    "usage": {
                        "input_tokens": u.get("input_tokens", 0) or 0,
                        "output_tokens": u.get("output_tokens", 0) or 0,
                        "cache_read_tokens": u.get("cache_read_input_tokens", 0) or 0,
                    },
                    "streamed_any_delta": streamed_any_delta,
                }
                break

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"Cursor CLI exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or start a new chat.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from cursor CLI")
        yield {
            "type": "_turn_error",
            "message": f"Cursor CLI error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _run_copilot_turn(
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via GitHub Copilot CLI (`copilot --allow-all-tools --allow-all-urls --silent`)."""
    del conversation_id
    # No -p: it takes the next argument as the prompt and makes Copilot ignore stdin, where ours goes
    cmd = [bin_path, "--allow-all-tools", "--allow-all-urls", "--silent"]
    if model:
        cmd.extend(["--model", model])

    proc: asyncio.subprocess.Process | None = None
    streamed_any_delta = False
    collected_text: list[str] = []

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_chunk = await asyncio.wait_for(
                proc.stdout.read(256), timeout=timeout_seconds
            )
            if not raw_chunk:
                break
            chunk = raw_chunk.decode("utf-8", errors="replace")
            if chunk:
                streamed_any_delta = True
                collected_text.append(chunk)
                yield {"type": "token", "text": chunk}

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"Copilot CLI exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }
            return

        yield {
            "type": "_turn_result",
            "conversation_id": "",
            "response": "".join(collected_text),
            "usage": {},
            "streamed_any_delta": streamed_any_delta,
        }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or start a new chat.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from copilot CLI")
        yield {
            "type": "_turn_error",
            "message": f"Copilot CLI error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _run_amp_turn(
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via Sourcegraph Amp CLI (`amp -x --stream-json --dangerously-allow-all`)."""
    del conversation_id
    cmd = [bin_path, "-x", "--stream-json", "--dangerously-allow-all"]
    if model:
        cmd.extend(["--model", model])

    proc: asyncio.subprocess.Process | None = None
    streamed_any_delta = False
    collected_text: list[str] = []
    usage: dict[str, int] = {}

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("type")
            if ev_type == "assistant":
                msg = ev.get("message") or {}
                for block in msg.get("content") or []:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        chunk = str(block.get("text") or "")
                        if chunk:
                            streamed_any_delta = True
                            collected_text.append(chunk)
                            yield {"type": "token", "text": chunk}
                    elif btype == "tool_use":
                        tname = str(block.get("name") or "tool")
                        tinput = block.get("input") if isinstance(block.get("input"), dict) else {}
                        norm_name = "run_command" if tname.lower() in ("bash", "shell") else tname
                        norm_params = (
                            {"CommandLine": tinput.get("command", tinput.get("cmd", ""))}
                            if norm_name == "run_command"
                            else tinput
                        )
                        yield {
                            "type": "status",
                            "tool": tname,
                            "label": _describe_agy_tool(norm_name, norm_params),
                        }
            elif ev_type == "result":
                if ev.get("is_error") or ev.get("subtype") == "error_during_execution":
                    yield {
                        "type": "_turn_error",
                        "message": str(ev.get("result") or ev.get("error") or "Amp CLI returned an error."),
                        "streamed_any_delta": streamed_any_delta,
                    }
                    return
                u = ev.get("usage") or {}
                usage = {
                    "input_tokens": u.get("input_tokens", 0) or 0,
                    "output_tokens": u.get("output_tokens", 0) or 0,
                    "cache_read_tokens": u.get("cache_read_input_tokens", 0) or 0,
                }
                res_text = str(ev.get("result") or "")
                if res_text and not streamed_any_delta:
                    streamed_any_delta = True
                    collected_text.append(res_text)
                    yield {"type": "token", "text": res_text}
                break
            elif ev_type == "error":
                yield {
                    "type": "_turn_error",
                    "message": str(ev.get("message") or ev.get("error") or "Amp CLI returned an error."),
                    "streamed_any_delta": streamed_any_delta,
                }
                return

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"Amp CLI exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }
            return

        yield {
            "type": "_turn_result",
            "conversation_id": "",
            "response": "".join(collected_text),
            "usage": usage,
            "streamed_any_delta": streamed_any_delta,
        }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or start a new chat.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from amp CLI")
        yield {
            "type": "_turn_error",
            "message": f"Amp CLI error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _run_goose_turn(
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Execute one turn via Block Goose CLI (`goose run --output-format stream-json -q -i -`)."""
    del conversation_id
    cmd = [bin_path, "run", "--output-format", "stream-json", "-q", "-i", "-"]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if model:
        env["GOOSE_MODEL"] = model

    proc: asyncio.subprocess.Process | None = None
    streamed_any_delta = False
    collected_text: list[str] = []

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=CLI_STREAM_READ_LIMIT,
            cwd=str(BACKEND_DIR),
            **_cli_subprocess_kwargs(),
            env=env,
        )
        assert proc.stdin is not None
        assert proc.stdout is not None

        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        while True:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=timeout_seconds
            )
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if not line.startswith("{"):
                streamed_any_delta = True
                collected_text.append(line + "\n")
                yield {"type": "token", "text": line + "\n"}
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("type")
            if ev_type == "message":
                msg = ev.get("message") or {}
                if msg.get("role") == "assistant":
                    for item in msg.get("content") or []:
                        if not isinstance(item, dict):
                            continue
                        if item.get("type") == "text":
                            chunk = str(item.get("text") or "")
                            if chunk:
                                streamed_any_delta = True
                                collected_text.append(chunk)
                                yield {"type": "token", "text": chunk}
                        elif item.get("type") == "toolRequest":
                            tc = item.get("toolCall") or {}
                            val = tc.get("value") if isinstance(tc, dict) else {}
                            tname = str((val or {}).get("name") or "tool")
                            yield {
                                "type": "status",
                                "tool": tname,
                                "label": _describe_agy_tool(tname, {}),
                            }
            elif ev_type == "error":
                yield {
                    "type": "_turn_error",
                    "message": str(ev.get("error") or ev.get("message") or "Goose CLI returned an error."),
                    "streamed_any_delta": streamed_any_delta,
                }
                return

        await proc.wait()
        if proc.returncode and proc.returncode != 0 and not streamed_any_delta:
            stderr_text = (
                (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
                if proc.stderr
                else ""
            )
            yield {
                "type": "_turn_error",
                "message": f"Goose CLI exited with code {proc.returncode}: {stderr_text[:400]}",
                "streamed_any_delta": streamed_any_delta,
            }
            return

        yield {
            "type": "_turn_result",
            "conversation_id": "",
            "response": "".join(collected_text),
            "usage": {},
            "streamed_any_delta": streamed_any_delta,
        }

    except asyncio.TimeoutError:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        yield {
            "type": "_turn_error",
            "message": "Request timed out. Try again or start a new chat.",
            "streamed_any_delta": streamed_any_delta,
        }
    except Exception as exc:
        if proc and proc.returncode is None:
            _kill_cli(proc)
        logger.exception("Error streaming from goose CLI")
        yield {
            "type": "_turn_error",
            "message": f"Goose CLI error: {exc}",
            "streamed_any_delta": streamed_any_delta,
        }
    finally:
        # A turn cancelled mid-read (Stop, server shutdown) must not leave the CLI running
        if proc and proc.returncode is None:
            _kill_cli(proc)


async def _stream_cli_attempt(
    provider: str,
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None,
    image_paths: list[str] | None,
    collected_tokens: list[str],
    state: dict[str, Any],
) -> AsyncGenerator[dict[str, Any], None]:
    """Run one CLI turn, forwarding tokens/status and recording ok/error/usage in ``state``."""
    async for ev in _run_cli_turn(
        provider=provider,
        bin_path=bin_path,
        model=model,
        prompt=prompt,
        timeout_seconds=timeout_seconds,
        conversation_id=conversation_id,
        image_paths=image_paths or None,
    ):
        etype = ev.get("type")
        if etype == "token":
            collected_tokens.append(ev["text"])
            state["streamed"] = True
            yield ev
        elif etype == "status":
            yield ev
        elif etype == "_compacted":
            state["compacted"] = True
        elif etype == "_turn_result":
            state["ok"] = True
            state["conv_id"] = ev.get("conversation_id") or conversation_id or ""
            full_resp_text = ev.get("response") or ""
            state["response"] = full_resp_text
            state["usage"] = ev.get("usage") or {}
            _note_answered_request(provider, model)
            if not ev.get("streamed_any_delta") and full_resp_text:
                collected_tokens.append(full_resp_text)
                yield {"type": "token", "text": full_resp_text}
        elif etype == "_turn_error":
            state["error"] = ev.get("message") or "Assistant CLI error."
            state["streamed"] = bool(state.get("streamed") or ev.get("streamed_any_delta"))
            return


async def _run_cli_turn(
    provider: str,
    bin_path: str,
    model: str,
    prompt: str,
    timeout_seconds: int,
    conversation_id: str | None = None,
    image_paths: list[str] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    kwargs: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "timeout_seconds": timeout_seconds,
        "conversation_id": conversation_id,
    }
    if provider == "qwen":
        runner = _run_qwen_turn
    elif provider == "codex":
        runner = _run_codex_turn
        kwargs["image_paths"] = image_paths
    elif provider == "claude":
        runner = _run_claude_turn
    elif provider == "opencode":
        runner = _run_opencode_turn
        kwargs["image_paths"] = image_paths
    elif provider == "cursor":
        runner = _run_cursor_turn
    elif provider == "copilot":
        runner = _run_copilot_turn
    elif provider == "amp":
        runner = _run_amp_turn
    elif provider == "goose":
        runner = _run_goose_turn
    else:
        runner = _run_agy_turn

    async for ev in runner(bin_path, **kwargs):
        yield ev


async def run_cli_oneshot(prompt: str, timeout_seconds: int = 90) -> str | None:
    """Ask the configured CLI (then the fallback CLI) one stand-alone question and return its full reply.

    Used for small background jobs such as translating a copied item; no session, no streaming.
    """
    attempts, _notes = _plan_cli_attempts("", "fast", "wiki_only")
    for att in attempts:
        state: dict[str, Any] = {}
        tokens: list[str] = []
        try:
            async for _ev in _stream_cli_attempt(
                provider=att["provider"],
                bin_path=att["bin_path"],
                model=att["model"],
                prompt=prompt,
                timeout_seconds=timeout_seconds,
                conversation_id=None,
                image_paths=None,
                collected_tokens=tokens,
                state=state,
            ):
                pass
        except Exception as exc:  # a broken CLI must not take the caller down
            logger.warning("One-shot %s CLI call failed: %s", att["provider"], exc)
            continue
        if state.get("ok"):
            return state.get("response") or "".join(tokens)
        if _is_quota_error(state.get("error")):
            _mark_quota_cooldown(att["provider"], att["model"], state.get("error"))
        logger.info("One-shot %s CLI call returned an error: %s", att["provider"], state.get("error"))
    return None


def _save_attached_images(
    images: list[str],
    base_dir: Path | None = None,
) -> tuple[Path | None, list[str]]:
    """Decode base64 data:image/ URLs into a workspace-local temp dir so all CLI providers can read them."""
    saved: list[str] = []
    upload_dir: Path | None = None
    root_dir = base_dir or TMP_UPLOADS_DIR

    for idx, data_url in enumerate(images, start=1):
        try:
            header, b64_data = data_url.split(",", 1)
            mime = header.split(";")[0].removeprefix("data:").strip().lower()
            ext = _IMAGE_EXT_BY_MIME.get(mime, ".png")
            raw = base64.b64decode(b64_data, validate=False)
        except (ValueError, IndexError):
            continue
        if not raw:
            continue
        if upload_dir is None:
            upload_dir = root_dir / uuid.uuid4().hex
            upload_dir.mkdir(parents=True, exist_ok=True)
        path = upload_dir / f"screenshot_{idx}{ext}"
        path.write_bytes(raw)
        saved.append(str(path))

    return upload_dir, saved


def _cleanup_temp_images(upload_dir: Path | None) -> None:
    if upload_dir is None:
        return
    try:
        shutil.rmtree(upload_dir, ignore_errors=True)
    except OSError:
        pass


def _parse_items_for_chat(raw_text: str) -> list[dict[str, Any]]:
    """Parse pasted items; a non-English one also gets its English text, so the model need not guess it.

    ``english_text`` comes from the game's own text table (or an AI translation the overlay already
    cached). Lines neither knows stay as copied and are listed in ``untranslated_lines``.
    """
    items: list[dict[str, Any]] = []
    for text, item in parse_poe2_items_with_text(raw_text):
        items.append(item)
        offline = translate_item_offline(text)
        if offline.get("source") == "english":
            continue
        english = offline["text"] if offline.get("ok") else english_text_for_metrics(text)
        if not english:
            continue
        apply_english_metrics(item, english)
        item["english_text"] = english
        if offline.get("note"):
            item["translation_note"] = offline["note"]
        missing = [line for line in offline.get("unknown") or [] if line in english]
        if missing:
            item["untranslated_lines"] = missing
    return items


_ENGLISH_ITEM_TEXT_NOTE = (
    "`english_text` is the same item in English, as the game words it. Take the base type and "
    "mods from it and treat them as confirmed: do not say the base could not be read from the user's "
    "client language. A rare item's random name can stay in that language; use it as is. "
    "Only `untranslated_lines` (if present) are not covered by it.\n"
)


def _extract_attached_pasted_items(
    attached_elements: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate Ctrl+C pasted item cards from dragged build elements and parse them deterministically."""
    pasted_parsed: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    for el in attached_elements or []:
        data = el.get("data") if isinstance(el, dict) else None
        if isinstance(data, dict) and data.get("source") == "pasted_item":
            raw_text = str(data.get("raw_text") or "").strip()
            if raw_text and is_poe_item_text(raw_text):
                pasted_parsed.extend(_parse_items_for_chat(raw_text))
            elif isinstance(data.get("parsed"), dict):
                pasted_parsed.append(data["parsed"])
        else:
            remaining.append(el)
    return pasted_parsed, remaining


def _pasted_item_texts(user_text: str, attached_elements: list[dict[str, Any]] | None) -> list[str]:
    """Raw text of every item pasted into the message or attached from the paste card."""
    raw_texts = [user_text] if is_poe_item_text(user_text) else []
    for el in attached_elements or []:
        data = el.get("data") if isinstance(el, dict) else None
        if isinstance(data, dict) and data.get("source") == "pasted_item":
            raw = str(data.get("raw_text") or "").strip()
            if raw and is_poe_item_text(raw):
                raw_texts.append(raw)
    return [text for raw in raw_texts for text, _ in parse_poe2_items_with_text(raw)]


def _item_rune_summary(item: dict[str, Any]) -> dict[str, Any] | None:
    runes = [str(r) for r in (item.get("runes") or []) if r]
    rune_mods = [str(m) for m in (item.get("rune_mods") or []) if m]
    sockets = int(item.get("sockets") or 0)
    filled = len(runes) if runes else len(rune_mods)
    total = max(sockets, filled)
    if total <= 0:
        return None
    out: dict[str, Any] = {"sockets": total, "empty_sockets": max(0, total - filled)}
    if runes:
        out["runes"] = runes
    if rune_mods:
        out["rune_mods"] = rune_mods
    return out


def _swap_for_prompt(comparison: dict[str, Any]) -> dict[str, Any]:
    """What the model needs of a comparison: the pasted item itself is already in the parser block."""
    candidate = comparison.get("candidate") or {}
    equipped = comparison.get("equipped") or {}
    keep = ("verdict", "summary", "deltas", "resistance_impact", "warnings", "character_unavailable", "character_pending")
    out: dict[str, Any] = {
        "item": candidate.get("name") or candidate.get("base_type"),
        "slot": comparison.get("matched_slot_label"),
        "replaces": equipped.get("name") or equipped.get("base_type"),
        **{k: comparison[k] for k in keep if comparison.get(k)},
    }
    cand_runes = _item_rune_summary(candidate)
    if cand_runes:
        out["candidate_runes"] = cand_runes
    eq_runes = _item_rune_summary(equipped)
    if eq_runes:
        out["equipped_runes"] = eq_runes
    return out


def _cards_to_store(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Comparison cards as saved with the answer: none may wait for a translation after a reload."""
    from app.overlay_state import overlay_hub

    stored = []
    for card in cards:
        comparison = card["comparison"]
        if comparison.get("character_pending"):
            latest = overlay_hub.latest_comparison
            if latest and overlay_hub.latest_comparison_raw == card["raw_text"] and not latest.get("character_pending"):
                comparison = latest
            else:
                comparison = {k: v for k, v in comparison.items() if k != "character_pending"}
                comparison["character_unavailable"] = character_unavailable(
                    "translation_failed", message="PoB2's result was not ready when this answer was saved."
                )
        stored.append({"raw_text": card["raw_text"], "comparison": comparison})
    return stored


_CHARACTER_RESULT_NOTE = (
    "`deltas.character` is the final result: the user's own PoB2 equipped the item and recalculated the "
    "whole character (skills, supports, passives, global mods). Quote its before/after numbers as the "
    "answer. Never say a PoB2 result is missing or still has to be confirmed when it is present. "
    "Mods in its `unsupported` list are not in those numbers.\n"
)


def _format_not_calculated_block(item_texts: list[str]) -> str:
    """Names pasted gear without a comparison, so the model does not judge it by its mod lines ("" for gems etc.)."""
    names = [
        str(item.get("name") or item.get("base_type") or "unknown item")
        for text in item_texts
        for item in parse_poe2_items(text)[:1]
        if infer_candidate_slots(item)
    ]
    if not names:
        return ""
    return (
        "### PASTED BUT NOT CALCULATED IN PoB2\n"
        f"PoB2 has no result for: {', '.join(names)}. Give no verdict on these from their mods. Say in one sentence that "
        "they were not calculated and that the user can paste them again on their own."
    )


def _format_swap_block(results: list[dict[str, Any]]) -> str:
    return (
        "### PASTED ITEM SWAPPED INTO THE BUILD (deterministic, calculated just now)\n"
        "Each entry puts the pasted item in `slot` in place of `replaces`. "
        + _CHARACTER_RESULT_NOTE
        + "`deltas.dps` is only the two weapons' tooltip DPS. Where `character_unavailable` is present, "
        "PoB2's result is missing for the reason it gives: say that reason in one sentence. With "
        "`character_pending` the item is still being translated: say the card updates itself when PoB2 is done. "
        "The user sees these numbers on a card above your answer, with an Equipped button, so give the verdict "
        "and the reasons instead of repeating every number.\n"
        "```json\n"
        + json.dumps(results, indent=2, ensure_ascii=False)
        + "\n```"
    )


def _format_overlay_compare_block(compares: list[dict[str, Any]]) -> str:
    """Prompt block for items the user Ctrl+C'd in game and compared against their equipped gear."""
    payload = []
    for el in compares:
        data = dict(el.get("data") or {})
        data.pop("source", None)
        payload.append(data)
    if all((data.get("deltas") or {}).get("character") for data in payload):
        return (
            "### IN-GAME ITEM SWAP COMPARISON (deterministic)\n"
            "The user copied `candidate` in game and wants to know whether to swap it in for `equipped`. "
            + _CHARACTER_RESULT_NOTE
            + "`deltas.dps` (if present) is only the two weapons' tooltip DPS.\n"
            "```json\n"
            + json.dumps(payload, indent=2, ensure_ascii=False)
            + "\n```"
        )
    return (
        "### IN-GAME ITEM SWAP COMPARISON (deterministic, from the Item Parser)\n"
        "The user copied `candidate` in game and wants to know whether to swap it in for `equipped`. "
        "`deltas.dps` compares the two items' weapon DPS (the tooltip DPS: base damage, local mods, "
        "quality and attack speed), and `equipped.metrics.dps` is the equipped weapon's DPS. "
        "Trust these numbers and quote them. They do not include the character's skills, supports, "
        "passives or global mods (e.g. `increased Elemental Damage with Attacks`, `+1 to Level of all "
        "Projectile Skills`), so weigh those in your own reasoning against the loaded build and say "
        "the final character DPS needs PoB2 to confirm. Never claim a DPS value is missing when "
        "`deltas.dps` or `equipped.metrics.dps` is present.\n"
        "```json\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
        + "\n```"
    )


# "I equipped it" as a statement. A bare mention of the word is not enough: "what do I have
# equipped?", "should I have equipped it", "I haven't equipped it" and "taktım mı?" must not match.
_EQUIP_STATEMENT_RE = re.compile(
    r"\bi(?:['’]ve|\s+have)?\s+(?:just\s+|already\s+|now\s+)?equipp?ed\b"
    r"|\bi(?:['’]ve|\s+have)?\s+(?:just\s+|already\s+)?put\s+(?:it|that|this)\s+on\b"
    r"|\bi(?:['’]ve|\s+have)?\s+(?:just\s+|already\s+)?swapped\s+(?:it\s+in|to\s+it)\b"
    r"|\bi(?:['’]m|\s+am)\s+(?:now\s+)?wearing\s+it\b"
    r"|\b(?:takt[ıi]m|takm[ıi][sş][ıi]m|giydim|ku[sş]and[ıi]m|de[gğ]i[sş]tirdim)\b",
    re.IGNORECASE,
)
# The whole clause is the statement: "equipped", "equipped it", "put it on". Vaguer wording
# ("done, it's on") only counts while the overlay shows a comparison (see _equip_tool_wanted).
_EQUIP_BARE_RE = re.compile(
    r"(?:and\s+|just\s+|now\s+|already\s+)?"
    r"(?:equipp?ed(?:\s+(?:it|now|already))*|it(?:['’]s|\s+is)\s+equipped(?:\s+now)?|put\s+it\s+on)",
    re.IGNORECASE,
)
_EQUIP_NOT_A_STATEMENT_BEFORE_RE = re.compile(
    r"\b(?:what|which|should|shall|can|could|would|do|did|have|if|whether|how|why|when|not|never|"
    r"ne|neyi|hangi\w*)\b|n['’]t\b",
    re.IGNORECASE,
)
_TURKISH_QUESTION_PARTICLE_RE = re.compile(r"\s*m[ıiuü](?:y[ıiuü]m|y[ıiuü]z|s[ıiuü]n)?\b", re.IGNORECASE)


def _is_equip_statement(text: str) -> bool:
    """Whether the message states that the user has equipped something (English or Turkish)."""
    for clause in _CLAUSE_RE.findall((text or "").replace("İ", "i")):
        body = clause.rstrip(",;.!? \t")
        is_question = clause.rstrip().endswith("?")
        if not is_question and _EQUIP_BARE_RE.fullmatch(body.strip()):
            return True
        for match in _EQUIP_STATEMENT_RE.finditer(body):
            if _EQUIP_NOT_A_STATEMENT_BEFORE_RE.search(body[: match.start()]):
                continue
            rest = body[match.end() :]
            if _TURKISH_QUESTION_PARTICLE_RE.match(rest):
                continue
            # "I equipped it?" asks; "taktım dps ne kadar arttı?" states it and then asks something else.
            if is_question and len(rest.split()) <= 3:
                continue
            return True
    return False


def _equip_tool_wanted(session_id: str | None, latest_user_text: str) -> bool:
    """Offer the `equip-compared` tool when the user says they equipped something, or while the
    overlay shows a comparison for this session (so "done, it's on" in any wording still works)."""
    if not session_id:
        return False
    if _is_equip_statement(latest_user_text):
        return True
    try:
        from app.overlay_state import overlay_hub

        return bool(overlay_hub.latest_comparison) and overlay_hub.latest_comparison_meta.get("session_id") == session_id
    except Exception:  # noqa: BLE001 - the tool is optional
        return False


def _format_respec_tool_block(session_id: str, api_base_url: str | None) -> str:
    """Prompt block for the passive respec tool, given with every loaded PoB2 build. The model decides, in any language."""
    command = f"{_python_for_shell()} scripts/poe2_tool.py passive-respec --session {session_id}"
    if api_base_url:
        command += f" --api {api_base_url}"
    return (
        "### PASSIVE RESPEC TOOL (measured by the user's Path of Building 2)\n"
        "Use it when the user asks where their next passive points should go for damage or survival, which passives are "
        "wasted or can be refunded, or how to respec. Not for questions about one named passive or a path to it, and "
        "do not mention it otherwise. Run once per goal (it can take around 20 seconds):\n"
        f"`{command} --goal <no_loss|dps|ehp> --mode <next|respec> --points <1-{MAX_POINTS}>`\n"
        "- `next` spends N new points; `respec` refunds up to N passives and spends those points again. `no_loss`: "
        "neither DPS nor EHP may fall. Take N from the user's message, else 5. Add `--weapon-set 1` (2, 3) only for "
        "weapon set points.\n"
        "- Report only passives and numbers from the result: `remove`, `add` (in that order), DPS and EHP before and "
        "after, and what gets lower in `changes`. Say \"no DPS/EHP loss\", never that a passive is free or useless, and "
        "that this is the best result found, not a guaranteed optimum. Pass on `no_effect` (PoB2 sees no change, often "
        "because a condition is off in its Config) and `not_calculated`.\n"
        "- The app marks the last result on its passive tree by itself and lists it there. Do not draw "
        "the tree or list node ids.\n"
        "- `ok: false`: relay `message` in the user's language and do not invent numbers.\n"
        f"- {_NO_WORKING_NOTES}"
    )


def _format_equip_tool_block(session_id: str, api_base_url: str | None) -> str:
    """Prompt block for the one tool that changes the session build (see /api/overlay/equip-last-compared)."""
    command = f"{_python_for_shell()} scripts/poe2_tool.py equip-compared --session {session_id}"
    if api_base_url:
        command += f" --api {api_base_url}"
    return (
        "### \"I EQUIPPED IT\" TOOL (updates the session build)\n"
        "The user compares items on the in-game overlay or by pasting them into this chat. When, and ONLY when, the user's latest message "
        "plainly states that they have already equipped that compared item in game (for example \"I equipped "
        "it\", \"equipped\", \"taktım\", \"giydim\", \"kuşandım\"), run exactly:\n"
        f"`{command}`\n"
        "- If the message already names the slot (\"in the left ring slot\", \"sağ yüzüğe taktım\"), add "
        "`--slot left` or `--slot right` to that command right away.\n"
        "- It equips the item of the LAST comparison into this session's build, so the user does not "
        "have to re-import from PoB2. It never touches the PoB2 save file.\n"
        "- This block is attached automatically whenever there is a recent comparison, so its being "
        "here says nothing about the user's message. The tool is ONLY for that explicit statement. If the "
        "latest message is anything else (a question such as \"what do I have equipped?\", a request for "
        "advice, a negation such as \"takmadım\"), answer the message normally and do not mention this tool, "
        "this block, or the fact that you did not run it.\n"
        "- NEVER run it because you recommended the item, because the user asks whether to equip it, says "
        "they will or might equip it, or talks about another item. If the message is about equipping but you "
        "are not sure the item is already equipped, ask instead of running it. Run it at most once per message.\n"
        "- `ok: true`: tell the user what was equipped in which slot and what it replaced (`item`, "
        "`slot_label`, `replaced`), and that the build in this session is updated as a local change (Refresh "
        "PoB2 or Undo equipped above the chat input discards it).\n"
        "- `ok: false`: nothing was changed. Relay `message` in the user's language and do not retry, except "
        "for `error: slot_required`: ask the user which slot (e.g. left or right ring) and, once they answer, "
        "run it again with `--slot left` or `--slot right`.\n"
        f"- {_NO_WORKING_NOTES}"
    )


def _session_build_marker(session_id: str | None) -> tuple[Any, int] | None:
    if not session_id:
        return None
    session = session_store.get_session(session_id, include_messages=False, include_build=True)
    build = (session or {}).get("loaded_build") or {}
    return (build.get("pob_xml_path"), len(build.get("local_changes") or []))


async def stream_poe2_chat(
    history: list[dict[str, str]],
    mode: str = "auto",
    sources_mode: str = "wiki_only",
    session_id: str | None = None,
    attached_elements: list[dict[str, Any]] | None = None,
    loaded_build: dict[str, Any] | None = None,
    images: list[str] | None = None,
    api_base_url: str | None = None,
    compare_items: Callable[[list[str]], Awaitable[list[dict[str, Any]]]] | None = None,
    game_state: dict[str, Any] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Answer one chat turn, saving the reply with the thinking steps shown above it."""
    # Filled as the events pass, so the reply saved at the end carries every step shown so far
    statuses: list[str] = []
    # aclosing: an aborted turn closes the inner one at once, so its cleanup (temp images) runs
    async with contextlib.aclosing(
        _answer_chat_turn(
            history, mode, sources_mode, session_id, attached_elements, loaded_build,
            images, api_base_url, compare_items, game_state, statuses=statuses,
        )
    ) as events:
        async for event in events:
            # The UI shows a label repeated back to back once: save it the same way
            if event.get("type") == "status" and (not statuses or statuses[-1] != event["label"]):
                statuses.append(event["label"])
            yield event


async def _answer_chat_turn(
    history: list[dict[str, str]],
    mode: str = "auto",
    sources_mode: str = "wiki_only",
    session_id: str | None = None,
    attached_elements: list[dict[str, Any]] | None = None,
    loaded_build: dict[str, Any] | None = None,
    images: list[str] | None = None,
    api_base_url: str | None = None,
    compare_items: Callable[[list[str]], Awaitable[list[dict[str, Any]]]] | None = None,
    game_state: dict[str, Any] | None = None,
    *,
    statuses: list[str],
) -> AsyncGenerator[dict[str, Any], None]:
    """Run the configured local CLI (`agy`, `codex`, `claude`, `opencode`, `cursor`, `copilot`, `qwen`, `amp`, or `goose`) with deterministic PoE 2 context & Build Memory."""
    settings = get_settings()
    provider = settings.cli_provider

    if not history:
        yield {"type": "error", "message": "Message history cannot be empty."}
        return

    latest_user_text = history[-1].get("content", "")
    if not str(latest_user_text or "").strip() and not images and not attached_elements:
        yield {"type": "error", "message": "The message is empty."}
        return
    # An unknown session would be answered but never saved: refuse before any CLI starts.
    active_session = (
        session_store.get_session(session_id, include_messages=False)
        if session_id
        else None
    )
    if session_id and not active_session:
        yield {"type": "error", "message": "Session not found. Start a new chat and try again."}
        return

    attempts, attempt_notes = _plan_cli_attempts(latest_user_text, mode, sources_mode)
    if not attempts:
        cli_bin = settings.active_cli_bin()
        yield {
            "type": "error",
            "message": (
                f"`{cli_bin}` CLI (CLI_PROVIDER={provider}) was not found in PATH. "
                "Install it and sign in, or switch CLI_PROVIDER in backend/.env."
            ),
        }
        return
    first = attempts[0]
    display_model = first["model"] or f"{first['provider']} (default)"
    route_reason = first["route_reason"]
    if first["provider"] != provider:
        route_reason = f"{route_reason} · fallback"
    yield {"type": "meta", "model": display_model, "route_reason": route_reason}
    for note in attempt_notes:
        yield {"type": "status", "tool": first["provider"], "label": note}

    # Existing session memory & provider-scoped CLI conversation state
    char_mem = active_session["character_memory"] if active_session else None
    stored_conv_id = (
        str(active_session.get("agy_conversation_id") or "").strip()
        if active_session
        else ""
    )
    existing_ctx_hash = (
        str(active_session.get("agy_context_hash") or "").strip()
        if active_session
        else ""
    )

    # Instant (<20ms) deterministic pre-compute for Ctrl+C items & mentioned class/nodes
    precomputed_blocks: list[str] = []
    sources: list[dict[str, str]] = []

    # First, because it can translate the item for the parser block below.
    # ``compare_items`` is the server's own comparison: the chat and the overlay card show the same numbers
    comparison_cards: list[dict[str, Any]] = []
    item_texts = _pasted_item_texts(latest_user_text, attached_elements) if loaded_build and compare_items else []
    if item_texts:
        yield {"type": "status", "tool": "pob2", "label": "Equipping the item in your PoB2 build..."}
        comparison_cards = await compare_items(item_texts)
        if comparison_cards:
            yield {
                "type": "comparisons",
                "comparisons": [{k: c[k] for k in ("raw_text", "comparison")} for c in comparison_cards],
            }
            precomputed_blocks.append(
                _format_swap_block(
                    [
                        _swap_for_prompt(comparison)
                        for card in comparison_cards
                        for comparison in [card["comparison"], *card.get("other_slots", [])]
                    ]
                )
            )

        compared = {card["raw_text"] for card in comparison_cards}
        not_calculated = _format_not_calculated_block([text for text in item_texts if text not in compared])
        if not_calculated:
            precomputed_blocks.append(not_calculated)

    parsed_items: list[dict[str, Any]] = []
    if is_poe_item_text(latest_user_text):
        parsed_items.extend(_parse_items_for_chat(latest_user_text))

    attached_pasted_items, other_attached_elements = _extract_attached_pasted_items(
        attached_elements
    )
    if attached_pasted_items:
        parsed_items.extend(attached_pasted_items)

    if parsed_items:
        yield {
            "type": "status",
            "tool": "item_parser",
            "label": f"Computed exact DPS & stats for {len(parsed_items)} item(s)...",
        }
        precomputed_blocks.append(
            "### Deterministic PoE 2 Item Parser Output\n"
            + (_ENGLISH_ITEM_TEXT_NOTE if any(i.get("english_text") for i in parsed_items) else "")
            + "```json\n"
            + json.dumps(parsed_items, indent=2, ensure_ascii=False)
            + "\n```"
        )

    if game_state and game_state.get("zone"):
        where = {k: game_state[k] for k in ("zone", "area_level", "character_level") if game_state.get(k)}
        precomputed_blocks.append(
            "### WHERE THE PLAYER IS NOW (read from the game's Client.txt)\n"
            + json.dumps(where, ensure_ascii=False)
            + "\nUse it only when it matters to the question (levelling, zone, resistances for the area). The zone name "
            "is in the game client's language. The character in game can be another one than the loaded build."
        )

    plan_block = _passive_plan_block(latest_user_text, char_mem, loaded_build)
    if plan_block:
        tree = get_passive_tree()
        precomputed_blocks.append(plan_block)
        sources.append(
            {
                "title": f"PoE 2 Passive Skill Tree (v{tree.version})",
                "url": "https://www.poe2wiki.net/wiki/Passive_skill",
                "domain": "poe2wiki.net",
            }
        )

    # Overlay item compares: a candidate item weighed against the equipped one, not an item of the build
    overlay_compares = [
        el for el in other_attached_elements
        if isinstance(el.get("data"), dict) and el["data"].get("source") == "overlay_compare"
    ]
    other_attached_elements = [el for el in other_attached_elements if el not in overlay_compares]
    if overlay_compares:
        precomputed_blocks.append(_format_overlay_compare_block(overlay_compares))

    # Inject dragged-and-dropped items/skills/passives (always kept intact)
    if other_attached_elements:
        precomputed_blocks.append(
            "### DRAGGED / SELECTED BUILD ELEMENTS THE USER IS ASKING ABOUT\n"
            "Explain specifically WHY each selected item/skill/node is in this build, "
            "what synergies it has with the build's skills/passives, and what budget or endgame alternatives exist.\n"
            "```json\n"
            + json.dumps(other_attached_elements, indent=2, ensure_ascii=False)[:4500]
            + "\n```"
        )

    # The one tool that changes the session build: only offered for an explicit "I equipped it"
    # (or while the overlay shows a comparison for this session).
    equip_tool_offered = bool(active_session) and _equip_tool_wanted(session_id, latest_user_text)
    build_marker_before = None
    if equip_tool_offered and session_id:
        precomputed_blocks.append(_format_equip_tool_block(session_id, api_base_url))
        build_marker_before = _session_build_marker(session_id)

    respec_tool_offered = bool(active_session and session_id and (loaded_build or {}).get("pob_xml_path"))
    if respec_tool_offered:
        precomputed_blocks.append(_format_respec_tool_block(session_id, api_base_url))
        take_chat_result(session_id)  # left over from an answer that was stopped

    upload_dir: Path | None = None
    saved_image_paths: list[str] = []
    if images:
        upload_dir, saved_image_paths = _save_attached_images(images)
        if saved_image_paths:
            precomputed_blocks.append(
                "### ATTACHED SCREENSHOT(S)\n"
                "The user attached the following PoE 2 screenshot image file(s). "
                "Inspect/read them with your image/file reading tool before answering, "
                "since they contain important visual context (e.g. passive tree, item tooltip, "
                "skill gems, or character stats):\n"
                + "\n".join(f"- {p}" for p in saved_image_paths)
            )

    try:
        if loaded_build and loaded_build.get("url"):
            sources.append(
                {
                    "title": loaded_build.get("title") or "Loaded Build",
                    "url": loaded_build["url"],
                    "domain": (urlparse(loaded_build["url"]).hostname or "mobalytics.gg").replace("www.", ""),
                }
            )

        # Persist user message + auto-update session memory
        if session_id and active_session:
            session_store.append_message(session_id, "user", latest_user_text)
            # Only what the user states as their own is remembered: a pasted item, a passive or a
            # class that is merely asked about is not theirs (an imported build fills memory itself).
            build_ctx = loaded_build or {}
            mem_ctx = char_mem or {}
            stated_cls, stated_asc, stated_nodes = _stated_class_and_nodes(
                latest_user_text,
                fallback_class=(
                    build_ctx.get("class_name")
                    or build_ctx.get("ascendancy")
                    or mem_ctx.get("class_name")
                    or mem_ctx.get("ascendancy")
                    or ""
                ),
                fallback_ascendancy=build_ctx.get("ascendancy") or mem_ctx.get("ascendancy") or "",
            )
            owned_items = (
                parsed_items
                if parsed_items and not overlay_compares and _user_states_item_ownership(latest_user_text)
                else []
            )
            updated_session = session_store.merge_auto_memory(
                session_id,
                class_name=stated_cls,
                ascendancy=stated_asc,
                passive_nodes=stated_nodes,
                parsed_items=owned_items,
                user_text_for_title=latest_user_text,
            )
            if updated_session:
                char_mem = updated_session["character_memory"]
                yield {
                    "type": "session_updated",
                    "session": {
                        "id": updated_session["id"],
                        "title": updated_session["title"],
                        "env_key": updated_session["env_key"],
                        "env_title": updated_session["env_title"],
                        "has_build": updated_session["has_build"],
                        "character_memory": updated_session["character_memory"],
                        "updated_at": updated_session["updated_at"],
                    },
                }

        yield {
            "type": "status",
            "tool": first["provider"],
            "label": (
                f"Inspecting {len(saved_image_paths)} screenshot(s) and PoE 2 build data..."
                if saved_image_paths
                else "Analyzing build data and live PoE 2 sources..."
            ),
        }

        current_ctx_hash = _compute_context_hash(char_mem, loaded_build, sources_mode)
        usage_out = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        collected_tokens: list[str] = []
        captured_conv_id = ""
        used_provider = provider
        turn_succeeded = False
        conversation_compacted = False

        def _fresh_prompt(for_provider: str) -> str:
            return _build_fresh_prompt(
                history,
                sources_mode=sources_mode,
                character_memory=char_mem,
                loaded_build=loaded_build,
                precomputed_blocks=precomputed_blocks,
                provider=for_provider,
            )

        for idx, attempt in enumerate(attempts):
            att_provider = attempt["provider"]
            att_model = attempt["model"]
            cli_timeout = settings.cli_timeout_for(att_provider)
            if idx > 0:
                yield {
                    "type": "meta",
                    "model": att_model or f"{att_provider} (default)",
                    "route_reason": f"{attempt['route_reason']} · fallback",
                }

            att_conv_id = _decode_provider_conv_id(att_provider, stored_conv_id)
            use_resume = bool(att_conv_id) and att_provider in _RESUMABLE_PROVIDERS
            if use_resume:
                prompt = _build_resumed_prompt(
                    latest_user_text,
                    context_changed=(existing_ctx_hash != current_ctx_hash),
                    character_memory=char_mem,
                    loaded_build=loaded_build,
                    precomputed_blocks=precomputed_blocks,
                )
            else:
                prompt = _fresh_prompt(att_provider)

            state: dict[str, Any] = {}
            async for ev in _stream_cli_attempt(
                att_provider, attempt["bin_path"], att_model, prompt, cli_timeout,
                att_conv_id if use_resume else None, saved_image_paths, collected_tokens, state,
            ):
                yield ev

            if (
                state.get("error")
                and use_resume
                and not state.get("streamed")
                and not _is_quota_error(state.get("error"))
            ):
                logger.warning(
                    "Resuming %s conversation %s failed (%s); falling back to a fresh session.",
                    att_provider,
                    att_conv_id,
                    state.get("error"),
                )
                if session_id and active_session:
                    session_store.clear_agy_state(session_id)
                state = {}
                async for ev in _stream_cli_attempt(
                    att_provider, attempt["bin_path"], att_model, _fresh_prompt(att_provider), cli_timeout,
                    None, saved_image_paths, collected_tokens, state,
                ):
                    yield ev

            if state.get("ok"):
                turn_succeeded = True
                # A trade link the model retyped instead of copying: say so under the answer (as a
                # token, so the saved message and the streamed one stay identical).
                bad_trade_urls = _malformed_trade_urls("".join(collected_tokens))
                if bad_trade_urls:
                    note = _malformed_trade_link_note(len(bad_trade_urls), _looks_turkish(latest_user_text))
                    collected_tokens.append(note)
                    yield {"type": "token", "text": note}
                used_provider = att_provider
                captured_conv_id = state.get("conv_id") or ""
                conversation_compacted = bool(state.get("compacted"))
                sources.extend(_extract_urls_from_text(state.get("response") or ""))
                u = state.get("usage") or {}
                usage_out["input_tokens"] = u.get("input_tokens", 0) or 0
                usage_out["output_tokens"] = u.get("output_tokens", 0) or 0
                usage_out["cache_read_input_tokens"] = u.get("cache_read_tokens", 0) or 0
                break

            error_message = state.get("error") or "Assistant CLI error."
            if session_id and active_session:
                session_store.clear_agy_state(session_id)
            quota = _is_quota_error(error_message)
            if quota:
                _mark_quota_cooldown(att_provider, att_model, error_message)
            is_last = idx == len(attempts) - 1
            if state.get("streamed") or is_last:
                yield {"type": "error", "message": error_message}
                return
            next_provider = attempts[idx + 1]["provider"]
            logger.warning(
                "%s CLI failed before answering (%s); falling back to %s CLI.",
                att_provider, error_message, next_provider,
            )
            yield {
                "type": "status",
                "tool": next_provider,
                "label": (
                    f"{att_provider} {'quota reached' if quota else 'failed'} — "
                    f"answering with {next_provider} CLI instead..."
                ),
            }
    finally:
        _cleanup_temp_images(upload_dir)

    if turn_succeeded and session_id and active_session and captured_conv_id:
        session_store.set_agy_state(
            session_id,
            _encode_provider_conv_id(used_provider, captured_conv_id),
            # The CLI summarized the conversation, build included: no hash makes the next turn resend it
            "" if conversation_compacted else current_ctx_hash,
        )

    sources = _dedupe_sources(sources)
    final_answer = "".join(collected_tokens).strip()
    passive_plan = take_chat_result(session_id) if respec_tool_offered else None
    if passive_plan and not (passive_plan["remove"] or passive_plan["add"]):
        passive_plan = None
    if session_id and active_session and final_answer:
        session_store.append_message(
            session_id,
            "assistant",
            final_answer,
            sources=sources,
            comparisons=_cards_to_store(comparison_cards),
            statuses=statuses,
            passive_plan=passive_plan,
        )
    if passive_plan:
        yield {"type": "passive_plan", "plan": passive_plan}

    # The agent equipped the compared item during this turn: hand the updated build to the UI
    if equip_tool_offered and session_id and _session_build_marker(session_id) != build_marker_before:
        updated = session_store.get_session(session_id, include_messages=False, include_build=True)
        if updated and updated.get("loaded_build"):
            yield {
                "type": "build_updated",
                "session_id": session_id,
                "loaded_build": updated["loaded_build"],
                "character_memory": updated["character_memory"],
            }

    if sources:
        yield {"type": "citations", "sources": sources}
    yield {"type": "done", "usage": usage_out}
