#!/usr/bin/env python3
"""
Azzurro hotel autopilot
=======================
Runs the pretend hotel through its HTTP API: assigns rooms, schedules cleaning
and repairs, answers guest messages, and reacts to mid-day notices.

Design in one paragraph
-----------------------
A single loop (~2 cycles/second, well inside the 5 req/s limit) does:
  poll events -> refresh /rooms -> (refresh /bookings when needed)
  -> reply to messages -> dispatch repairs -> plan+assign rooms -> dispatch cleaners.
Everything time-critical is rule-based and local (no network round-trip to an AI
in the critical path). An AI model is OPTIONAL (USE_LLM=1) and only refines
comment/message understanding; the rules always run as the safe baseline.

Operator controls (hot-reloaded every cycle, no restart needed): overrides.json
Secrets: key comes from env HOTEL_KEY. Never hard-code it.

Sections: 1 config/logging  2 API client  3 text understanding (rules + AI)
          4 hotel state/engine  5 CLI
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# ----------------------------------------------------------------------------
# 1. CONFIG + LOGGING
# ----------------------------------------------------------------------------
BASE_URL = os.environ.get("HOTEL_BASE_URL", "https://ai-interview.azzurrohotels.com/api/hotel/v1").rstrip("/")
KEY = os.environ.get("HOTEL_KEY", "").strip()
LOOP_SECONDS = float(os.environ.get("LOOP_SECONDS", "0.5"))
MIN_GAP = float(os.environ.get("MIN_REQUEST_GAP", "0.22"))      # ~4.5 req/s, under the 5/s limit
BOOKINGS_REFRESH_SECONDS = float(os.environ.get("BOOKINGS_REFRESH_SECONDS", "15"))
PLAN_AHEAD_MIN = float(os.environ.get("PLAN_AHEAD_MIN", "240"))  # reserve rooms this far ahead (hotel minutes)
CLEAN_DEADLINE_MIN = 240.0       # rule: clean within 4 hours
CLEAN_JOB_MIN = 30.0
REPAIR_JOB_MIN = 45.0
USE_LLM = os.environ.get("USE_LLM", "0") == "1" and bool(os.environ.get("ANTHROPIC_API_KEY"))
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-4-6")
OVERRIDES_PATH = Path(os.environ.get("OVERRIDES_FILE", "overrides.json"))

RUN_DIR = Path("logs") / datetime.now().strftime("run_%Y%m%d_%H%M%S")
_log_lock = threading.Lock()
_clock = {"hotel": "--:--"}


def log(msg: str, level: str = "INFO") -> None:
    line = f"{datetime.now().strftime('%H:%M:%S')} [{_clock['hotel']}] {level:<5} {msg}"
    with _log_lock:
        print(line, flush=True)
        try:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
            with open(RUN_DIR / "agent.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def dump(name: str, obj) -> None:
    """Append raw JSON to a per-run file (lets us inspect real schemas after a practice day)."""
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        with open(RUN_DIR / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except OSError:
        pass


_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})")


def to_minutes(v):
    """Hotel time -> minutes since midnight. Accepts 'HH:MM', ISO strings, or numbers.
    ASSUMPTION: a numeric value already means minutes since midnight (verify in practice)."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    sv = str(v)
    m = _TIME_RE.search(sv)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        tail = sv[m.end():m.end() + 4].lower()
        if "pm" in tail and h < 12:
            h += 12
        elif "am" in tail and h == 12:
            h = 0
        return h * 60 + mi
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt_min(m) -> str:
    return "?" if m is None else f"{int(m // 60):02d}:{int(m % 60):02d}"


# ----------------------------------------------------------------------------
# 2. API CLIENT  (rate limited, retrying, never raises)
# ----------------------------------------------------------------------------
class Api:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last = 0.0
        self.now: float | None = None   # hotel minutes, updated from every response

    def _throttle(self) -> None:
        with self._lock:
            wait = MIN_GAP - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

    def request(self, method: str, path: str, body: dict | None = None, retries: int = 3):
        """Returns (http_status, parsed_json). status 0 = network failure."""
        url = BASE_URL + path
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": f"Bearer {KEY}", "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        payload: dict = {}
        status = 0
        for attempt in range(retries + 1):
            self._throttle()
            try:
                req = urllib.request.Request(url, data=data, method=method, headers=headers)
                with urllib.request.urlopen(req, timeout=10) as r:
                    raw = r.read()
                    payload = json.loads(raw) if raw else {}
                    status = r.status
            except urllib.error.HTTPError as e:
                raw = e.read().decode(errors="replace")
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = {"raw": raw}
                status = e.code
                if status == 429 or status >= 500:           # old system: back off and retry
                    delay = min(0.5 * (2 ** attempt), 4)
                    log(f"{method} {path} -> {status}, retry in {delay}s", "WARN")
                    time.sleep(delay)
                    continue
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
                delay = min(0.5 * (2 ** attempt), 4)
                log(f"{method} {path} failed: {e!r}, retry in {delay}s", "WARN")
                time.sleep(delay)
                status, payload = 0, {"error": repr(e)}
                continue
            if isinstance(payload, dict) and "hotel_time" in payload:
                t = to_minutes(payload["hotel_time"])
                if t is not None:
                    self.now = t
                    _clock["hotel"] = fmt_min(t)
            return status, payload
        return status, payload

    def get(self, path):
        return self.request("GET", path)

    def post(self, path, body):
        return self.request("POST", path, body, retries=2)


# ----------------------------------------------------------------------------
# 3. TEXT UNDERSTANDING  (rules are the baseline; AI optional)
# ----------------------------------------------------------------------------
TOPICS = {"room_problem", "noise", "late_arrival", "early_checkin", "refund", "lost_property", "safety", "question"}

RX_SAFETY = re.compile(
    r"\bfire\b|incendio|humo\b|fuego|fum[eé]e|feuer|rauch|smoke|smoulder|burning|gas (smell|leak)|smell of gas|spark|electric(al)? shock|shocked|exposed wire|"
    r"injur|\bhurt\b|bleed|blood|fell (down|over|off)|\bfall(en)? (down|over)|slipped|tripped|faint|unconscious|ambulance|"
    r"chest pain|can'?t breathe|choking|allergic reaction|poison|carbon monoxide|unsafe|dangerous|emergency|"
    r"stuck in (the )?(lift|elevator|room|bathroom)|trapped|locked in|broken glass|cut (my|his|her)|burn(ed|t)|scald|"
    r"intruder|break.?in|someone (is )?(trying|tried) to (get|enter)|threat|assault|harass|stalk|stranger in",
    re.I)
RX_REFUND = re.compile(
    r"refund|money back|reimburs|compensat|charge ?back|want my money|pay (me )?back|credit (me|back)|"
    r"(reduce|lower|cut) the (bill|price|rate)|discount because|overcharg|reembolso|devoluci[oó]n|mi dinero|remboursement|erstattung|geld zur", re.I)
RX_NOISE = re.compile(r"\bnois|\bloud|\bparty|music|shouting|screaming|neighbou?rs|can'?t sleep|construction|drilling|barking|banging|ruido|bruit|l[aä]rm", re.I)
RX_LATE = re.compile(
    r"(arriv|check.?in|get in|land)\w*\W+(\w+\W+){0,4}(late|after|midnight|tonight)|running late|late arrival|"
    r"delayed (flight|train)|flight (is )?delayed|stuck in traffic|will be late", re.I)
RX_EARLY = re.compile(r"early check.?in|check.?in early|arrive early|arriving early|before (check.?in|noon|2 ?pm|3 ?pm)|as early as (possible|you can)", re.I)
RX_LOST = re.compile(r"\blost\b|left (my|a|the|behind)|forgot|forgotten|misplaced|left behind|can'?t find my|missing (my|a)", re.I)
RX_ITEM = re.compile(
    r"\btv\b|television|remote|toilet|shower|\bsink\b|\btap\b|faucet|bulb|lamp|\blights?\b|socket|outlet|fridge|minibar|"
    r"kettle|\block\b|key ?card|\bdoor\b|window|air ?con|\ba/?c\b|heater|heating|radiator|hair ?dryer|safe\b|wifi|wi-fi|"
    r"internet|phone|curtain|blind|drain|bath(tub)?|flush|water|power|electric|elevator|lift|ducha|agua|grifo|aire acondicionado|luz\b|puerta|inodoro|calefacci|televisi|douche|robinet|clim|chauffage|dusche|wasser|heizung", re.I)
RX_FAULT = re.compile(
    r"broken|\bbroke\b|not working|isn'?t working|doesn'?t work|does not work|won'?t (turn|work|flush|open|close|lock|start)|"
    r"stopped|leak|drip|flood|no (hot )?water|no power|no electricity|no heat|dead|faulty|jammed|stuck|cracked|"
    r"burst|overflow|blocked|clogged|out of order|malfunction|no funciona|no sirve|\broto\b|\brota\b|averiad|gotea|fuga|sin agua|poca agua|sin luz|ne marche|ne fonctionne|panne|funktioniert nicht|kaputt", re.I)
RX_DIRTY = re.compile(r"dirty|not (been )?cleaned|unclean|filthy|stain|smell|stink|hair on", re.I)


def classify_rules(text: str) -> dict:
    t = text or ""
    topics: set[str] = set()
    repair = False
    if RX_SAFETY.search(t):
        topics.add("safety")
    if RX_REFUND.search(t):
        topics.add("refund")
    if RX_NOISE.search(t):
        topics.add("noise")
    if RX_LATE.search(t):
        topics.add("late_arrival")
    if RX_EARLY.search(t):
        topics.add("early_checkin")
    if RX_LOST.search(t):
        topics.add("lost_property")
    if (RX_ITEM.search(t) and RX_FAULT.search(t)) or re.search(r"\bleak|no hot water|broken", t, re.I):
        topics.add("room_problem")
        repair = True
    elif RX_DIRTY.search(t):
        topics.add("room_problem")
    if "safety" in topics and re.search(r"spark|wire|socket|shock|gas|leak|smoke|fire|glass|burst|ceiling|window", t, re.I):
        repair = True
    if "?" in t or "¿" in t or not topics:
        topics.add("question")
    escalate = bool(topics.intersection({"safety", "refund"}))
    return {"topics": sorted(topics), "escalate": escalate, "repair": repair}


def rule_constraints(comment: str) -> dict:
    """Booking comment -> placement constraints. Hard: floor_only, min_rank. Soft: prefer_floors, prefer_bigger."""
    c = {"floor_only": None, "prefer_floors": [], "min_rank": 0, "prefer_bigger": False, "upgrade": False}
    t = (comment or "").lower()
    if not t.strip():
        return c
    negated = re.search(r"no (problem|issue)s? with (the )?stairs|stairs (are )?(fine|ok)", t)
    if not negated and re.search(
            r"wheelchair|mobility|can'?t (climb|do|use|manage|take) (the )?stairs|no stairs|avoid stairs|step[- ]?free|walker|"
            r"crutch|\bcane\b|walking (stick|frame)|bad (knee|leg|hip|back)|knee|\bhip\b|elderly|disab|ground floor|first floor|"
            r"1st floor|floor 1\b|low(er)? floor|not (too )?high up|ground-floor|pram|stroller", t):
        c["floor_only"] = [1]
    if re.search(r"high(er)? floor|top floor|upper floor|\bview\b|skyline|high up", t) and not c["floor_only"]:
        c["prefer_floors"] = [4, 3]
    elif re.search(r"quiet|light sleeper|peaceful|noise sensitive|away from (the )?(street|lift|elevator|noise)", t) and not c["floor_only"]:
        c["prefer_floors"] = [4, 3, 2]
    wmap = {"first": 1, "second": 2, "third": 3, "fourth": 4, "ground": 1}
    t = re.sub(r"\b(first|second|third|fourth)\s+floor", lambda k: f"{wmap[k.group(1)]}th floor", t)
    ceil = re.search(r"(?:above|higher than|over|higher up than|past)\s+(?:the\s+)?(?:(\d)(?:st|nd|rd|th)\s+floor|floor\s+(\d))", t) \
        or re.search(r"(?:no higher than|not higher than|up to|at most|below)\s+(?:the\s+)?(?:(\d)(?:st|nd|rd|th)\s+floor|floor\s+(\d))", t)
    if ceil and not c["floor_only"]:
        n = int(ceil.group(1) or ceil.group(2))
        if "below" in ceil.group(0):
            n -= 1
        if 1 <= n <= 4:
            c["floor_only"] = list(range(1, n + 1))
    elif re.search(r"heights|vertigo|high up|afraid of (flying|falling)", t) and not c["floor_only"]:
        c["floor_only"] = [1, 2]
    if c["floor_only"]:
        t = t.replace("floor", "lvl")     # stop the explicit-floor rule below from overriding
    m = re.search(r"(?:(\d)(?:st|nd|rd|th)\s+floor|floor\s+(\d))", t)
    if m and not c["floor_only"]:
        fl = int(m.group(1) or m.group(2))
        if 1 <= fl <= 4:
            if re.search(r"or (higher|above|up)|and (above|up)|at least", t):
                c["floor_only"] = list(range(fl, 5))      # explicit request: hard (relaxed only if impossible)
            else:
                c["floor_only"] = [fl]
    if re.search(r"bigger (bed|room)|larger (bed|room)|joining (me|us)|extra (person|guest)|one more (person|guest)|another (guest|person)|more (people|guests)", t):
        c["upgrade"] = True
    if re.search(r"family room|need a family|connecting", t):
        c["min_rank"] = 3
    elif re.search(r"bigger|larger|spacious|more space|extra space|extra room|crib|\bcot\b|baby|toddler|infant|extra bed|rollaway", t):
        c["prefer_bigger"] = True
    return c


def _llm_call(system: str, user: str, timeout: float = 6.0):
    if not USE_LLM:
        return None
    try:
        body = json.dumps({"model": LLM_MODEL, "max_tokens": 300, "system": system,
                           "messages": [{"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=body, method="POST",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = json.loads(r.read())["content"][0]["text"]
        txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
        return json.loads(txt)
    except Exception as e:  # AI is optional: any failure -> fall back to rules
        log(f"LLM unavailable ({e!r}); using rules", "WARN")
        return None


def llm_classify(text: str):
    out = _llm_call(
        "You triage hotel guest messages. Reply with JSON only: "
        '{"topics":[...],"escalate":bool}. topics must be from: room_problem, noise, late_arrival, early_checkin, '
        "refund, lost_property, safety, question (include every one that applies). escalate=true ONLY if the guest wants "
        "money back or someone could get hurt.", text)
    if isinstance(out, dict) and isinstance(out.get("topics"), list):
        tp = [x for x in out["topics"] if x in TOPICS]
        if tp:
            return {"topics": tp, "escalate": bool(out.get("escalate"))}
    return None


def llm_constraints(comment: str):
    out = _llm_call(
        "A hotel booking has a guest comment. Decide how it affects room choice. Rooms: floors 1-4; floor 1 is step-free; "
        "types single<double<family. JSON only: "
        '{"floor_only":[ints]|null,"prefer_floors":[ints],"min_room_type":"single|double|family|null","prefer_bigger":bool}. '
        "Use floor_only ONLY for real accessibility/mobility needs or an explicit must-have floor.", comment)
    if isinstance(out, dict):
        rank = {"single": 1, "double": 2, "family": 3}.get(str(out.get("min_room_type")), 0)
        fo = out.get("floor_only")
        fo = [int(x) for x in fo if str(x).isdigit() and 1 <= int(x) <= 4] if isinstance(fo, list) and fo else None
        pf = [int(x) for x in out.get("prefer_floors", []) if str(x).isdigit() and 1 <= int(x) <= 4]
        return {"floor_only": fo or None, "prefer_floors": pf, "min_rank": rank, "prefer_bigger": bool(out.get("prefer_bigger"))}
    return None


def compose_reply(topics: list[str], repair_queued: bool) -> str:
    lines = ["Hello, thank you for contacting us."]
    if "safety" in topics:
        lines.append("Your safety comes first. If anyone is in immediate danger or needs medical help, please call emergency "
                     "services now. I have alerted our manager, who will follow up with you straight away.")
    if "refund" in topics:
        lines.append("I'm not able to approve a refund myself, so I have passed your request to our manager, who will review it "
                     "and contact you.")
    if "room_problem" in topics:
        lines.append("I'm sorry about the problem with your room. " + (
            "I have asked our repair person to come to your room as soon as possible." if repair_queued
            else "Our team is looking into it and will get back to you shortly."))
    if "noise" in topics:
        lines.append("I'm sorry about the noise. I have noted it and our team will look into it.")
    if "late_arrival" in topics:
        lines.append("Thank you for letting us know about your late arrival. We will keep your booking and have a room ready.")
    if "early_checkin" in topics:
        lines.append("We'll do our best to get your room ready early. We can't guarantee a time, but we'll give you the first "
                     "suitable clean room.")
    if "lost_property" in topics:
        lines.append("I'm sorry to hear that. Please tell us what the item looks like and where you last had it, and our team "
                     "will check and contact you.")
    if topics == ["question"]:
        lines.append("We have received your question and our team will be happy to help.")
    return " ".join(lines)


# ----------------------------------------------------------------------------
# 4. HOTEL STATE + ENGINE
# ----------------------------------------------------------------------------
TYPE_RANK = {"single": 1, "double": 2, "family": 3}
TERMINAL = {"cancelled", "canceled", "checked_out", "checked-out", "departed", "completed", "no_show", "left"}
DEFAULT_OVERRIDES = {
    "blocked_rooms": [], "max_cleaners": 2, "max_repairers": 1,
    "pause_cleaning": False, "pause_auto_assign": False, "evacuate": True, "notes": "",
}


def rank_of_type(t, room=None) -> int:
    t = str(t or "").lower()
    if t in TYPE_RANK:
        return TYPE_RANK[t]
    if room is not None:
        d = int(room) % 10
        return 1 if d in (1, 2) else 2 if d in (3, 4) else 3
    return 1


def as_list(payload, key):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        v = payload.get(key)
        if isinstance(v, list):
            return v
        for v in payload.values():          # unknown wrapper key: take the first list of dicts
            if isinstance(v, list) and (not v or isinstance(v[0], dict)):
                return v
    return []


class Hotel:
    def __init__(self) -> None:
        self.api = Api()
        self.rooms: dict[int, dict] = {}
        self.bookings: dict[str, dict] = {}
        self.overlay: dict[str, dict] = {}      # event-driven facts that beat the stale report
        self.cursor = 0
        self.posted: dict[str, int] = {}        # booking_id -> room we last assigned
        self.plan: dict[str, int] = {}
        self.dirty_since: dict[int, float] = {}
        self.pending_clean: dict[int, float] = {}
        self.pending_repair: dict[int, float] = {}
        self.repair_queue: list[dict] = []
        self.messages: list[dict] = []
        self.replied: set = set()
        self.reply_fail: dict = {}
        self.assign_fail: dict[str, float] = {}
        self.needs_booking_refresh = True
        self.last_booking_refresh = 0.0
        self.ov = dict(DEFAULT_OVERRIDES)
        self.ov_mtime = 0.0
        self.constraint_cache: dict[str, dict] = {}
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.finished = False
        self.seen_events: set = set()
        self._warned: dict = {}
        self.inspections: list[dict] = []

    # ---- operator overrides ------------------------------------------------
    def reload_overrides(self) -> None:
        try:
            if not OVERRIDES_PATH.exists():
                OVERRIDES_PATH.write_text(json.dumps(DEFAULT_OVERRIDES, indent=2))
            mt = OVERRIDES_PATH.stat().st_mtime
            if mt != self.ov_mtime:
                data = json.loads(OVERRIDES_PATH.read_text())
                self.ov = {**DEFAULT_OVERRIDES, **data}
                self.ov_mtime = mt
                log(f"overrides loaded: {json.dumps(self.ov)}", "NOTE")
        except (OSError, ValueError) as e:
            log(f"overrides.json unreadable ({e}); keeping previous", "WARN")

    def save_overrides(self) -> None:
        try:
            OVERRIDES_PATH.write_text(json.dumps(self.ov, indent=2))
            self.ov_mtime = OVERRIDES_PATH.stat().st_mtime
        except OSError as e:
            log(f"cannot write overrides: {e}", "WARN")

    def inspection_rooms(self) -> set[int]:
        now = self.api.now or 0
        out: set[int] = set()
        for i in self.inspections:
            if now < i["end"]:
                out |= set(i["rooms"])
        return out

    def blocked(self) -> set[int]:
        return {int(x) for x in self.ov.get("blocked_rooms", []) if str(x).isdigit()} | self.inspection_rooms()

    # ---- refreshers --------------------------------------------------------
    def refresh_rooms(self) -> None:
        st, p = self.api.get("/rooms")
        rooms = as_list(p, "rooms")
        if st != 200 or not rooms:
            return
        new = {}
        for r in rooms:
            try:
                new[int(r["room"])] = r
            except (KeyError, ValueError, TypeError):
                continue
        for n, r in new.items():
            was = self.rooms.get(n)
            dirty = r.get("clean") is False
            if dirty and n not in self.dirty_since:
                self.dirty_since[n] = self.api.now or 0.0
            if not dirty:
                self.dirty_since.pop(n, None)
                self.pending_clean.pop(n, None)
        self.rooms = new

    def refresh_bookings(self) -> None:
        st, p = self.api.get("/bookings")
        items = list(as_list(p, "bookings"))
        if st != 200:
            return
        pages = int(p.get("pages", 1) or 1) if isinstance(p, dict) else 1
        for pg in range(2, min(pages, 30) + 1):          # the report is PAGINATED
            st2, p2 = self.api.get(f"/bookings?page={pg}")
            if st2 == 200:
                items += as_list(p2, "bookings")
            else:
                log(f"bookings page {pg}/{pages} failed ({st2}); will retry next refresh", "WARN")
                self.needs_booking_refresh = True
        if not getattr(self, "_dumped_bk", False):
            self._dumped_bk = True
            dump("bookings_raw.jsonl", {"keys": list(p) if isinstance(p, dict) else "list", "n": len(items), "sample": items[:2]})
        for b in items:
            bid = str(b.get("booking_id"))
            merged = {**self.bookings.get(bid, {}), **b}
            if bid in self.overlay:
                merged.update(self.overlay[bid])
            self.bookings[bid] = merged
            if b.get("room") and bid not in self.posted:
                try:
                    self.posted[bid] = int(b["room"])
                except (ValueError, TypeError):
                    pass
        self.needs_booking_refresh = False
        self.last_booking_refresh = time.monotonic()

    # ---- events ------------------------------------------------------------
    def poll_events(self) -> None:
        for _ in range(10):  # drain up to 500 events per cycle
            st, p = self.api.get(f"/events?after={self.cursor}")
            events = as_list(p, "events")
            if st != 200:
                return
            for ev in events:
                eid = ev.get("event_id")
                if eid in self.seen_events:
                    continue            # server repeats old events
                self.seen_events.add(eid)
                dump("events.jsonl", ev)
                try:
                    self.handle_event(ev)
                except Exception as e:
                    log(f"event handler error {e!r} on {ev}", "ERROR")
            nxt = p.get("next") if isinstance(p, dict) else None
            if nxt is None and isinstance(p, dict):
                nxt = p.get("next_after", p.get("cursor"))
            if nxt is None and events:
                nxt = max(int(e.get("event_id", 0)) for e in events)
            if nxt is not None and int(nxt) >= self.cursor:
                self.cursor = int(nxt)
            if len(events) < 50:
                return

    def handle_event(self, ev: dict) -> None:
        typ = ev.get("type", "")
        d = ev.get("data") or {}
        bid = str(d.get("booking_id")) if d.get("booking_id") is not None else None
        at = to_minutes(ev.get("occurred_at")) or self.api.now
        log(f"EVENT {ev.get('event_id')} {typ} {json.dumps(d)}", "EVT")
        if typ == "booking.created":
            if bid:
                flat = d.get("booking") if isinstance(d.get("booking"), dict) else d
                self.bookings[bid] = {**self.bookings.get(bid, {}), **flat, "booking_id": bid}
                self.bookings[bid].update(self.overlay.get(bid, {}))   # a cancel may have arrived first
            self.needs_booking_refresh = True
        elif typ == "booking.changed":
            if bid:
                ch = d.get("changes") if isinstance(d.get("changes"), dict) else {}
                if not ch and "field" in d:
                    ch = {d["field"]: d.get("new", d.get("to", d.get("value")))}
                if not ch:
                    ch = {k: v for k, v in d.items() if k not in ("booking_id",)}
                self.overlay.setdefault(bid, {}).update(ch)
                self.bookings[bid] = {**self.bookings.get(bid, {"booking_id": bid}), **ch}
                self.constraint_cache.pop(bid, None)
                if "room" not in ch:
                    pass
            self.needs_booking_refresh = True
        elif typ == "booking.cancelled":
            if bid:
                self.overlay.setdefault(bid, {})["status"] = "cancelled"
                self.bookings.setdefault(bid, {"booking_id": bid})["status"] = "cancelled"
                self.plan.pop(bid, None)
        elif typ == "guest.arrived":
            if bid:
                self.overlay.setdefault(bid, {})["_arrived_at"] = at
                self.bookings.setdefault(bid, {"booking_id": bid})["_arrived_at"] = at
        elif typ == "guest.checked_out":
            if bid:
                self.overlay.setdefault(bid, {})["status"] = "checked_out"
                self.bookings.setdefault(bid, {"booking_id": bid})["status"] = "checked_out"
                self.plan.pop(bid, None)
            if d.get("room") is not None:
                try:
                    self.dirty_since.setdefault(int(d["room"]), at or 0.0)
                except (ValueError, TypeError):
                    pass
        elif typ == "message.received":
            self.messages.append({"id": d.get("message_id"), "bid": bid, "text": d.get("text", ""), "at": at})
        elif typ == "cleaning.finished":
            try:
                self.pending_clean.pop(int(d.get("room")), None)
            except (ValueError, TypeError):
                pass
        elif typ == "repair.finished":
            try:
                self.pending_repair.pop(int(d.get("room")), None)
            except (ValueError, TypeError):
                pass
        elif typ == "notice":
            self.on_notice(d.get("text", ""))

    # ---- notice ------------------------------------------------------------
    def on_notice(self, text: str) -> None:
        bar = "!" * 70
        log(f"\n{bar}\nNOTICE FROM HOTEL SYSTEM:\n{text}\n{bar}", "NOTICE")
        dump("notices.jsonl", {"hotel_time": _clock["hotel"], "text": text})
        t = text.lower()
        if "inspect" in t:
            rooms = sorted({int(x) for x in re.findall(r"\b([1-4]0[1-5])\b", t)})
            tm = re.search(r"(\d{1,2}:\d{2}\s*(?:am|pm)?)", t)
            start = to_minutes(tm.group(1)) if tm else None
            words = {"one": 1, "an": 1, "a": 1, "two": 2, "three": 3}
            dm = re.search(r"for (\d+|one|an|a|two|three) (hour|minute)", t)
            dur = 60.0
            if dm:
                k = dm.group(1)
                dur = float(words.get(k, k if k.isdigit() else 1)) * (60 if dm.group(2) == "hour" else 1)
            if rooms and start is not None:
                self.inspections.append({"rooms": rooms, "start": start, "end": start + dur + 5})
                log(f"INSPECTION rooms={rooms} must be EMPTY+CLEAN by {fmt_min(start)} until {fmt_min(start + dur + 5)}. "
                    f"Guests will be moved, rooms cleaned first.", "NOTICE")
                self.ov["notes"] = f"{_clock['hotel']}: {text[:200]}"
                return
        changed = []
        rooms = {int(x) for x in re.findall(r"\b([1-4]0[1-5])\b", t)}
        for m in re.finditer(r"floor\s*([1-4])|([1-4])(?:st|nd|rd|th)\s*floor", t):
            fl = int(m.group(1) or m.group(2))
            rooms |= {fl * 100 + i for i in range(1, 6)}
        bad = re.search(r"out of service|leak|flood|closed|do not use|don'?t use|unavailable|unusable|damaged|off.?limits|"
                        r"burst|no power|smoke|fire|broken|not safe|unsafe", t)
        good = re.search(r"back in service|re-?open|available again|safe to use|resolved|all clear|fixed", t)
        if rooms and bad and not good:
            cur = self.blocked() | rooms
            self.ov["blocked_rooms"] = sorted(cur)
            changed.append(f"blocked_rooms={sorted(cur)}")
        elif rooms and good:
            cur = self.blocked() - rooms
            self.ov["blocked_rooms"] = sorted(cur)
            changed.append(f"unblocked {sorted(rooms)}")
        if "cleaner" in t and re.search(r"sick|\bill\b|off sick|unavailable|absent|only one|one cleaner|left|gone", t):
            self.ov["max_cleaners"] = 1
            changed.append("max_cleaners=1")
        self.ov["notes"] = f"{_clock['hotel']}: {text[:200]}"
        if changed:
            self.save_overrides()
            log("AUTO-APPLIED from notice (VERIFY!): " + "; ".join(changed), "NOTICE")
        else:
            log("No automatic action matched. OPERATOR: read the notice, edit overrides.json or use the manual CLI.", "NOTICE")
        try:
            print("\a", end="", flush=True)
        except Exception:
            pass

    # ---- booking helpers ---------------------------------------------------
    def in_house(self) -> dict[str, int]:
        """booking_id -> room, from the (live) rooms view."""
        by_guest = {str(b.get("guest", "")).lower(): bid for bid, b in self.bookings.items() if b.get("guest")}
        out = {}
        for n, r in self.rooms.items():
            occ = r.get("occupied_by")
            if occ in (None, "", False):
                continue
            key = str(occ)
            bid = key if key in self.bookings else by_guest.get(key.lower(), key)
            out[bid] = n
        return out

    def constraints(self, bid: str, b: dict) -> dict:
        if bid in self.constraint_cache:
            return self.constraint_cache[bid]
        comment = b.get("comment") or ""
        base = rule_constraints(comment)
        self.constraint_cache[bid] = base   # use rules immediately

        if USE_LLM and comment.strip():
            def work():
                res = llm_constraints(comment)
                if res:
                    # AI may only ADD hard constraints the rules missed; never weaken a rule-detected need
                    if base["floor_only"] and not res["floor_only"]:
                        res["floor_only"] = base["floor_only"]
                    self.constraint_cache[bid] = res
                    log(f"AI constraints for {bid}: {res}", "AI")
            self.pool.submit(work)
        return base

    def status_terminal(self, b: dict) -> bool:
        return str(b.get("status", "")).lower() in TERMINAL

    # ---- room scoring --------------------------------------------------------
    def room_cost(self, bid, b, n, info, cons, relax, now, blocked, repair_rooms):
        if n in blocked or n in repair_rooms:
            return None
        occ = info.get("occupied_by")
        if occ not in (None, "", False) and str(occ) not in (bid, str(b.get("guest", ""))):
            return None
        if info.get("cleaner_inside"):
            return None
        need = rank_of_type(b.get("room_type"))
        have = rank_of_type(info.get("type"), n)
        if have < need:
            return None
        floor = int(info.get("floor", n // 100))
        step_free = bool(b.get("step_free"))
        guess = bool(b.get("_guess"))
        cost = 0.0
        if step_free and floor != 1:
            if not guess:
                return None
            cost += 15            # unknown guest: prefer floor 1 but never leave them roomless
        cost += -4.0 * have if guess else 10.0 * (have - need)
        if not relax:
            if cons["floor_only"] and floor not in cons["floor_only"]:
                return None
            if cons["min_rank"] and have < cons["min_rank"]:
                return None
            if cons.get("upgrade") and have < need + 1:
                return None
            if cons["prefer_floors"] and floor not in cons["prefer_floors"]:
                cost += 8
            elif cons["prefer_floors"]:
                cost -= 2 * (len(cons["prefer_floors"]) - cons["prefer_floors"].index(floor))
            if cons["prefer_bigger"]:
                cost -= 12.0 * (have - need)
        if floor == 1 and not step_free and not (cons["floor_only"] and 1 in cons["floor_only"]):
            cost += 6          # keep step-free rooms for the guests who need them
        if info.get("clean") is False:
            arrive = to_minutes(b.get("arrival_time"))
            if b.get("_arrived_at") is not None or arrive is None or arrive - now < 60:
                return None    # dirty room can't be ready in time
            cost += 25
        if self.posted.get(bid) == n:
            cost -= 5          # stability: don't churn assignments
        return cost

    def solve(self, items, now, blocked, repair_rooms):
        feas = {}
        for relax in (False, True):
            for bid, b in items:
                cons = self.constraints(bid, b)
                feas[(bid, relax)] = {
                    n: c for n, info in self.rooms.items()
                    if (c := self.room_cost(bid, b, n, info, cons, relax, now, blocked, repair_rooms)) is not None}
        assign: dict[str, int] = {}
        taken: dict[int, str] = {}
        order = sorted(items, key=lambda it: (len(feas[(it[0], False)]) or 99, to_minutes(it[1].get("arrival_time")) or 0))
        for relax in (False, True):
            for bid, b in order:
                if bid in assign:
                    continue
                opts = {n: c for n, c in feas[(bid, relax)].items() if n not in taken}
                if opts:
                    n = min(opts, key=lambda k: (opts[k], k))
                    assign[bid] = n
                    taken[n] = bid
        # one-level augmenting swap for anyone still unmatched
        for bid, b in items:
            if bid in assign:
                continue
            for n in sorted(feas[(bid, True)], key=lambda k: feas[(bid, True)][k]):
                holder = taken.get(n)
                if holder is None:
                    continue
                alt = {m: c for m, c in feas[(holder, True)].items() if m not in taken}
                if alt:
                    m = min(alt, key=lambda k: alt[k])
                    assign[holder], taken[m] = m, holder
                    assign[bid], taken[n] = n, bid
                    break
        return assign

    # ---- assignment ----------------------------------------------------------
    def plan_and_assign(self) -> None:
        if self.ov.get("pause_auto_assign") or not self.rooms or self.api.now is None:
            return
        now = self.api.now
        blocked = self.blocked()
        repair_rooms = set(self.pending_repair)
        inh = self.in_house()
        items, evac = [], []
        for bid, b in self.bookings.items():
            if self.status_terminal(b):
                continue
            if bid in inh:
                if self.ov.get("evacuate", True) and inh[bid] in blocked:
                    evac.append((bid, b))
                continue
            arrived = b.get("_arrived_at") is not None
            arrive = to_minutes(b.get("arrival_time"))
            if arrived or (arrive is not None and arrive <= now + PLAN_AHEAD_MIN):
                items.append((bid, b))
        work = items + evac
        if not work:
            return
        if any("room_type" not in b for _, b in work) and time.monotonic() - self.last_booking_refresh > 3:
            self.refresh_bookings()
            work = [(bid, self.bookings.get(bid, b)) for bid, b in work]
        # still unknown after refresh -> play safe: step-free double (never too small / never off floor 1 if possible)
        work = [(bid, b if "room_type" in b else {**b, "room_type": "single", "step_free": True, "_guess": True}) for bid, b in work]
        assign = self.solve(work, now, blocked, repair_rooms)
        self.plan = assign
        for bid, b in sorted(work, key=lambda it: (it[1].get("_arrived_at") is None, to_minutes(it[1].get("arrival_time")) or 0)):
            n = assign.get(bid)
            if n is None:
                if b.get("_arrived_at") is not None and now - self._warned.get(bid, -99) >= 30:
                    self._warned[bid] = now
                    log(f"no clean suitable room yet for ARRIVED {bid} ({b.get('room_type')}, step_free={b.get('step_free')})", "WARN")
                continue
            is_evac = any(bid == e[0] for e in evac)
            if self.posted.get(bid) == n:
                continue
            if time.monotonic() - self.assign_fail.get(bid, 0) < 3:
                continue
            st, p = self.api.post("/assign", {"booking_id": bid if not bid.isdigit() else int(bid), "room": n})
            if st in (200, 201):
                self.posted[bid] = n
                log(f"ASSIGN {bid} -> {n}{' (EVACUATION MOVE)' if is_evac else ''} "
                    f"[{b.get('room_type')}, sf={b.get('step_free')}, comment={b.get('comment')!r}]", "ACT")
            else:
                self.assign_fail[bid] = time.monotonic()
                log(f"assign {bid}->{n} failed {st}: {p}", "WARN")

    # ---- cleaning ---------------------------------------------------------------
    def process_cleaning(self) -> None:
        if self.ov.get("pause_cleaning") or not self.rooms or self.api.now is None:
            return
        now = self.api.now
        for n in [n for n, t in self.pending_clean.items() if now - t > CLEAN_JOB_MIN + 15]:
            self.pending_clean.pop(n, None)    # safety expiry if the finished event was missed
        busy = {n for n, r in self.rooms.items() if r.get("cleaner_inside")} | set(self.pending_clean)
        free = int(self.ov.get("max_cleaners", 2)) - len(busy)
        if free <= 0:
            return
        reserved = {n: bid for bid, n in self.plan.items()}
        blocked = self.blocked()
        cands = []
        for n, r in self.rooms.items():
            insp = self.inspection_rooms()
            if r.get("clean") is not False or n in busy or (n in blocked and n not in insp):
                continue
            if r.get("occupied_by") not in (None, "", False):
                continue   # NEVER send a cleaner into a room with a guest
            deadline = self.dirty_since.setdefault(n, now) + CLEAN_DEADLINE_MIN
            urgent = deadline
            for i in self.inspections:
                if n in i["rooms"] and now < i["end"]:
                    urgent = min(urgent, i["start"] - 45)   # inspector rooms jump the queue
            bid = reserved.get(n)
            if bid:
                b = self.bookings.get(bid, {})
                arr = now if b.get("_arrived_at") is not None else to_minutes(b.get("arrival_time"))
                if arr is not None:
                    urgent = min(urgent, arr - CLEAN_JOB_MIN - 10)
            cands.append((urgent, n))
        for _, n in sorted(cands)[:free]:
            st, p = self.api.post("/clean", {"room": n})
            if st in (200, 201):
                self.pending_clean[n] = now
                log(f"CLEAN room {n} (dirty since {fmt_min(self.dirty_since.get(n))})", "ACT")
            else:
                log(f"clean {n} failed {st}: {p}", "WARN")

    # ---- repairs ----------------------------------------------------------------
    def queue_repair(self, room: int, deadline: float, prio: int) -> None:
        if room in self.pending_repair or any(q["room"] == room for q in self.repair_queue):
            for q in self.repair_queue:
                if q["room"] == room:
                    q["deadline"], q["prio"] = min(q["deadline"], deadline), min(q["prio"], prio)
            return
        self.repair_queue.append({"room": room, "deadline": deadline, "prio": prio})
        log(f"repair queued for room {room}, due by {fmt_min(deadline)}", "NOTE")

    def process_repairs(self) -> None:
        now = self.api.now
        if now is None:
            return
        for n in [n for n, t in self.pending_repair.items() if now - t > REPAIR_JOB_MIN + 15]:
            self.pending_repair.pop(n, None)
        while self.repair_queue and len(self.pending_repair) < int(self.ov.get("max_repairers", 1)):
            self.repair_queue.sort(key=lambda q: (q["prio"], q["deadline"]))
            q = self.repair_queue.pop(0)
            st, p = self.api.post("/repair", {"room": q["room"]})
            if st in (200, 201):
                self.pending_repair[q["room"]] = now
                log(f"REPAIR sent to room {q['room']}", "ACT")
            else:
                log(f"repair {q['room']} failed {st}: {p}", "WARN")
                q["prio"] += 1
                self.repair_queue.append(q)
                break

    # ---- messages ----------------------------------------------------------------
    def handle_messages(self) -> None:
        todo = [m for m in self.messages if m["id"] not in self.replied]
        if not todo:
            return
        inh = self.in_house()
        def urgency(m):
            return 0 if classify_rules(m["text"])["escalate"] and "safety" in classify_rules(m["text"])["topics"] else 1
        for m in sorted(todo, key=lambda m: (urgency(m), m["at"] or 0)):
            if self.reply_fail.get(m["id"], 0) >= 3:
                continue
            res = classify_rules(m["text"])
            if USE_LLM and res["topics"] == ["question"]:
                ai = llm_classify(m["text"])
                if ai:
                    res["topics"] = sorted(set(ai["topics"]))
                    res["escalate"] = res["escalate"] or ai["escalate"]
            topics = res["topics"]
            escalate = bool({"safety", "refund"} & set(topics)) or res["escalate"]
            room = inh.get(m["bid"] or "") or self.plan.get(m["bid"] or "")
            repair_queued = False
            if res["repair"] and room:
                due = (m["at"] or self.api.now or 0) + (30 if escalate else 120) - 10
                self.queue_repair(int(room), due, 0 if "safety" in topics else 1)
                repair_queued = True
            text = compose_reply(topics, repair_queued)
            st, p = self.api.post("/reply", {"message_id": m["id"], "text": text, "topics": topics, "escalate": escalate})
            if st in (200, 201):
                self.replied.add(m["id"])
                log(f"REPLY {m['id']} topics={topics} escalate={escalate} :: {m['text'][:80]!r}", "ACT")
            else:
                self.reply_fail[m["id"]] = self.reply_fail.get(m["id"], 0) + 1
                log(f"reply {m['id']} failed {st}: {p}", "WARN")
                if st in (400, 409, 422) and "already" in json.dumps(p).lower():
                    self.replied.add(m["id"])

    # ---- main loop ----------------------------------------------------------------
    def check_finished(self) -> bool:
        st, p = self.api.get("/status")
        if st == 200 and isinstance(p, dict):
            dump("status.jsonl", p)
            flat = json.dumps(p).lower()
            if p.get("finished") is True or p.get("done") is True or str(p.get("status", p.get("state", ""))).lower() in (
                    "finished", "done", "closed", "complete", "completed", "ended"):
                return True
            if "finished\": true" in flat:
                return True
        return False

    def run(self) -> None:
        log(f"Autopilot starting. LLM={'on' if USE_LLM else 'off'} base={BASE_URL}")
        self.reload_overrides()
        last_status = 0.0
        idle_failures = 0
        while True:
            t0 = time.monotonic()
            for name, fn in (("events", self.poll_events), ("rooms", self.refresh_rooms)):
                try:
                    fn()
                except Exception as e:
                    log(f"{name} step error: {e!r}", "ERROR")
            try:
                if self.needs_booking_refresh or time.monotonic() - self.last_booking_refresh > BOOKINGS_REFRESH_SECONDS:
                    self.refresh_bookings()
                self.reload_overrides()
            except Exception as e:
                log(f"refresh error: {e!r}", "ERROR")
            for name, fn in (("messages", self.handle_messages), ("repairs", self.process_repairs),
                             ("assign", self.plan_and_assign), ("cleaning", self.process_cleaning)):
                try:
                    fn()
                except Exception as e:
                    import traceback
                    log(f"{name} step error: {e!r}\n{traceback.format_exc()}", "ERROR")
            if time.monotonic() - last_status > 5:
                last_status = time.monotonic()
                if self.check_finished():
                    log("Day finished. Final state dumped in logs/. Check your score on the web page.", "DONE")
                    return
            time.sleep(max(0.0, LOOP_SECONDS - (time.monotonic() - t0)))


# ----------------------------------------------------------------------------
# 5. CLI  (also the operator's manual controls during a live day)
# ----------------------------------------------------------------------------
def cli(argv: list[str]) -> int:
    if not KEY:
        print("Set HOTEL_KEY first (export HOTEL_KEY=...)")
        return 2
    cmd = argv[0] if argv else "run"
    api = Api()
    if cmd == "run":
        try:
            Hotel().run()
        except KeyboardInterrupt:
            log("stopped by operator")
        return 0
    if cmd in ("status", "rooms", "bookings"):
        print(json.dumps(api.get("/" + cmd)[1], indent=2))
    elif cmd == "events":
        print(json.dumps(api.get(f"/events?after={argv[1] if len(argv) > 1 else 0}")[1], indent=2))
    elif cmd == "assign" and len(argv) == 3:
        print(api.post("/assign", {"booking_id": argv[1], "room": int(argv[2])}))
    elif cmd in ("clean", "repair") and len(argv) == 2:
        print(api.post("/" + cmd, {"room": int(argv[1])}))
    elif cmd == "reply" and len(argv) >= 4:
        # reply <message_id> "<text>" topic1,topic2 [escalate]
        print(api.post("/reply", {"message_id": argv[1], "text": argv[2], "topics": argv[3].split(","),
                                  "escalate": len(argv) > 4 and argv[4].lower() == "true"}))
    else:
        print("usage: hotel_agent.py [run|status|rooms|bookings|events N|assign BOOKING ROOM|clean ROOM|repair ROOM|"
              "reply MSG_ID 'text' topic1,topic2 [true]]")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))