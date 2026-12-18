# Azzurro Hotel Autopilot

A program that runs a small hotel by itself through its HTTP API: it gives every arriving guest a
free, clean, suitable room, reads booking comments, keeps rooms clean, answers guest messages on
time, dispatches repairs, never promises refunds, and reacts to mid-day notices.

**Business problem:** a small hotel has no night-and-day front desk. Staff time is wasted on
routine decisions (which room, which cleaner next, which message is urgent) and mistakes cost
money (guests who walk away, late cleaning, a safety message missed). This automates the routine
and escalates only what needs a human manager (refunds, safety).

## Stack and why
- **Python 3, standard library only.** Zero dependencies means nothing to install on the day, nothing to break.
- **Rules first, AI optional.** The day is time-compressed (a 30 min run is a 16 h hotel day, so a
  30 hotel-minute deadline is about a minute of real time). Rules answer instantly and
  predictably. With `USE_LLM=1` an AI model additionally refines comment/message understanding, but
  it never blocks the loop and can only *add* safety (e.g. cannot remove a detected accessibility need).
- **Polling loop, ~2 cycles/s,** with a rate limiter (4.5 req/s < the 5 req/s limit), retry with backoff on 429/5xx.

## Run
```bash
export HOTEL_KEY="your key"            # never commit it
python3 hotel_agent.py run             # starts the autopilot
```
Start the day on the web page first, then start the program straight away.
Optional: `USE_LLM=1 ANTHROPIC_API_KEY=... python3 hotel_agent.py run`

Manual controls (operator, usable while the day runs):
```bash
python3 hotel_agent.py rooms | bookings | status | events 0
python3 hotel_agent.py assign BOOKING_ID ROOM
python3 hotel_agent.py clean ROOM
python3 hotel_agent.py repair ROOM
python3 hotel_agent.py reply MESSAGE_ID "text" topic1,topic2 true
```

## How it works (one loop)
`poll events -> refresh /rooms -> refresh /bookings (on booking events, or every 15 s)
-> reply to messages -> dispatch repairs -> plan + assign rooms -> dispatch cleaners`

| Area | Logic |
|---|---|
| Truth sources | `/rooms` and events are live. `/bookings` is up to 1 hotel hour stale, so event facts (cancelled, arrived, changed, checked out) are kept in an *overlay* that always wins over the report. |
| Rooms | Bookings arriving within 240 hotel min (or arrived and waiting) are planned together. Cost model: no smaller room than booked; step_free means floor 1 (hard); small penalty for upgrading and for using floor 1 on guests who don't need it; dirty rooms only if there is >=60 min to clean them. Most-constrained guest is placed first, then a swap pass rescues anyone left unmatched. Assignments are sticky (no churn) and guests already in a room are never moved, except out of a blocked room (below). |
| Comments | `rule_constraints()`: mobility/stairs -> floor 1 (hard); family room -> min type (hard); high floor/quiet/explicit floor/bigger room -> soft preferences. If no perfect room exists, soft/hard comment constraints are relaxed before the guest is left roomless, but booked type and step_free are never relaxed. |
| Cleaning | Dirty and empty rooms only (never with a guest, never with a cleaner already inside). Max 2 concurrent. Order = earliest of (4 h deadline, arrival of the guest the room is reserved for minus the job time). |
| Messages | Classified into the allowed topics (multi-label). `escalate=true` only for refund or safety. Reply text never promises money. Safety messages are answered first. Broken-item messages also queue a repair (priority for safety), one repair person, 45 min each. |
| Notice | Printed loudly, saved to `logs/.../notices.jsonl`, and heuristically applied (rooms/floors out of service -> `blocked_rooms`; sick cleaner -> `max_cleaners=1`). Guests in a blocked room are moved to a suitable room (the "good reason"). The operator can adjust anything live in `overrides.json` (hot-reloaded each cycle, no restart). |

## Files
- `hotel_agent.py` : the whole program (sections: config, API client, text understanding, engine, CLI)
- `overrides.json` : operator switches (blocked rooms, cleaner count, pause flags)
- `mock_server.py` : tiny fake hotel for offline tests
- `logs/run_*/` : `agent.log`, raw `events.jsonl`, `notices.jsonl`, `status.jsonl` (schemas and evidence for debugging)

## Assumptions to verify in practice (documented, easy to change)
1. Events answer shape: `{"events":[...],"next":N}`; parsed defensively with fallbacks.
2. `occupied_by` holds a booking_id (guest name also matched).
3. Hotel time is `HH:MM` or ISO; a bare number is treated as minutes since midnight.
4. Booking `children` is currently not used for placement unless a comment asks for space.

## Extending
Add a topic keyword set in section 3, a new cost term in `room_cost()`, or a new override key
in `DEFAULT_OVERRIDES` and read it where used. Each concern is isolated in its own method.

## Final run result and lessons
Final run: 50/100 (practice: 49 -> 71 -> 95 -> 99). The notice handler and the keyword rules for comments and messages were fitted to practice wording and did not generalize to new paraphrases (e.g. a lift-stops-at-floor-2 notice, 'two lowest levels'). Next step: AI-based understanding with rules as fallback, and notices turned into planner constraints.

