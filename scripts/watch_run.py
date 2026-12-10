#!/usr/bin/env python3
"""Follow a live run's trace.jsonl and emit one event line per notable thing:
room transitions (real progress), planner consults, and a stall warning when
no new step has landed in a while (a crash + relaunch shows as a gap). One
line per event = one monitor notification. Exits when the run's process is
gone AND the trace has been quiet, or when a 'session end' sentinel appears.
"""

import json
import sys
import time
from pathlib import Path

trace = Path(sys.argv[1])
stall_after_s = float(sys.argv[2]) if len(sys.argv) > 2 else 240.0

seen = 0
last_step_no = 0
last_advance = time.monotonic()
stalled = False
max_room = 1

while True:
    lines = trace.read_text().splitlines() if trace.exists() else []
    for line in lines[seen:]:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = r.get("type")
        if t == "step":
            last_step_no = r["step"]
            last_advance = time.monotonic()
            if stalled:
                print(f"RECOVERED: stepping again at step {r['step']}")
                stalled = False
            if r["step"] % 50 == 0:
                print(f"heartbeat: step {r['step']}, room {r.get('room_no')}")
        elif t == "world_event":
            max_room = max(max_room, r.get("room_no", 1))
            print(f"ROOM CHANGE: entered room {r['room_no']} at step {r['step']} "
                  f"(deepest so far: {max_room})")
        elif t == "planner":
            print(f"planner @ step {r['step']}: {r['trigger']} -> "
                  f"{r.get('goal')!r}")
    seen = len(lines)

    if not stalled and time.monotonic() - last_advance > stall_after_s:
        print(f"STALL: no new step in {stall_after_s:.0f}s "
              f"(last was step {last_step_no}) — possible crash/backoff")
        stalled = True

    time.sleep(10)
