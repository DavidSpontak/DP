"""
test_orchestrator_agent.py
==========================
Tests orchestrator_agent.py in isolation — no Webots, no real agents needed.

Port assignment
---------------
Each test class gets its own port range so leftover daemon threads from one
class cannot block the next.  Python unittest runs classes alphabetically:

  TestGoalDrivenMission   G  → UAV=18700  UGV=18701  Mapper=18702
  TestLLMParsing          L  → Ollama=18710  (WS mocks not needed)
  TestParametricMission   P  → UAV=18720  UGV=18721  Mapper=18722
  TestUGVTaskTypes        U  → UGV=18730  (UAV/Mapper not needed)

None of these clash with real agent ports (8771/8780/8781/11434) or each other.

Run
---
    python test_orchestrator_agent.py                  # all tests
    python test_orchestrator_agent.py --live-llm       # use real Ollama
    python test_orchestrator_agent.py -k parametric    # filter by name
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import io
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional
from unittest.mock import patch

import websockets

# ── Test log (shared across all tests, written by log()) ──────────────────────
_LOG_FILE: Optional[io.TextIOWrapper] = None
_LOG_PATH = "test_results.txt"

def log(*args, **kwargs):
    """Print to stdout and mirror to _LOG_FILE."""
    print(*args, **kwargs)
    if _LOG_FILE:
        print(*args, **kwargs, file=_LOG_FILE)


# ══════════════════════════════════════════════════════════════════════════════
# Mock server helpers
# ══════════════════════════════════════════════════════════════════════════════

class MockUAVAgent:
    """WebSocket UAV mock.  task_delay simulates real flight time."""

    def __init__(self, port: int, task_delay: float = 0.0):
        self.port        = port
        self._task_delay = task_delay
        self.received: list[dict] = []
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        time.sleep(0.5)

    def stop(self):
        if self._thread:
            self._thread.join(timeout=1.0)

    def _run(self):
        asyncio.run(self._serve())

    async def _serve(self):
        async with websockets.serve(self._handler, "127.0.0.1", self.port):
            await asyncio.sleep(180)

    async def _handler(self, ws):
        async for raw in ws:
            task = json.loads(raw)
            self.received.append(task)
            log(f"  [MockUAV:{self.port}] task={task.get('type')} "
                  f"area={task.get('area_x')}x{task.get('area_y')}")
            if self._task_delay:
                await asyncio.sleep(self._task_delay)
            await ws.send(json.dumps({"success": True, "mission_items": 10}))


class MockUGVAgent:
    """WebSocket UGV mock."""

    def __init__(self, port: int):
        self.port = port
        self.received: list[dict] = []
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        time.sleep(0.5)

    def stop(self):
        if self._thread:
            self._thread.join(timeout=1.0)

    def _run(self):
        asyncio.run(self._serve())

    async def _serve(self):
        async with websockets.serve(self._handler, "127.0.0.1", self.port):
            await asyncio.sleep(180)

    async def _handler(self, ws):
        async for raw in ws:
            task = json.loads(raw)
            self.received.append(task)
            wps = task.get("waypoints", [])
            log(f"  [MockUGV:{self.port}] task={task.get('type')} "
                  f"{len(wps)} waypoints")
            await ws.send(json.dumps({"success": True, "visited": wps}))


class MockMapperServer:
    """WebSocket mapper telemetry mock (port 8771). Sends detections after `delay` seconds."""

    def __init__(self, port: int,
                 ugv_pos=(1.2, 0.8), target_pos=(3.5, 2.1),
                 delay: float = 1.0):
        self.port        = port
        self._ugv_pos    = list(ugv_pos)
        self._target_pos = list(target_pos)
        self._delay      = delay
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        time.sleep(0.5)

    def stop(self):
        if self._thread:
            self._thread.join(timeout=1.0)

    def _run(self):
        asyncio.run(self._serve())

    async def _serve(self):
        async with websockets.serve(self._handler, "127.0.0.1", self.port):
            await asyncio.sleep(180)

    async def _handler(self, ws):
        await ws.send(json.dumps({"ugv_detected": None, "target_detected": None}))
        await asyncio.sleep(self._delay)
        payload = {
            "ugv_detected":    self._ugv_pos,
            "target_detected": self._target_pos,
            "occupancy_grid":  _fake_occupancy_grid(),
        }
        log(f"  [MockMapper:{self.port}] broadcasting "
              f"UGV={self._ugv_pos} target={self._target_pos}")
        try:
            await ws.send(json.dumps(payload))
            while True:
                await asyncio.sleep(1.0)
                await ws.send(json.dumps(payload))
        except Exception:
            pass


class MockOllama:
    """HTTP Ollama mock. Returns `canned_response` for every /api/chat POST."""

    def __init__(self, port: int, canned_response: dict):
        self.port      = port
        self._response = canned_response
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self):
        response_json = json.dumps(self._response)
        port          = self.port

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"models":[{"name":"qwen2.5:3b"}]}')

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                self.rfile.read(length)
                body = json.dumps({
                    "message": {"role": "assistant", "content": response_json}
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                pass

        self._server = HTTPServer(("127.0.0.1", port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()
        time.sleep(0.2)

    def stop(self):
        if self._server:
            self._server.shutdown()


def _fake_occupancy_grid() -> dict:
    size = 10
    return {
        "resolution":      0.1,
        "origin_x":       -1.0,
        "origin_y":       -1.0,
        "rows":            size,
        "cols":            size,
        "grid":            [[0] * size for _ in range(size)],
        "obstacle_points": [],
    }


# ══════════════════════════════════════════════════════════════════════════════
# Module import helper
# ══════════════════════════════════════════════════════════════════════════════

def _import_agent(uav_port, ugv_port, mapper_port, ollama_port):
    """Reload orchestrator_agent and redirect its endpoints to mock ports."""
    if "orchestrator_agent" in sys.modules:
        del sys.modules["orchestrator_agent"]
    import orchestrator_agent as oa
    oa.OLLAMA_URL    = f"http://127.0.0.1:{ollama_port}/api/chat"
    oa.UAV_AGENT_URI = f"ws://127.0.0.1:{uav_port}"
    oa.UGV_AGENT_URI = f"ws://127.0.0.1:{ugv_port}"
    oa.MAPPER_TEL_URI = f"ws://127.0.0.1:{mapper_port}"
    return oa


# ══════════════════════════════════════════════════════════════════════════════
# TestGoalDrivenMission   ports 18700–18702
# ══════════════════════════════════════════════════════════════════════════════

class TestGoalDrivenMission(unittest.TestCase):
    """
    goal_driven scan must stop early when mapper reports both markers found.

    MockUAV takes 1.2 s per strip; MockMapper fires after 1.0 s.
    So detections arrive during strip 1 → after strip 1 the loop sees
    found_all()=True and stops, never flying strip 2 or 3.
    """
    _UAV  = 18700
    _UGV  = 18701
    _MAPPER = 18702
    _OLL  = 18703

    @classmethod
    def setUpClass(cls):
        cls.uav  = MockUAVAgent(cls._UAV, task_delay=1.2); cls.uav.start()
        cls.ugv  = MockUGVAgent(cls._UGV);                  cls.ugv.start()
        cls.mapper = MockMapperServer(cls._MAPPER, delay=1.0);    cls.mapper.start()
        cls.oa   = _import_agent(cls._UAV, cls._UGV, cls._MAPPER, cls._OLL)

    @classmethod
    def tearDownClass(cls):
        cls.uav.stop(); cls.ugv.stop(); cls.mapper.stop()

    def test_goal_driven_stops_early(self):
        oa  = self.oa
        det = oa.DetectionState()

        stop = threading.Event()
        t = threading.Thread(
            target=oa._mapper_poller, args=(det, stop), daemon=True)
        t.start()

        uav_intent = oa.UAVIntent(
            mode="goal_driven",
            strip_width=2.0,
            altitude=2.0,
            max_area_x=5.0,
            max_area_y=6.0,   # 3 possible strips of 2 m each
            find_ugv=True,
            find_target=True,
        )

        log(f"\n  ┌─ INPUT ────────────────────────────────────────────")
        log(f"  │  UAV task  → goal_driven  find_ugv=True  find_target=True")
        log(f"  │  Max area  → 5.0×6.0 m  strip=2.0 m  (3 strips possible)")
        log(f"  │  Mapper mock → fires UGV=[1.2,0.8] target=[3.5,2.1] after 1.0 s")
        log(f"  │  UAV mock  → 1.2 s per strip (Mapper fires during strip 1)")

        results = oa.run_uav_goal_driven(uav_intent, det)
        stop.set(); t.join(timeout=3.0)

        strips_flown = len(results)

        log(f"  ├─ OUTPUT ───────────────────────────────────────────")
        for i, r in enumerate(results, 1):
            log(f"  │  Strip {i} result : {r}")
        log(f"  │  Total strips  : {strips_flown} of 3 max")
        log(f"  │  Final detects : UGV={det.ugv}  target={det.target}")
        log(f"  └────────────────────────────────────────────────────")

        self.assertGreater(strips_flown, 0, "No strips were flown at all")
        self.assertLess(strips_flown, 3,
            "Expected early stop — Mapper detections should arrive "
            "during strip 1, preventing strips 2 and 3")
        log(f"  ✓ PASS  (stopped at strip {strips_flown}, never reached strip 3)")


# ══════════════════════════════════════════════════════════════════════════════
# TestLLMParsing   ports 18710 (Ollama only)
# ══════════════════════════════════════════════════════════════════════════════

class TestLLMParsing(unittest.TestCase):
    """Unit tests for parse_mission_intent — no WS servers needed."""

    _OLL = 18710
    # Placeholder UAV/UGV/Mapper ports — nothing will actually bind there
    _UAV = 19780; _UGV = 19781; _MAPPER = 19771

    @classmethod
    def setUpClass(cls):
        cls._ollama = MockOllama(cls._OLL, {})
        cls._ollama.start()
        cls.oa = _import_agent(cls._UAV, cls._UGV, cls._MAPPER, cls._OLL)

    @classmethod
    def tearDownClass(cls):
        cls._ollama.stop()

    def _parse(self, llm_json: dict, user_text: str):
        """Run parse_mission_intent with a canned LLM response.
        Prints the NL input and the parsed intent so the round-trip is visible."""
        client = self.oa.OllamaClient(
            url=f"http://127.0.0.1:{self._OLL}/api/chat")
        raw_response = json.dumps(llm_json)
        with patch.object(client, "chat",
                          return_value=raw_response), \
             patch.object(client, "is_available", return_value=True):
            intent = self.oa.parse_mission_intent(client, user_text)

        # ── print round-trip ──────────────────────────────────────────────────
        log(f"\n  ┌─ INPUT  ──────────────────────────────────────────")
        log(f"  │  NL command : {user_text!r}")
        log(f"  │  LLM output : {raw_response}")
        log(f"  ├─ PARSED ──────────────────────────────────────────")
        log(f"  │  UAV  mode={intent.uav.mode}  "
              f"area={getattr(intent.uav,'area_x','-')}×{getattr(intent.uav,'area_y','-')}  "
              f"alt={intent.uav.altitude}  strip={intent.uav.strip_width}")
        if intent.uav.mode == "goal_driven":
            log(f"  │       find_ugv={intent.uav.find_ugv}  "
                  f"find_target={intent.uav.find_target}  "
                  f"max={getattr(intent.uav,'max_area_x','-')}×{getattr(intent.uav,'max_area_y','-')}")
        log(f"  │  UGV  type={intent.ugv.type}  "
              f"desc={intent.ugv.description!r}")
        log(f"  └───────────────────────────────────────────────────")
        return intent

    def test_parametric_full(self):
        intent = self._parse(
            {"uav_task": {"mode": "parametric", "area_x": 6, "area_y": 5,
                          "altitude": 2.5, "strip_width": 1.2},
             "ugv_task": {"type": "navigate_to_target", "description": "navigate after scan"}},
            "scan 6 by 5 metres at 2.5 m altitude then navigate to target")
        self.assertEqual(intent.uav.mode, "parametric")
        self.assertAlmostEqual(intent.uav.area_x, 6.0)
        self.assertAlmostEqual(intent.uav.area_y, 5.0)
        self.assertAlmostEqual(intent.uav.altitude, 2.5)
        self.assertAlmostEqual(intent.uav.strip_width, 1.2)
        self.assertEqual(intent.ugv.type, "navigate_to_target")
        log("  ✓ PASS")

    def test_parametric_defaults(self):
        """Missing fields fall back to defaults."""
        intent = self._parse(
            {"uav_task": {"mode": "parametric"},
             "ugv_task": {"type": "navigate_to_target", "description": "go to target"}},
            "scan the area")
        self.assertEqual(intent.uav.mode, "parametric")
        self.assertAlmostEqual(intent.uav.area_x, self.oa.DEFAULT_AREA_X)
        self.assertAlmostEqual(intent.uav.altitude, self.oa.DEFAULT_ALTITUDE)
        log("  ✓ PASS  (missing fields defaulted)")

    def test_goal_driven(self):
        intent = self._parse(
            {"uav_task": {"mode": "goal_driven", "find_ugv": True,
                          "find_target": True, "altitude": 2.0},
             "ugv_task": {"type": "navigate_to_target", "description": "navigate to found target"}},
            "find both the robot and the target marker")
        self.assertEqual(intent.uav.mode, "goal_driven")
        self.assertTrue(intent.uav.find_ugv)
        self.assertTrue(intent.uav.find_target)
        log("  ✓ PASS")

    def test_ugv_patrol(self):
        intent = self._parse(
            {"uav_task": {"mode": "goal_driven",
                          "find_ugv": True, "find_target": True},
             "ugv_task": {"type": "patrol",
                          "description": "patrol between ugv start and target"}},
            "search the whole area then make the robot patrol between the markers")
        self.assertEqual(intent.ugv.type, "patrol")
        log("  ✓ PASS")

    def test_ugv_wait(self):
        intent = self._parse(
            {"uav_task": {"mode": "parametric", "area_x": 5, "area_y": 4},
             "ugv_task": {"type": "wait", "description": "robot stays in place"}},
            "scan only, don't move the robot")
        self.assertEqual(intent.ugv.type, "wait")
        log("  ✓ PASS")

    def test_altitude_clamped(self):
        intent = self._parse(
            {"uav_task": {"mode": "parametric", "altitude": 99},
             "ugv_task": {"type": "wait", "description": ""}},
            "fly at 99 metres above")
        self.assertLessEqual(intent.uav.altitude, 10.0)
        log(f"  ✓ PASS  (altitude clamped 99→{intent.uav.altitude})")

    def test_bad_json_falls_back_to_defaults(self):
        client = self.oa.OllamaClient(
            url=f"http://127.0.0.1:{self._OLL}/api/chat")
        bad_raw = "this is not json at all"
        log(f"\n  ┌─ INPUT  ──────────────────────────────────────────")
        log(f"  │  NL command : 'complete gibberish input'")
        log(f"  │  LLM output : {bad_raw!r}")
        log(f"  ├─ PARSED ──────────────────────────────────────────")
        with patch.object(client, "chat",
                          return_value=bad_raw), \
             patch.object(client, "is_available", return_value=True):
            intent = self.oa.parse_mission_intent(client, "complete gibberish input")
        log(f"  │  UAV  mode={intent.uav.mode}  area={intent.uav.area_x}×{intent.uav.area_y}  "
              f"alt={intent.uav.altitude}  (all defaults)")
        log(f"  │  UGV  type={intent.ugv.type}")
        log(f"  └───────────────────────────────────────────────────")
        self.assertEqual(intent.uav.mode, "parametric")
        self.assertAlmostEqual(intent.uav.area_x, self.oa.DEFAULT_AREA_X)
        log("  ✓ PASS  (graceful fallback to defaults)")


# ══════════════════════════════════════════════════════════════════════════════
# TestParametricMission   ports 18720–18722
# ══════════════════════════════════════════════════════════════════════════════

class TestParametricMission(unittest.TestCase):
    """Integration: parametric scan → UAVAgent → UGV navigate."""

    _UAV  = 18720
    _UGV  = 18721
    _MAPPER = 18722
    _OLL  = 18723

    @classmethod
    def setUpClass(cls):
        cls.uav  = MockUAVAgent(cls._UAV);                   cls.uav.start()
        cls.ugv  = MockUGVAgent(cls._UGV);                   cls.ugv.start()
        cls.mapper = MockMapperServer(cls._MAPPER,
                                  ugv_pos=(1.2, 0.8),
                                  target_pos=(3.5, 2.1),
                                  delay=0.5);                cls.mapper.start()
        cls.oa   = _import_agent(cls._UAV, cls._UGV, cls._MAPPER, cls._OLL)

    @classmethod
    def tearDownClass(cls):
        cls.uav.stop(); cls.ugv.stop(); cls.mapper.stop()

    def test_parametric_end_to_end(self):
        """UAVAgent gets scan task, then UGVAgent gets navigate task."""
        oa  = self.oa
        det = oa.DetectionState()

        stop = threading.Event()
        t = threading.Thread(
            target=oa._mapper_poller, args=(det, stop), daemon=True)
        t.start()
        time.sleep(1.2)   # let mapper broadcast detections first

        uav_intent = oa.UAVIntent(area_x=6.0, area_y=5.0,
                                  altitude=2.0, strip_width=1.5)
        ugv_intent = oa.UGVIntent(type="navigate_to_target")

        log(f"\n  ┌─ INPUT ────────────────────────────────────────────")
        log(f"  │  UAV task sent → scan  area=6.0×5.0 m  alt=2.0 m  strip=1.5 m")
        log(f"  │  UGV task      → navigate_to_target")
        log(f"  │  Mapper mock   → UGV=[1.2, 0.8]  target=[3.5, 2.1]")

        uav_result = oa.run_uav_parametric(uav_intent, det)
        ugv_result = oa.run_ugv(ugv_intent, det)
        stop.set(); t.join(timeout=3.0)

        # UAV received exactly one scan task
        self.assertEqual(len(self.uav.received), 1,
            f"UAV task count: {len(self.uav.received)}")
        task = self.uav.received[0]
        self.assertEqual(task["type"], "scan")
        self.assertAlmostEqual(task["area_x"], 6.0)
        self.assertAlmostEqual(task["area_y"], 5.0)
        self.assertTrue(uav_result.get("success"))

        # UGV received navigate task with waypoints toward target
        self.assertEqual(len(self.ugv.received), 1,
            f"UGV task count: {len(self.ugv.received)}")
        nav = self.ugv.received[0]
        self.assertEqual(nav["type"], "navigate")
        self.assertGreater(len(nav["waypoints"]), 0)
        last = nav["waypoints"][-1]
        self.assertAlmostEqual(last["x"], 3.5, places=1)
        self.assertAlmostEqual(last["y"], 2.1, places=1)

        log(f"  ├─ OUTPUT ───────────────────────────────────────────")
        log(f"  │  UAVAgent received : {json.dumps(self.uav.received[0])}")
        log(f"  │  UAV result        : {uav_result}")
        log(f"  │  Detections after  : UGV={det.ugv}  target={det.target}")
        log(f"  │  UGVAgent received : type={nav['type']}  "
              f"waypoints={json.dumps(nav['waypoints'])}")
        log(f"  │  UGV result        : {ugv_result}")
        log(f"  └────────────────────────────────────────────────────")
        log(f"  ✓ PASS")


# ══════════════════════════════════════════════════════════════════════════════
# TestUGVTaskTypes   ports 18730 (UGV only)
# ══════════════════════════════════════════════════════════════════════════════

class TestUGVTaskTypes(unittest.TestCase):
    """Unit tests for UGV task dispatch with pre-set detections."""

    _UAV  = 19880   # unused — nothing will bind here
    _UGV  = 18730
    _MAPPER = 19871   # unused
    _OLL  = 19834   # unused

    @classmethod
    def setUpClass(cls):
        cls.ugv = MockUGVAgent(cls._UGV); cls.ugv.start()
        cls.oa  = _import_agent(cls._UAV, cls._UGV, cls._MAPPER, cls._OLL)

    @classmethod
    def tearDownClass(cls):
        cls.ugv.stop()

    def _det_with(self, ugv=None, target=None):
        det = self.oa.DetectionState()
        if ugv:    det._ugv    = ugv
        if target: det._target = target
        det._occ_grid = _fake_occupancy_grid()
        return det

    def _run_ugv_verbose(self, label, ugv_pos, target_pos, task_type):
        self.ugv.received.clear()
        det    = self._det_with(ugv=ugv_pos, target=target_pos)
        intent = self.oa.UGVIntent(type=task_type)
        log(f"\n  ┌─ INPUT ────────────────────────────────────────────")
        log(f"  │  UGV position : {ugv_pos}")
        log(f"  │  Target pos   : {target_pos}")
        log(f"  │  Task type    : {task_type}")
        result = self.oa.run_ugv(intent, det)
        log(f"  ├─ OUTPUT ───────────────────────────────────────────")
        if self.ugv.received:
            nav = self.ugv.received[-1]
            log(f"  │  Sent to UGV  : type={nav['type']}")
            log(f"  │  Waypoints    : {json.dumps(nav['waypoints'])}")
        else:
            log(f"  │  UGVAgent     : not contacted (skipped)")
        log(f"  │  Result       : {result}")
        log(f"  └────────────────────────────────────────────────────")
        return result

    def test_navigate_to_target(self):
        result = self._run_ugv_verbose(
            "navigate_to_target",
            ugv_pos=[1.0, 1.0], target_pos=[3.5, 2.0],
            task_type="navigate_to_target")
        self.assertTrue(result.get("success"), f"Expected success, got: {result}")
        self.assertGreater(len(self.ugv.received), 0, "UGVAgent never received a task")
        wps = self.ugv.received[-1]["waypoints"]
        self.assertAlmostEqual(wps[-1]["x"], 3.5, places=1)
        log(f"  ✓ PASS  ({len(wps)} waypoints, last={wps[-1]})")

    def test_patrol(self):
        result = self._run_ugv_verbose(
            "patrol",
            ugv_pos=[1.0, 1.0], target_pos=[3.5, 2.0],
            task_type="patrol")
        self.assertTrue(result.get("success"), f"Expected success, got: {result}")
        self.assertGreater(len(self.ugv.received), 0, "UGVAgent never received a task")
        wps = self.ugv.received[-1]["waypoints"]
        self.assertGreaterEqual(len(wps), 2)
        log(f"  ✓ PASS  ({len(wps)} waypoints covering UGV start + target)")

    def test_wait_skips_ugv(self):
        result = self._run_ugv_verbose(
            "wait",
            ugv_pos=[1.0, 1.0], target_pos=[3.5, 2.0],
            task_type="wait")
        self.assertTrue(result.get("skipped"))
        self.assertEqual(len(self.ugv.received), 0)
        log("  ✓ PASS  (UGVAgent correctly not contacted)")

    def test_no_target_skips_navigate(self):
        result = self._run_ugv_verbose(
            "no_target",
            ugv_pos=[1.0, 1.0], target_pos=None,
            task_type="navigate_to_target")
        self.assertTrue(result.get("skipped"))
        log("  ✓ PASS  (gracefully skipped — no target in detection state)")


# ══════════════════════════════════════════════════════════════════════════════
# Runner
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="OrchestratorAgent test suite")
    parser.add_argument("--live-llm", action="store_true",
                        help="Use real Ollama on localhost:11434")
    parser.add_argument("-k", metavar="PATTERN",
                        help="Run only tests whose name contains PATTERN")
    args, _ = parser.parse_known_args()

    if args.live_llm:
        # Redirect LLM tests to real Ollama; other classes don't need it
        TestLLMParsing._OLL = 11434
        log("[TEST] --live-llm: pointing LLM tests at real Ollama :11434")

    loader = unittest.TestLoader()
    if args.k:
        all_tests = loader.discover(".", pattern="test_orchestrator_agent.py")
        suite = unittest.TestSuite()
        for group in all_tests:
            for sub in group:
                for test in sub:
                    if args.k.lower() in test.id().lower():
                        suite.addTest(test)
    else:
        suite = loader.loadTestsFromModule(sys.modules[__name__])

    # ── Open log file ─────────────────────────────────────────────────────────
    global _LOG_FILE
    _LOG_FILE = open(_LOG_PATH, "w", encoding="utf-8")

    header_lines = [
        f"{'═' * 60}",
        f"  OrchestratorAgent Test Results",
        f"  Run at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  {suite.countTestCases()} test(s) selected",
        f"  Port ranges:  GoalDriven=18700-18702  LLM=18710",
        f"                Parametric=18720-18722  UGVTypes=18730",
        f"{'═' * 60}",
        "",
    ]
    for line in header_lines:
        log(line)

    # Tee unittest output into the log file too
    tee = _TeeStream(sys.stdout, _LOG_FILE)
    runner = unittest.TextTestRunner(verbosity=2, stream=tee)
    result = runner.run(suite)

    # ── Summary ───────────────────────────────────────────────────────────────
    summary_lines = [
        "",
        f"{'═' * 60}",
        f"  SUMMARY",
        f"  Tests run    : {result.testsRun}",
        f"  Passed       : {result.testsRun - len(result.failures) - len(result.errors)}",
        f"  Failures     : {len(result.failures)}",
        f"  Errors       : {len(result.errors)}",
        f"  Result       : {'PASSED' if result.wasSuccessful() else 'FAILED'}",
        f"{'═' * 60}",
        f"  Full log saved to: {_LOG_PATH}",
    ]
    for line in summary_lines:
        log(line)

    _LOG_FILE.close()
    sys.exit(0 if result.wasSuccessful() else 1)


class _TeeStream:
    """Writes to two streams simultaneously (stdout + log file)."""
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)

    def flush(self):
        for s in self._streams:
            s.flush()

    def writeln(self, data=""):
        self.write(data + "\n")


if __name__ == "__main__":
    main()