"""
run.py — Ground Station Launcher
=================================
Starts every ground-station process in its own console window.

Launch order:
  1. mapper.py          — ToF occupancy grid (waits for Webots)
  2. aruco_processor.py — ArUco detection relay
  3. agent.py           — UAVAgent (drone mission executor)
  4. ugv_agent.py       — UGVAgent (ground robot navigator)
  5. orchestrator_agent.py — Ollama NL orchestrator (interactive CLI)
                             OR orchestrator.py with --no-llm flag

Usage:
    python run.py                      # full run with LLM orchestrator
    python run.py --no-llm             # default scan, skip Ollama
    python run.py --ugv-only           # skip drone, use saved map
    python run.py --command "find both markers"   # one-shot NL command
"""

import os
import sys
import time
import atexit
import signal
import argparse
import tempfile
import subprocess
import platform

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT            = os.path.dirname(os.path.abspath(__file__))
MAPPER_PATH     = os.path.join(ROOT, "mapping",   "mapper.py")
ARUCO_PATH      = os.path.join(ROOT, "mapping",   "aruco_processor.py")
AGENT_PATH      = os.path.join(ROOT, "UAVAgent",  "UAVAgent.py")
UGV_AGENT_PATH  = os.path.join(ROOT, "UGVAgent",  "UGVAgent.py")
ORCH_AGENT_PATH = os.path.join(ROOT, "orchestrator_agent.py")
ORCH_PATH       = os.path.join(ROOT, "orchestrator.py")   # fallback / --no-llm
OUTPUT_DIR      = os.path.join(ROOT, "mapping",   "output")

IS_WINDOWS = platform.system() == "Windows"

_temp_files: list = []


# ── Cleanup ───────────────────────────────────────────────────────────────────

def _cleanup():
    for f in _temp_files:
        try:
            if os.path.exists(f):
                os.remove(f)
        except Exception:
            pass

atexit.register(_cleanup)

def _signal_handler(sig, frame):
    _cleanup()
    sys.exit(0)

signal.signal(signal.SIGTERM, _signal_handler)
if hasattr(signal, "SIGBREAK"):
    signal.signal(signal.SIGBREAK, _signal_handler)


# ── Console launcher ──────────────────────────────────────────────────────────

def open_console(title: str, script: str, cwd: str,
                 extra_args: list | None = None) -> subprocess.Popen:
    """Open a Python script in a new console window."""
    extra_args = extra_args or []

    if IS_WINDOWS:
        done_file = os.path.join(
            tempfile.gettempdir(), f"orch_{os.getpid()}_{title.replace(' ','_')}.done"
        )
        bat_lines = [
            "@echo off",
            f'cd /d "{cwd}"',
            f'"{sys.executable}" -u "{script}"'
            + ((" " + " ".join(extra_args)) if extra_args else ""),
            f'echo done > "{done_file}"',
            "pause",
        ]
        bat = tempfile.NamedTemporaryFile(
            mode="w", suffix=".bat", delete=False,
            dir=tempfile.gettempdir()
        )
        bat.write("\n".join(bat_lines))
        bat.close()
        _temp_files.append(bat.name)
        _temp_files.append(done_file)

        proc = subprocess.Popen(
            f'cmd /c start "{title}" "{bat.name}"', shell=True
        )
        proc._done_file = done_file
        return proc

    else:
        cmd = [sys.executable, "-u", script] + extra_args
        terminal = None
        for t in ("gnome-terminal", "xterm", "konsole", "xfce4-terminal"):
            if subprocess.run(["which", t], capture_output=True).returncode == 0:
                terminal = t
                break

        if terminal == "gnome-terminal":
            proc = subprocess.Popen(
                ["gnome-terminal", "--title", title, "--"] + cmd, cwd=cwd
            )
        elif terminal in ("xterm", "xfce4-terminal"):
            proc = subprocess.Popen(
                [terminal, "-T", title, "-e", " ".join(cmd)], cwd=cwd
            )
        elif terminal == "konsole":
            proc = subprocess.Popen(
                ["konsole", "--title", title, "-e"] + cmd, cwd=cwd
            )
        else:
            print(f"[RUN] No terminal found — running {title} in background")
            proc = subprocess.Popen(cmd, cwd=cwd)

        proc._done_file = None
        return proc


# ── Readiness probes ──────────────────────────────────────────────────────────

def wait_for_port(host: str, port: int, label: str,
                  timeout: float = 60.0) -> bool:
    """Poll a WebSocket port until it accepts connections."""
    import websocket as _ws
    deadline = time.time() + timeout
    print(f"[RUN] Waiting for {label} on ws://{host}:{port}...")
    while time.time() < deadline:
        try:
            ws = _ws.WebSocket()
            ws.settimeout(1.0)
            ws.connect(f"ws://{host}:{port}")
            ws.close()
            print(f"[RUN] {label} ready ✓")
            return True
        except Exception:
            time.sleep(0.5)
    print(f"[RUN] TIMEOUT waiting for {label}")
    return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ground Station Launcher")
    parser.add_argument("--no-llm", action="store_true",
                        help="Use orchestrator.py (rule-based) instead of Ollama")
    parser.add_argument("--ugv-only", action="store_true",
                        help="Skip drone mission — use saved map for UGV navigation")
    parser.add_argument("--command", "-c", metavar="TEXT",
                        help="Pass a one-shot NL command to orchestrator_agent and exit")
    parser.add_argument("--visualize", action="store_true",
                        help="Pass --visualize to orchestrator (--no-llm mode only)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("[RUN] Starting Ground Station")
    print(f"[RUN] Root: {ROOT}")

    procs = []

    if not args.ugv_only:
        # ── 1. Mapper ─────────────────────────────────────────────────────────
        p = open_console(
            title  = "Mapper — ToF occupancy grid",
            script = MAPPER_PATH,
            cwd    = os.path.join(ROOT, "mapping"),
        )
        procs.append(p)
        print("[RUN] Mapper console opened")

        if not wait_for_port("127.0.0.1", 8771, "Mapper telemetry", timeout=60.0):
            print("[RUN] ERROR: Mapper failed to start — is Webots running?")
            sys.exit(1)

        # ── 2. ArUco processor ────────────────────────────────────────────────
        p = open_console(
            title  = "ArUco Detector",
            script = ARUCO_PATH,
            cwd    = os.path.join(ROOT, "mapping"),
        )
        procs.append(p)
        print("[RUN] ArUco Detector console opened")

        # ── 3. UAVAgent ───────────────────────────────────────────────────────
        p = open_console(
            title  = "UAVAgent",
            script = AGENT_PATH,
            cwd    = os.path.join(ROOT, "UAVAgent"),
        )
        procs.append(p)
        print("[RUN] UAVAgent console opened")

        if not wait_for_port("127.0.0.1", 8780, "UAVAgent", timeout=30.0):
            print("[RUN] ERROR: UAVAgent failed to start")
            sys.exit(1)

    # ── 4. UGVAgent (always) ──────────────────────────────────────────────────
    p = open_console(
        title  = "UGVAgent",
        script = UGV_AGENT_PATH,
        cwd    = os.path.join(ROOT, "UGVAgent"),
    )
    procs.append(p)
    print("[RUN] UGVAgent console opened")

    if not wait_for_port("127.0.0.1", 8781, "UGVAgent", timeout=30.0):
        print("[RUN] ERROR: UGVAgent failed to start")
        sys.exit(1)

    # ── 5. Orchestrator ───────────────────────────────────────────────────────
    if args.no_llm:
        # Rule-based fallback
        orch_args = ["--visualize"] if args.visualize else []
        if args.ugv_only:
            orch_args.append("--ugv-only")
        orch_proc = open_console(
            title      = "Orchestrator (rule-based)",
            script     = ORCH_PATH,
            cwd        = ROOT,
            extra_args = orch_args,
        )
        print("[RUN] Rule-based orchestrator console opened")

    else:
        # Ollama LLM orchestrator
        orch_args = []
        if args.command:
            orch_args += ["--command", args.command]
        else:
            # Interactive CLI — open in its own console so user can type
            pass   # no extra args, defaults to CLI mode

        orch_proc = open_console(
            title      = "OrchestratorAgent (Ollama)",
            script     = ORCH_AGENT_PATH,
            cwd        = ROOT,
            extra_args = orch_args,
        )
        print("[RUN] OrchestratorAgent console opened")
        if not args.command:
            print("[RUN] Type your mission command in the OrchestratorAgent window")

    procs.append(orch_proc)

    print()
    print("[RUN] All processes started:")
    print("       Mapper        ws://127.0.0.1:8771")
    print("       UAVAgent      ws://127.0.0.1:8780")
    print("       UGVAgent      ws://127.0.0.1:8781")
    if not args.no_llm:
        print("       OrchestratorAgent  ws://127.0.0.1:8790  (if --server)")
    print()
    print("[RUN] Press Ctrl+C to stop all processes")

    done_file = getattr(orch_proc, "_done_file", None)
    try:
        while True:
            if done_file and os.path.exists(done_file):
                print("[RUN] Mission complete ✓")
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[RUN] Aborted by user")
    finally:
        time.sleep(1.0)
        _cleanup()


if __name__ == "__main__":
    main()