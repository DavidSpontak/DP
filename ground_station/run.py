"""
run.py — Ground Station Launcher
=================================
Starts vio.py, UAVAgent.py and orchestrator.py each in their own console window.
Place this in the ground_station/ root folder.

Usage:
    python run.py                    # normal run
    python run.py --visualize        # with live visualizer
    python run.py --show-preview     # show VIO camera preview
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
ROOT        = os.path.dirname(os.path.abspath(__file__))
VIO_PATH    = os.path.join(ROOT, "mapping", "mapper.py")
AGENT_PATH   = os.path.join(ROOT, "UAVAgent", "UAVAgent.py")
ARUCO_PATH   = os.path.join(ROOT, "mapping", "aruco_processor.py")
UGV_AGENT_PATH = os.path.join(ROOT, "UGVAgent", "UGVAgent.py")
ORCH_PATH   = os.path.join(ROOT, "orchestrator.py")
OUTPUT_DIR  = os.path.join(ROOT, "mapping", "output")

IS_WINDOWS = platform.system() == "Windows"

# Track temp files for cleanup
_temp_files = []

def _cleanup():
    """Remove all temporary batch files."""
    for f in _temp_files:
        try:
            if os.path.exists(f):
                os.remove(f)
        except Exception:
            pass

# Register cleanup for normal exit and signals
atexit.register(_cleanup)

def _signal_handler(sig, frame):
    _cleanup()
    sys.exit(0)

signal.signal(signal.SIGTERM, _signal_handler)
if hasattr(signal, 'SIGBREAK'):  # Windows Ctrl+Break
    signal.signal(signal.SIGBREAK, _signal_handler)


def open_console(title: str, script: str, cwd: str, extra_args: list = []) -> subprocess.Popen:
    """Open script in a new console window."""
    cmd = [sys.executable, "-u", script] + extra_args

    if IS_WINDOWS:
        import tempfile
        pid_file = os.path.join(tempfile.gettempdir(), f'orch_{os.getpid()}.pid')
        bat_lines = [
            '@echo off',
            f'cd /d "{cwd}"',
            f'"{sys.executable}" -u "{script}"' + ((' ' + ' '.join(extra_args)) if extra_args else ''),
            # Write exit signal when done
            f'echo done > "{pid_file}.done"',
            'pause',
        ]
        bat = tempfile.NamedTemporaryFile(
            mode='w', suffix='.bat', delete=False,
            dir=tempfile.gettempdir()
        )
        bat.write('\n'.join(bat_lines))
        bat.close()
        _temp_files.append(bat.name)
        _temp_files.append(pid_file + '.done')
        proc = subprocess.Popen(
            f'cmd /c start "{title}" "{bat.name}"',
            shell=True,
        )
        # Store pid_file path on proc for later use
        proc._done_file = pid_file + '.done'
        return proc
    else:
        # Linux/Mac: open new terminal
        terminal_cmd = None
        for term in ["gnome-terminal", "xterm", "konsole"]:
            if subprocess.run(["which", term],
                              capture_output=True).returncode == 0:
                terminal_cmd = term
                break

        if terminal_cmd == "gnome-terminal":
            return subprocess.Popen(
                ["gnome-terminal", "--title", title, "--",
                 sys.executable, "-u", script] + extra_args,
                cwd=cwd
            )
        elif terminal_cmd:
            return subprocess.Popen(
                [terminal_cmd, "-T", title, "-e",
                 f"{sys.executable} -u {script} {' '.join(extra_args)}"],
                cwd=cwd
            )
        else:
            # Fallback — run in same console
            print(f"[RUN] No terminal found — running {title} in background")
            return subprocess.Popen(cmd, cwd=cwd)


def wait_for_vio(timeout: float = 60.0) -> bool:
    """Wait until VIO telemetry server is accepting connections."""
    import websocket
    deadline = time.time() + timeout
    print("[RUN] Waiting for Mapper telemetry server...")
    while time.time() < deadline:
        try:
            ws = websocket.WebSocket()
            ws.settimeout(1.0)
            ws.connect("ws://127.0.0.1:8771")
            ws.close()
            print("[RUN] Mapper ready ✓")
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    parser = argparse.ArgumentParser(description="Ground Station Launcher")
    parser.add_argument("--visualize", action="store_true",
                        help="Pass --visualize to orchestrator")
    parser.add_argument("--ugv-only", action="store_true",
                        help="Skip drone mission — use existing map for UGV navigation")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[RUN] Starting Ground Station...")
    print(f"[RUN] Root: {ROOT}")

    # ── Step 1: Open VIO console ──────────────────────────────────────────────
    vio_args = []
    if not args.ugv_only:
        vio_proc = open_console(
            title  = "Mapper — ToF Occupancy Grid",
            script = VIO_PATH,
            cwd    = os.path.join(ROOT, "mapping"),
            extra_args = vio_args
        )
        print("[RUN] Mapper console opened")

        if not wait_for_vio(timeout=30.0):
            print("[RUN] ERROR: Mapper failed to start — is Webots running?")
            vio_proc.terminate()
            sys.exit(1)

        agent_proc = open_console(
            title  = "UAVAgent",
            script = AGENT_PATH,
            cwd    = os.path.join(ROOT, "UAVAgent"),
        )
        print("[RUN] UAVAgent console opened")
        time.sleep(2.0)

        aruco_proc = open_console(
            title  = "ArUco Detector",
            script = ARUCO_PATH,
            cwd    = os.path.join(ROOT, "mapping"),
        )
        print("[RUN] ArUco Detector console opened")

    # UGVAgent always opens
    ugv_agent_proc = open_console(
        title  = "UGVAgent",
        script = UGV_AGENT_PATH,
        cwd    = os.path.join(ROOT, "UGVAgent"),
    )
    print("[RUN] UGVAgent console opened")
    time.sleep(1.0)

    # ── Open Orchestrator console ──────────────────────────────────────────────
    orch_args = ["--visualize"] if args.visualize else []
    if args.ugv_only:
        orch_args.append("--ugv-only")
    orch_proc = open_console(
        title  = "Orchestrator",
        script = ORCH_PATH,
        cwd    = ROOT,
        extra_args = orch_args
    )
    print("[RUN] Orchestrator console opened")
    print(f"[RUN] Map will be saved to: {OUTPUT_DIR}")


    # Wait for orchestrator to signal completion via done file
    done_file = getattr(orch_proc, '_done_file', None)
    try:
        print("[RUN] Monitoring mission progress...")
        while True:
            if done_file and os.path.exists(done_file):
                print("[RUN] Mission complete ✓")
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("[RUN] Aborted by user")
    finally:
        time.sleep(2.0)
        _cleanup()


if __name__ == "__main__":
    main()