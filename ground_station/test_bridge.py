"""
test_bridge.py — check the UAV Bridge app without needing the drone.

Verifies the whole ground-station -> app -> MSDK path:
  * command channel accepts connections and replies
  * telemetry reports MSDK registration state
  * flight commands are correctly refused with no aircraft
  * telemetry push stream is ticking

Usage:
    python test_bridge.py 192.168.68.252

The IP is the one shown on the app's status screen. Phone and computer
must be on the same WiFi.
"""

import json
import sys

import websocket


def main(ip: str) -> int:
    cmd_uri = f"ws://{ip}:8765"
    tel_uri = f"ws://{ip}:8768"
    ok = True

    # ── Command channel ──────────────────────────────────────────────────────
    print(f"Connecting to {cmd_uri} ...")
    try:
        ws = websocket.WebSocket()
        ws.settimeout(5.0)
        ws.connect(cmd_uri)
    except Exception as e:
        print(f"  FAILED to connect: {e}")
        print("\n  Phone and computer on the same network? Some WiFi networks")
        print("  isolate clients from each other, which blocks this.")
        return 1
    print("  connected\n")

    def ask(payload):
        ws.send(json.dumps(payload))
        return json.loads(ws.recv())

    # ping
    r = ask({"type": "ping"})
    print(f"ping       -> {r}")
    if not r.get("ok"):
        print("  ! expected ok=true")
        ok = False

    # telemetry
    tel = ask({"type": "telemetry"})
    print("\ntelemetry  ->")
    print(json.dumps(tel, indent=2))

    print()
    if tel.get("registered"):
        print("  registered   OK")
    else:
        print("  registered   ! false — MSDK did not register")
        ok = False

    if tel.get("connected"):
        print("  aircraft     connected — flight commands will be accepted")
    else:
        print("  aircraft     not connected (expected without the drone)")

    # Flight command should be refused while no aircraft is present.
    r = ask({"type": "takeoff"})
    print(f"\ntakeoff    -> {r}")
    if tel.get("connected"):
        print("  (aircraft present, so this was a real command)")
    elif r.get("ok"):
        print("  ! takeoff was ACCEPTED with no aircraft — guard not working")
        ok = False
    else:
        print("  correctly refused")

    ws.close()

    # ── Telemetry push stream ────────────────────────────────────────────────
    print(f"\nConnecting to {tel_uri} ...")
    try:
        tws = websocket.WebSocket()
        tws.settimeout(5.0)
        tws.connect(tel_uri)
        print("  connected — reading 5 frames")
        for i in range(5):
            frame = json.loads(tws.recv())
            print(f"  [{i+1}] state={frame.get('state')}  "
                  f"alt={frame.get('altitude')}  "
                  f"battery={frame.get('battery')}  "
                  f"connected={frame.get('connected')}")
        tws.close()
    except Exception as e:
        print(f"  FAILED: {e}")
        ok = False

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        print("Give the IP shown on the app's status screen, e.g.:")
        print("    python test_bridge.py 192.168.68.252")
        sys.exit(2)
    sys.exit(main(sys.argv[1]))