"""
fly_webots_via_realbridge.py — drive the Webots sim through the REAL
hardware code path.

Why this exists
---------------
RealBridge is what will fly the actual Mini 3 Pro: it closes the waypoint
loop on this machine and sends velocity commands to the aircraft, because
the drone only accepts velocities and only this machine knows where it is.

That loop is the riskiest code in the project and the hardest to test on
real hardware — every mistake is a crash. So point it at Webots instead.
mini3pro.py now accepts the same `move` commands the Android bridge does,
which means RealBridge cannot tell the difference, and you get to tune gains
and tolerances against real physics with nothing to break.

What this does NOT prove: DJI's axis convention. Webots will confirm your
control loop is correct; only the aircraft will confirm vx maps to the axis
you think it does.

Usage
-----
Start Webots with the world running mini3pro.py, then:

    python fly_webots_via_realbridge.py
"""

import math
import sys
import time

sys.path.insert(0, "..")          # adjust if your layout differs

try:
    from real_bridge import RealBridge
except ImportError:
    # real_bridge uses a package-relative import; fall back for flat layouts
    from UAVAgent.bridge.real_bridge import RealBridge   # type: ignore


HOST = "127.0.0.1"

# A small square, flown at 1.5 m. Deliberately modest — the point is to watch
# the loop behave, not to cover ground.
WAYPOINTS = [
    (1.0, 0.0),
    (1.0, 1.0),
    (0.0, 1.0),
    (0.0, 0.0),
]


def main() -> int:
    bridge = RealBridge(host=HOST)

    if not bridge.connect():
        print("Could not reach Webots. Is the simulation running and unpaused?")
        return 1

    # Webots reports position in its telemetry, so it can serve as the
    # position source. On real hardware this returns None and you would
    # substitute beacon localisation here instead.
    bridge.set_position_source(bridge.telemetry_position)

    # Give the telemetry poller a moment to populate.
    time.sleep(1.0)
    if bridge.telemetry_position() is None:
        print("No position in telemetry — is mini3pro.py the updated version?")
        bridge.disconnect()
        return 1

    try:
        print("\n── Takeoff ─────────────────────────────────────────────")
        if not bridge.takeoff(altitude=1.5, timeout=90.0):
            print("Takeoff failed")
            return 1
        print(f"airborne at {bridge.get_state().altitude:.2f} m")

        print("\n── Square ──────────────────────────────────────────────")
        t_start = time.time()
        for i, (x, y) in enumerate(WAYPOINTS, 1):
            t0 = time.time()
            ok = bridge.goto(x, y, timeout=60.0)
            pos = bridge.telemetry_position()
            err = math.hypot(pos[0] - x, pos[1] - y) if pos else float("nan")
            print(f"  {i}. ({x:.1f}, {y:.1f})  "
                  f"{'arrived' if ok else 'TIMEOUT'}  "
                  f"err={err:.3f} m  in {time.time() - t0:.1f}s")
            if not ok:
                print("     (raise timeout, or lower KP_XY if it is oscillating)")

        print(f"\n  square flown in {time.time() - t_start:.1f}s")

        print("\n── Yaw ─────────────────────────────────────────────────")
        for heading in (90.0, 0.0):
            ok = bridge.turn(heading, timeout=30.0)
            actual = bridge.get_telemetry().get("heading_deg", float("nan"))
            print(f"  -> {heading:.0f} deg  {'ok' if ok else 'TIMEOUT'}  "
                  f"actual={actual:.1f}")

        print("\n── Watchdog ────────────────────────────────────────────")
        # Command a velocity, then go silent. The sim should stop on its own,
        # exactly as the aircraft does when the ground station dies.
        before = bridge.telemetry_position()
        bridge.move(vx=0.4)
        time.sleep(0.4)
        print("  commanded 0.4 m/s, now going silent for 2s...")
        time.sleep(2.0)
        after = bridge.telemetry_position()
        drift = math.hypot(after[0] - before[0], after[1] - before[1])
        print(f"  moved {drift:.2f} m total — should be well under 1 m "
              f"(it would be ~1 m if the watchdog never fired)")

        print("\n── Land ────────────────────────────────────────────────")
        print("landed" if bridge.land(timeout=90.0) else "landing timed out")

    except KeyboardInterrupt:
        print("\ninterrupted — stopping")
        bridge.stop()
    finally:
        bridge.disconnect()

    return 0


if __name__ == "__main__":
    sys.exit(main())
