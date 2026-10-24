package com.dejvid.uavbridge

import android.os.Handler
import android.os.HandlerThread
import dji.sdk.keyvalue.key.BatteryKey
import dji.sdk.keyvalue.key.FlightControllerKey
import dji.sdk.keyvalue.value.common.Attitude
import dji.sdk.keyvalue.value.common.LocationCoordinate3D
import dji.sdk.keyvalue.value.common.Velocity3D
// DJI's key DSL lives in dji.v5.et as Kotlin extensions — create(), get()
// and action() are not members of the key classes themselves.
import dji.v5.et.action
import dji.v5.et.create
import dji.v5.et.get
import dji.sdk.keyvalue.value.flightcontroller.FlightCoordinateSystem
import dji.sdk.keyvalue.value.flightcontroller.RollPitchControlMode
import dji.sdk.keyvalue.value.flightcontroller.VerticalControlMode
import dji.sdk.keyvalue.value.flightcontroller.VirtualStickFlightControlParam
import dji.sdk.keyvalue.value.flightcontroller.YawControlMode
import dji.sdk.keyvalue.value.flightcontroller.FlightControlAuthorityChangeReason
import dji.v5.common.callback.CommonCallbacks
import dji.v5.common.error.IDJIError
import dji.v5.manager.aircraft.virtualstick.VirtualStickManager
import dji.v5.manager.aircraft.virtualstick.VirtualStickState
import dji.v5.manager.aircraft.virtualstick.VirtualStickStateListener
import org.json.JSONArray
import org.json.JSONObject

/**
 * Flight control and telemetry.
 *
 * Deliberately thin: the ground station computes WHERE to go (it owns the
 * position estimate from ArUco markers or beacons) and sends velocity
 * setpoints. This object just keeps those setpoints flowing to the aircraft
 * and reports back what the aircraft knows about itself.
 *
 * Virtual stick has a watchdog on the aircraft side — stop sending and it
 * reverts to hover. We mirror that here with our own watchdog so a dropped
 * WebSocket or a crashed ground station stops the drone rather than leaving
 * the last commanded velocity running.
 */
object DroneControl {

    /** Virtual stick commands must be sent continuously, not once. */
    private const val SEND_INTERVAL_MS = 100L      // 10 Hz

    /** Zero the velocity if the ground station goes quiet for this long. */
    private const val WATCHDOG_MS = 500L

    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    @Volatile private var sending = false

    @Volatile var virtualStickEnabled = false; private set

    /**
     * Why control was last taken away, or null if nothing has happened.
     *
     * DJI revokes virtual stick the instant anyone touches the physical
     * sticks — correct behaviour, but without surfacing it the ground
     * station would keep streaming velocities into a void and `goto` would
     * time out with no explanation. This is reported in telemetry so the
     * failure reads as "a human took the sticks" rather than "the drone
     * stopped responding".
     */
    @Volatile var authorityLost: String? = null; private set
    @Volatile var stickStateOk = false;         private set

    private var listenerInstalled = false

    /** Install once, as early as possible — authority can change at any time. */
    fun installStateListener() {
        if (listenerInstalled) return
        listenerInstalled = true
        VirtualStickManager.getInstance().setVirtualStickStateListener(
            object : VirtualStickStateListener {
                override fun onVirtualStickStateUpdate(stickState: VirtualStickState) {
                    stickStateOk = stickState.isVirtualStickEnable
                    virtualStickEnabled = stickState.isVirtualStickEnable
                    if (!stickState.isVirtualStickEnable && authorityLost == null) {
                        authorityLost = "virtual stick disabled by aircraft"
                    } else if (stickState.isVirtualStickEnable) {
                        authorityLost = null
                    }
                }

                override fun onChangeReasonUpdate(reason: FlightControlAuthorityChangeReason) {
                    // The useful one. RC stick movement shows up here.
                    authorityLost = reason.name
                }
            })
    }

    // Current setpoint, in the ground (world) frame. Units: m/s, and deg/s
    // for yaw rate.
    @Volatile private var vx = 0.0
    @Volatile private var vy = 0.0
    @Volatile private var vz = 0.0
    @Volatile private var yawRate = 0.0
    @Volatile private var lastCommandAt = 0L

    // ── Virtual stick lifecycle ───────────────────────────────────────────────

    fun enableVirtualStick(onResult: (Boolean, String?) -> Unit) {
        VirtualStickManager.getInstance().enableVirtualStick(
            object : CommonCallbacks.CompletionCallback {
                override fun onSuccess() {
                    // Advanced mode is what allows explicit velocity control
                    // rather than raw stick deflection.
                    VirtualStickManager.getInstance().setVirtualStickAdvancedModeEnabled(true)
                    virtualStickEnabled = true
                    startSendLoop()
                    onResult(true, null)
                }

                override fun onFailure(error: IDJIError) {
                    virtualStickEnabled = false
                    onResult(false, error.toString())
                }
            })
    }

    fun disableVirtualStick(onResult: (Boolean, String?) -> Unit) {
        stopSendLoop()
        zeroSetpoint()
        VirtualStickManager.getInstance().setVirtualStickAdvancedModeEnabled(false)
        VirtualStickManager.getInstance().disableVirtualStick(
            object : CommonCallbacks.CompletionCallback {
                override fun onSuccess() {
                    virtualStickEnabled = false
                    onResult(true, null)
                }

                override fun onFailure(error: IDJIError) {
                    onResult(false, error.toString())
                }
            })
    }

    /** Called when the aircraft disconnects — never keep a stale setpoint. */
    fun onAircraftLost() {
        stopSendLoop()
        zeroSetpoint()
        virtualStickEnabled = false
    }

    // ── Setpoint ──────────────────────────────────────────────────────────────

    /**
     * Set the velocity target. The send loop pushes it at 10 Hz until it is
     * replaced or the watchdog expires.
     *
     * @param vx      ground-frame velocity, m/s
     * @param vy      ground-frame velocity, m/s
     * @param vz      vertical velocity, m/s, positive up
     * @param yawRate deg/s, positive clockwise
     *
     * AXIS CONVENTION: DJI's ground frame maps pitch to one horizontal axis
     * and roll to the other. Confirm the mapping and signs empirically on
     * first flight — props off, or well clear of obstacles — before trusting
     * a closed loop built on top of it.
     */
    fun setVelocity(vx: Double, vy: Double, vz: Double, yawRate: Double) {
        this.vx = vx
        this.vy = vy
        this.vz = vz
        this.yawRate = yawRate
        this.lastCommandAt = System.currentTimeMillis()
    }

    fun stop() = zeroSetpoint()

    private fun zeroSetpoint() {
        vx = 0.0; vy = 0.0; vz = 0.0; yawRate = 0.0
        lastCommandAt = System.currentTimeMillis()
    }

    // ── Send loop ─────────────────────────────────────────────────────────────

    private fun startSendLoop() {
        if (sending) return
        sending = true
        thread = HandlerThread("vs-send").also { it.start() }
        handler = Handler(thread!!.looper).also { h ->
            h.post(object : Runnable {
                override fun run() {
                    if (!sending) return
                    pushSetpoint()
                    h.postDelayed(this, SEND_INTERVAL_MS)
                }
            })
        }
    }

    private fun stopSendLoop() {
        sending = false
        handler?.removeCallbacksAndMessages(null)
        thread?.quitSafely()
        thread = null
        handler = null
    }

    private fun pushSetpoint() {
        // Watchdog: if the ground station stopped talking, hover rather than
        // continuing on the last commanded velocity.
        val stale = System.currentTimeMillis() - lastCommandAt > WATCHDOG_MS
        val cx = if (stale) 0.0 else vx
        val cy = if (stale) 0.0 else vy
        val cz = if (stale) 0.0 else vz
        val cw = if (stale) 0.0 else yawRate

        val param = VirtualStickFlightControlParam().apply {
            rollPitchCoordinateSystem = FlightCoordinateSystem.GROUND
            rollPitchControlMode = RollPitchControlMode.VELOCITY
            verticalControlMode = VerticalControlMode.VELOCITY
            yawControlMode = YawControlMode.ANGULAR_VELOCITY
            pitch = cx
            roll = cy
            verticalThrottle = cz
            yaw = cw
        }
        VirtualStickManager.getInstance().sendVirtualStickAdvancedParam(param)
    }

    // ── Takeoff / landing ─────────────────────────────────────────────────────

    // The success lambda must declare its parameter. `action` is overloaded,
    // and a lambda that never references `it` leaves Kotlin unable to pick
    // between the zero- and one-argument forms.
    fun takeoff(onResult: (Boolean, String?) -> Unit) {
        FlightControllerKey.KeyStartTakeoff.create().action(
            { _ -> onResult(true, null) },
            { error: IDJIError -> onResult(false, error.toString()) }
        )
    }

    fun land(onResult: (Boolean, String?) -> Unit) {
        FlightControllerKey.KeyStartAutoLanding.create().action(
            { _ -> onResult(true, null) },
            { error: IDJIError -> onResult(false, error.toString()) }
        )
    }

    // ── Telemetry ─────────────────────────────────────────────────────────────

    /**
     * Snapshot of what the aircraft knows about itself.
     *
     * NOTE on "position": indoors there is none. KeyAircraftLocation3D returns
     * GPS latitude/longitude, which is meaningless without a fix, so it is
     * reported raw as `gps` and the ground station is responsible for
     * producing a usable world position from markers or beacons. `position`
     * is left as nulls rather than fabricating a plausible-looking zero.
     */
    fun telemetry(): JSONObject {
        val obj = JSONObject()

        val loc = runCatching {
            FlightControllerKey.KeyAircraftLocation3D.create()
                .get(LocationCoordinate3D(0.0, 0.0, 0.0))
        }.getOrNull()

        val att = runCatching {
            FlightControllerKey.KeyAircraftAttitude.create().get(Attitude(0.0, 0.0, 0.0))
        }.getOrNull()

        val vel = runCatching {
            FlightControllerKey.KeyAircraftVelocity.create().get(Velocity3D(0.0, 0.0, 0.0))
        }.getOrNull()

        val altitude = runCatching {
            FlightControllerKey.KeyAltitude.create().get(0.0)
        }.getOrNull() ?: 0.0

        val heading = runCatching {
            FlightControllerKey.KeyCompassHeading.create().get(0.0)
        }.getOrNull() ?: 0.0

        val flying = runCatching {
            FlightControllerKey.KeyIsFlying.create().get(false)
        }.getOrNull() ?: false

        val satellites = runCatching {
            FlightControllerKey.KeyGPSSatelliteCount.create().get(0)
        }.getOrNull() ?: 0

        val battery = runCatching {
            BatteryKey.KeyChargeRemainingInPercent.create().get(0)
        }.getOrNull() ?: 0

        // GPS, reported as-is. Useless indoors; valid outdoors.
        obj.put("gps", JSONObject().apply {
            put("latitude", loc?.latitude ?: 0.0)
            put("longitude", loc?.longitude ?: 0.0)
            put("altitude", loc?.altitude ?: 0.0)
            put("satellites", satellites)
        })

        // No world-frame position source on this airframe — the ground
        // station fills this in from its own localisation.
        obj.put("position", JSONArray().put(JSONObject.NULL)
            .put(JSONObject.NULL).put(altitude))

        obj.put("altitude", altitude)
        obj.put("yaw", Math.toRadians(heading))        // radians, matching SimBridge
        obj.put("heading_deg", heading)
        obj.put("attitude", JSONObject().apply {
            put("pitch", att?.pitch ?: 0.0)
            put("roll", att?.roll ?: 0.0)
            put("yaw", att?.yaw ?: 0.0)
        })
        obj.put("velocity", JSONArray()
            .put(vel?.x ?: 0.0).put(vel?.y ?: 0.0).put(vel?.z ?: 0.0))
        obj.put("battery", battery)
        obj.put("airborne", flying)
        obj.put("connected", MsdkBridge.isConnected)
        obj.put("registered", MsdkBridge.isRegistered)
        obj.put("virtual_stick", virtualStickEnabled)
        // Non-null means the aircraft is no longer taking our commands —
        // usually because someone moved the RC sticks.
        obj.put("authority_lost", authorityLost ?: JSONObject.NULL)
        obj.put("state", if (flying) "flying" else "idle")
        obj.put("t", System.currentTimeMillis())
        return obj
    }
}