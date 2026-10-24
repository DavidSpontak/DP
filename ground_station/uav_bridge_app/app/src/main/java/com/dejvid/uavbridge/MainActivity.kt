package com.dejvid.uavbridge

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import java.net.NetworkInterface

/**
 * Status screen. There is deliberately no flight UI — the ground station
 * drives the aircraft. This exists so you can see, at a glance on the
 * tablet, whether the bridge is up and what to connect to.
 */
class MainActivity : Activity(), MsdkBridge.Listener {

    private lateinit var status: TextView
    private val ui = Handler(Looper.getMainLooper())
    private var serverStarted = false

    private val refresh = object : Runnable {
        override fun run() {
            render()
            ui.postDelayed(this, 500)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // A sleeping screen can get the process throttled, which stalls the
        // 10 Hz stick loop. Keep it awake while the bridge is running.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        status = TextView(this).apply {
            textSize = 16f
            setTextColor(Color.WHITE)
            setPadding(48, 48, 48, 48)
            gravity = Gravity.START
        }

        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0d1117"))
            addView(status)
            fitsSystemWindows = true
        })

        // MSDK is initialised in UavBridgeApplication, which runs before this
        // and before anything can touch an SDK class. Only attach as a
        // listener here; current state is replayed on registration.
        MsdkBridge.setListener(this)
    }

    override fun onResume() {
        super.onResume()
        ui.post(refresh)
    }

    override fun onPause() {
        super.onPause()
        ui.removeCallbacks(refresh)
    }

    override fun onDestroy() {
        super.onDestroy()
        BridgeServer.stop()
        MsdkBridge.setListener(null)
    }

    // ── MSDK callbacks ────────────────────────────────────────────────────────

    override fun onRegistered(success: Boolean, error: String?) {
        // Only start serving once MSDK is usable, so the ground station
        // can't connect to a bridge that can't actually fly anything.
        if (success && !serverStarted) {
            serverStarted = true
            BridgeServer.start()
        }
        ui.post { render() }
    }

    override fun onProductConnected(connected: Boolean, productId: Int) {
        ui.post { render() }
    }

    // ── Rendering ─────────────────────────────────────────────────────────────

    private fun render() {
        val ip = localIp() ?: "no network"
        val reg = if (MsdkBridge.isRegistered) "registered" else
            "NOT registered" + (MsdkBridge.lastError?.let { "\n     $it" } ?: "")
        val air = if (MsdkBridge.isConnected)
            "connected (product ${MsdkBridge.productId})" else "no aircraft"
        val srv = if (serverStarted) "listening" else "not started"
        val vs = if (DroneControl.virtualStickEnabled) "ENABLED" else "off"
        val auth = DroneControl.authorityLost?.let { "\n    LOST: $it" } ?: ""
        val cam = if (CameraStream.streaming)
            "streaming  (${CameraStream.clients} client(s), ${CameraStream.framesSent} frames)"
        else "idle  (${CameraStream.clients} client(s))"

        status.text = """
            UAV Bridge

            MSDK        $reg
            Aircraft    $air

            Server      $srv
            Address     $ip
            Commands    ${BridgeServer.CMD_PORT}  (${BridgeServer.cmdClients} client(s))
            Telemetry   ${BridgeServer.TEL_PORT}  (${BridgeServer.telClients} client(s))

            Camera      ${CameraStream.PORT}  $cam

            Virtual stick   $vs$auth
            Last command    ${BridgeServer.lastCommand}

            Point the ground station at
              ws://$ip:${BridgeServer.CMD_PORT}
              ws://$ip:${BridgeServer.TEL_PORT}
              ws://$ip:${CameraStream.PORT}
        """.trimIndent()
    }

    /** First non-loopback IPv4 address — what the ground station dials. */
    private fun localIp(): String? = runCatching {
        NetworkInterface.getNetworkInterfaces().toList()
            .asSequence()
            .filter { it.isUp && !it.isLoopback }
            .flatMap { it.inetAddresses.toList().asSequence() }
            .firstOrNull { !it.isLoopbackAddress && it.hostAddress?.contains('.') == true }
            ?.hostAddress
    }.getOrNull()
}