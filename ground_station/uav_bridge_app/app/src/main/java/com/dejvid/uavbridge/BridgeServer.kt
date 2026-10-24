package com.dejvid.uavbridge

import org.java_websocket.WebSocket
import org.java_websocket.handshake.ClientHandshake
import org.java_websocket.server.WebSocketServer
import org.json.JSONObject
import java.net.InetSocketAddress
import java.util.Collections

/**
 * Two WebSocket servers, mirroring the port layout mini3pro.py uses in
 * Webots so RealBridge can be a near-copy of SimBridge:
 *
 *   8765  commands    — ground station connects, sends JSON, gets a reply
 *   8768  telemetry   — push stream at 10 Hz to every connected client
 *
 * The app is the SERVER here. The ground station connects to the tablet's
 * IP, which MainActivity displays.
 */
object BridgeServer {

    const val CMD_PORT = 8765
    const val TEL_PORT = 8768

    private const val TELEMETRY_INTERVAL_MS = 100L   // 10 Hz

    private var cmdServer: CommandServer? = null
    private var telServer: TelemetryServer? = null
    private var telThread: Thread? = null
    @Volatile private var running = false

    @Volatile var cmdClients = 0; private set
    @Volatile var telClients = 0; private set
    @Volatile var lastCommand: String = "-"; private set

    fun start() {
        if (running) return
        running = true

        cmdServer = CommandServer(CMD_PORT).apply {
            isReuseAddr = true
            start()
        }
        telServer = TelemetryServer(TEL_PORT).apply {
            isReuseAddr = true
            start()
        }

        CameraStream.start()

        telThread = Thread {
            while (running) {
                try {
                    if (telClients > 0) {
                        telServer?.broadcastJson(DroneControl.telemetry())
                    }
                    Thread.sleep(TELEMETRY_INTERVAL_MS)
                } catch (e: InterruptedException) {
                    return@Thread
                } catch (e: Exception) {
                    // A telemetry read failing must not kill the stream.
                    try { Thread.sleep(TELEMETRY_INTERVAL_MS) } catch (_: Exception) { return@Thread }
                }
            }
        }.also { it.isDaemon = true; it.start() }
    }

    fun stop() {
        running = false
        CameraStream.stop()
        telThread?.interrupt()
        telThread = null
        runCatching { cmdServer?.stop(500) }
        runCatching { telServer?.stop(500) }
        cmdServer = null
        telServer = null
        cmdClients = 0
        telClients = 0
    }

    // ── Command channel ───────────────────────────────────────────────────────

    private class CommandServer(port: Int) : WebSocketServer(InetSocketAddress(port)) {

        override fun onOpen(conn: WebSocket, handshake: ClientHandshake) {
            cmdClients++
        }

        override fun onClose(conn: WebSocket, code: Int, reason: String?, remote: Boolean) {
            cmdClients = (cmdClients - 1).coerceAtLeast(0)
            // Ground station gone — don't keep flying on its last instruction.
            DroneControl.stop()
        }

        override fun onMessage(conn: WebSocket, message: String) {
            val reply = try {
                handle(JSONObject(message), conn)
            } catch (e: Exception) {
                JSONObject().put("ok", false).put("error", "bad request: ${e.message}")
            }
            // Null means the handler will reply later from a callback.
            reply?.let { conn.send(it.toString()) }
        }

        override fun onError(conn: WebSocket?, ex: Exception) { /* keep serving */ }

        override fun onStart() { connectionLostTimeout = 0 }

        private fun handle(msg: JSONObject, conn: WebSocket): JSONObject? {
            val type = msg.optString("type")
            lastCommand = type

            if (!MsdkBridge.isConnected && type != "telemetry" && type != "ping") {
                return JSONObject().put("ok", false).put("error", "aircraft not connected")
            }

            return when (type) {
                "ping" -> JSONObject().put("ok", true)

                "telemetry" -> DroneControl.telemetry()

                "move" -> {
                    DroneControl.setVelocity(
                        msg.optDouble("vx", 0.0),
                        msg.optDouble("vy", 0.0),
                        msg.optDouble("vz", 0.0),
                        msg.optDouble("yaw_rate", 0.0)
                    )
                    JSONObject().put("ok", true)
                }

                "stop" -> {
                    DroneControl.stop()
                    JSONObject().put("ok", true)
                }

                "enable_vs" -> {
                    DroneControl.enableVirtualStick { ok, err -> conn.replyLater(ok, err) }
                    null
                }

                "disable_vs" -> {
                    DroneControl.disableVirtualStick { ok, err -> conn.replyLater(ok, err) }
                    null
                }

                "takeoff" -> {
                    DroneControl.takeoff { ok, err -> conn.replyLater(ok, err) }
                    null
                }

                "land" -> {
                    DroneControl.land { ok, err -> conn.replyLater(ok, err) }
                    null
                }

                else -> JSONObject().put("ok", false).put("error", "unknown type: $type")
            }
        }

        private fun WebSocket.replyLater(ok: Boolean, err: String?) {
            val o = JSONObject().put("ok", ok)
            if (err != null) o.put("error", err)
            runCatching { send(o.toString()) }
        }
    }

    // ── Telemetry channel ─────────────────────────────────────────────────────

    private class TelemetryServer(port: Int) : WebSocketServer(InetSocketAddress(port)) {

        private val clients = Collections.synchronizedSet(mutableSetOf<WebSocket>())

        override fun onOpen(conn: WebSocket, handshake: ClientHandshake) {
            clients.add(conn)
            telClients = clients.size
        }

        override fun onClose(conn: WebSocket, code: Int, reason: String?, remote: Boolean) {
            clients.remove(conn)
            telClients = clients.size
        }

        override fun onMessage(conn: WebSocket, message: String) {
            // Telemetry is push-only; a request here just gets a snapshot.
            runCatching { conn.send(DroneControl.telemetry().toString()) }
        }

        override fun onError(conn: WebSocket?, ex: Exception) { /* keep serving */ }

        override fun onStart() { connectionLostTimeout = 0 }

        fun broadcastJson(obj: JSONObject) {
            val text = obj.toString()
            synchronized(clients) {
                clients.toList().forEach { c ->
                    runCatching { if (c.isOpen) c.send(text) }
                }
            }
        }
    }
}