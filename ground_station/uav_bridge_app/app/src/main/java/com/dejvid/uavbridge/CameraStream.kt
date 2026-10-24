package com.dejvid.uavbridge

import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Base64
import dji.sdk.keyvalue.value.common.ComponentIndexType
import dji.v5.manager.datacenter.MediaDataCenter
import dji.v5.manager.interfaces.ICameraStreamManager
import org.java_websocket.WebSocket
import org.java_websocket.handshake.ClientHandshake
import org.java_websocket.server.WebSocketServer
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.InetSocketAddress
import java.nio.ByteBuffer
import java.util.Collections

/**
 * Camera frames to the ground station, on port 8767.
 *
 * Serves the same packet shape camera_stream.py produces in Webots, so
 * aruco_processor.py needs only one change: handling JPEG as well as raw.
 *
 *   {
 *     "width": 400, "height": 240, "channels": 4,
 *     "encoding": "jpeg",          <- the sim omits this and sends raw BGRA
 *     "frame": "<base64>",
 *     "position": [x, y, z],
 *     "yaw": <radians>,
 *     "timestamp": <seconds>,
 *     "seq": <int>
 *   }
 *
 * Why JPEG rather than raw BGRA like the sim: 400x240x4 is 384 KB per frame,
 * and at 10 fps that is roughly 30 Mbit/s. Fine over localhost, not fine over
 * WiFi. JPEG at the same resolution is around 20 KB, so about 1.6 Mbit/s.
 *
 * Frames are downscaled to 400x240 to match what the ArUco pipeline expects.
 * NOTE: matching the resolution does NOT make the sim's camera intrinsics
 * valid. aruco_detector.py assumes a 45 degree horizontal field of view; the
 * Mini 3 Pro's camera is far wider, so FX/FY must be recomputed for the real
 * camera or every world position it reports will be wrong.
 */
object CameraStream {

    const val PORT = 8767

    /** Match the sim's frame size so the pipeline downstream is unchanged. */
    private const val OUT_W = 400
    private const val OUT_H = 240
    private const val JPEG_QUALITY = 70

    /** Throttle: the aircraft sends 30 fps, ArUco does not need that. */
    private const val MIN_FRAME_INTERVAL_MS = 100L   // 10 fps

    private var server: FrameServer? = null
    private var listener: ICameraStreamManager.CameraFrameListener? = null
    private var cameraIndex = ComponentIndexType.LEFT_OR_MAIN

    @Volatile private var seq = 0
    @Volatile private var lastSentAt = 0L
    @Volatile var clients = 0;      private set
    @Volatile var framesSent = 0;   private set
    @Volatile var streaming = false; private set

    private var scaled: Bitmap? = null

    fun start() {
        if (server != null) return
        server = FrameServer(PORT).apply {
            isReuseAddr = true
            start()
        }
    }

    fun stop() {
        stopListening()
        runCatching { server?.stop(500) }
        server = null
        clients = 0
    }

    /**
     * Begin pulling frames. Safe to call before an aircraft is connected —
     * MSDK simply delivers nothing until there is a camera.
     */
    fun startListening() {
        if (listener != null) return
        val l = object : ICameraStreamManager.CameraFrameListener {
            override fun onFrame(
                frameData: ByteArray, offset: Int, length: Int,
                width: Int, height: Int, format: ICameraStreamManager.FrameFormat
            ) {
                // Drop frames rather than queue them: a late frame is worse
                // than no frame for a control loop, and encoding every one
                // would saturate both CPU and link.
                val now = System.currentTimeMillis()
                if (clients == 0 || now - lastSentAt < MIN_FRAME_INTERVAL_MS) return
                lastSentAt = now
                runCatching { encodeAndSend(frameData, offset, length, width, height) }
            }
        }
        listener = l
        MediaDataCenter.getInstance().cameraStreamManager.addFrameListener(
            cameraIndex, ICameraStreamManager.FrameFormat.RGBA_8888, l
        )
        streaming = true
    }

    fun stopListening() {
        listener?.let {
            runCatching {
                MediaDataCenter.getInstance().cameraStreamManager.removeFrameListener(it)
            }
        }
        listener = null
        streaming = false
    }

    fun setCameraIndex(index: ComponentIndexType) {
        if (index == cameraIndex) return
        val wasOn = listener != null
        stopListening()
        cameraIndex = index
        if (wasOn) startListening()
    }

    // ── Encoding ──────────────────────────────────────────────────────────────

    private fun encodeAndSend(data: ByteArray, offset: Int, length: Int,
                              width: Int, height: Int) {
        if (width <= 0 || height <= 0) return

        val full = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        full.copyPixelsFromBuffer(ByteBuffer.wrap(data, offset, length))

        val out = if (width == OUT_W && height == OUT_H) full else {
            val m = Matrix().apply {
                setScale(OUT_W.toFloat() / width, OUT_H.toFloat() / height)
            }
            Bitmap.createBitmap(full, 0, 0, width, height, m, true)
        }

        val jpeg = ByteArrayOutputStream(32 * 1024).also {
            out.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, it)
        }.toByteArray()

        if (out !== full) out.recycle()
        full.recycle()

        // Pose is attached to the frame so the ArUco projection uses the
        // pose at capture time, not whenever the packet happens to arrive.
        val tel = DroneControl.telemetry()
        val packet = JSONObject().apply {
            put("width", OUT_W)
            put("height", OUT_H)
            put("channels", 3)
            put("encoding", "jpeg")
            put("frame", Base64.encodeToString(jpeg, Base64.NO_WRAP))
            put("position", tel.optJSONArray("position") ?: JSONArray())
            put("yaw", tel.optDouble("yaw", 0.0))
            put("timestamp", System.currentTimeMillis() / 1000.0)
            put("seq", ++seq)
        }

        server?.broadcastFrame(packet.toString())
        framesSent++
    }

    // ── Server ────────────────────────────────────────────────────────────────

    private class FrameServer(port: Int) : WebSocketServer(InetSocketAddress(port)) {

        private val conns = Collections.synchronizedSet(mutableSetOf<WebSocket>())

        override fun onOpen(conn: WebSocket, handshake: ClientHandshake) {
            conns.add(conn)
            clients = conns.size
            // Only pull frames while somebody is watching — decoding and
            // encoding costs battery, and battery is flight time.
            startListening()
        }

        override fun onClose(conn: WebSocket, code: Int, reason: String?, remote: Boolean) {
            conns.remove(conn)
            clients = conns.size
            if (conns.isEmpty()) stopListening()
        }

        override fun onMessage(conn: WebSocket, message: String) { /* push-only */ }

        override fun onError(conn: WebSocket?, ex: Exception) { /* keep serving */ }

        override fun onStart() { connectionLostTimeout = 0 }

        fun broadcastFrame(text: String) {
            synchronized(conns) {
                conns.toList().forEach { c ->
                    // Skip a client that hasn't drained the previous frame
                    // rather than buffering for it — a stale frame is worse
                    // than a dropped one when it carries a pose.
                    runCatching {
                        if (c.isOpen && !c.hasBufferedData()) c.send(text)
                    }
                }
            }
        }
    }
}