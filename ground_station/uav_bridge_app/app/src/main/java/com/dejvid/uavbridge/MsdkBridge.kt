package com.dejvid.uavbridge

import android.content.Context
import dji.v5.common.error.IDJIError
import dji.v5.common.register.DJISDKInitEvent
import dji.v5.manager.SDKManager
import dji.v5.manager.interfaces.SDKManagerCallback

/**
 * MSDK lifecycle: initialise, register, track aircraft connection.
 *
 * Mirrors the sample's MSDKManagerVM but without LiveData — the bridge
 * is a headless service, so state is plain fields plus a listener.
 *
 * Registration validates the App Key in gradle.properties against this
 * app's applicationId. It needs internet but NOT the aircraft.
 */
object MsdkBridge {

    interface Listener {
        fun onRegistered(success: Boolean, error: String?)
        fun onProductConnected(connected: Boolean, productId: Int)
    }

    @Volatile var isRegistered = false;          private set
    @Volatile var isConnected = false;           private set
    @Volatile var productId: Int = -1;           private set
    @Volatile var lastError: String? = null;     private set

    private var listener: Listener? = null
    private var initialised = false

    fun setListener(l: Listener?) {
        listener = l
        // Replay current state so a late listener isn't left blank.
        l?.onRegistered(isRegistered, lastError)
        l?.onProductConnected(isConnected, productId)
    }

    fun init(appContext: Context) {
        if (initialised) return
        initialised = true

        SDKManager.getInstance().init(appContext, object : SDKManagerCallback {

            override fun onInitProcess(event: DJISDKInitEvent, totalProcess: Int) {
                // registerApp() must not be called before init completes.
                if (event == DJISDKInitEvent.INITIALIZE_COMPLETE) {
                    SDKManager.getInstance().registerApp()
                }
            }

            override fun onRegisterSuccess() {
                isRegistered = true
                lastError = null
                listener?.onRegistered(true, null)
            }

            override fun onRegisterFailure(error: IDJIError) {
                isRegistered = false
                lastError = error.toString()
                listener?.onRegistered(false, error.toString())
            }

            override fun onProductConnect(id: Int) {
                isConnected = true
                productId = id
                // Authority can change the moment there is an aircraft, so
                // the listener must be in place before anything is commanded.
                DroneControl.installStateListener()
                CameraStream.startListening()
                listener?.onProductConnected(true, id)
            }

            override fun onProductDisconnect(id: Int) {
                isConnected = false
                productId = id
                // Aircraft gone — make sure we aren't still streaming stick
                // commands into the void.
                DroneControl.onAircraftLost()
                CameraStream.stopListening()
                listener?.onProductConnected(false, id)
            }

            override fun onProductChanged(id: Int) {
                productId = id
            }

            override fun onDatabaseDownloadProgress(current: Long, total: Long) {
                // Flysafe database download on first run. Nothing to do.
            }
        })
    }

    fun destroy() {
        SDKManager.getInstance().destroy()
        initialised = false
        isRegistered = false
        isConnected = false
    }
}