package com.dejvid.uavbridge

import android.app.Application
import android.content.Context

/**
 * Application entry point.
 *
 * Two things have to happen here rather than in an Activity.
 *
 * First, MSDK is shipped code-protected: its classes are packed inside the
 * APK and are not loadable until DJI's helper unpacks them and patches the
 * classloader. That must run in attachBaseContext(), before any code so much
 * as references an SDK class — otherwise you get
 *
 *     NoClassDefFoundError: Failed resolution of: Ldji/v5/manager/SDKManager;
 *
 * Second, initialising MSDK here rather than in MainActivity means the bridge
 * comes up with the process, independent of the UI lifecycle. The status
 * screen is a view onto the bridge, not the thing that owns it.
 */
class UavBridgeApplication : Application() {

    override fun attachBaseContext(base: Context?) {
        super.attachBaseContext(base)
        com.cySdkyc.clx.Helper.install(this)
    }

    override fun onCreate() {
        super.onCreate()
        MsdkBridge.init(this)
    }
}
