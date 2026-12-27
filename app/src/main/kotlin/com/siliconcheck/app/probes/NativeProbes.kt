package com.siliconcheck.app.probes

object NativeProbes {
    init {
        System.loadLibrary("siliconcheck_native")
    }

    external fun nativeProbeCpuAndMte(): String
    external fun nativeProbeSandboxDevices(): String
    external fun nativeProbeNnapi(): String
    external fun nativeProbeVulkanCompute(spirvBytes: ByteArray): String
}
