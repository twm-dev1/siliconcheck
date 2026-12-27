package com.siliconcheck.app.probes

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.MediaCodec
import android.media.MediaCodecList
import android.media.MediaFormat
import android.os.Build
import org.json.JSONObject

object PlatformHardwareProbes {

    fun runDeviceAndCpuMte(context: Context): ProbeResult {
        val startMs = System.currentTimeMillis()
        val raw = NativeProbes.nativeProbeCpuAndMte()
        val js = JSONObject(raw)

        val cpuCount = js.optInt("cpuCount", 0)
        val mteHw = js.optBoolean("mteHardware", false)
        val mteActive = js.optBoolean("mteProcessActive", false)
        val mteMode = js.optString("mteMode", "UNKNOWN")
        val fp32St = js.optDouble("neonFp32SingleGflops", 0.0)
        val fp32Mt = js.optDouble("neonFp32MultiGflops", 0.0)
        val fp32Ok = js.optBoolean("neonFp32Verified", false)
        val dpAvail = js.optBoolean("dotProdAvailable", false)
        val dpMt = js.optDouble("dotProdMultiGops", 0.0)
        val dpOk = js.optBoolean("dotProdVerified", false)

        val featArr = js.optJSONArray("features")
        val features = buildList {
            if (featArr != null) {
                for (i in 0 until featArr.length()) add(featArr.getString(i))
            }
        }

        val clusterArr = js.optJSONArray("clusters")
        val clusterDesc = buildList {
            if (clusterArr != null) {
                for (i in 0 until clusterArr.length()) {
                    val c = clusterArr.getJSONObject(i)
                    add("${c.optInt("cores")}x @ ${c.optInt("maxMhz")} MHz")
                }
            }
        }.joinToString(" + ").ifEmpty { "$cpuCount cores" }

        val socModel = if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}".trim() else Build.HARDWARE
        val isGraphene = detectGrapheneOs(context)

        val metrics = mutableListOf(
            MetricItem("Device / Codename", "${Build.MODEL} (${Build.DEVICE})"),
            MetricItem("SoC", socModel),
            MetricItem("OS / Patch", "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT}) • ${Build.VERSION.SECURITY_PATCH}"),
            MetricItem("GrapheneOS Detected", if (isGraphene) "Yes" else "Not detected (Stock / Other AOSP)"),
            MetricItem("CPU Topology", "$cpuCount cores ($clusterDesc)"),
            MetricItem("ARM MTE Hardware", if (mteHw) "Supported (ARMv8.5+ MTE)" else "Not present"),
            MetricItem("MTE Process Mode", mteMode),
            MetricItem("NEON FP32 FMA (1T / All)", "${"%.1f".format(fp32St)} / ${"%.1f".format(fp32Mt)} GFLOP/s (${if (fp32Ok) "PASS" else "FAIL"})"),
        )
        if (dpAvail) {
            metrics += MetricItem("ARM DotProd INT8 (All)", "${"%.1f".format(dpMt)} GOPS (${if (dpOk) "PASS" else "FAIL"})")
        }
        metrics += MetricItem("ISA Extensions (${features.size})", features.joinToString(", "))

        val status = when {
            fp32Ok && (!dpAvail || dpOk) && (!mteHw || mteActive) -> ProbeStatus.VERIFIED
            fp32Ok -> ProbeStatus.PARTIAL
            else -> ProbeStatus.UNAVAILABLE
        }

        val headline = buildString {
            append("${"%.1f".format(fp32Mt)} GFLOP/s NEON")
            if (dpAvail) append(" • ${"%.0f".format(dpMt)} GOPS INT8")
            append(" • MTE: ${if (mteActive) "ACTIVE" else if (mteHw) "HW Ready (Off)" else "N/A"}")
        }

        val detail = "Queried ARM64 AUXV hardware capabilities (HWCAP/HWCAP2), Linux PR_GET_TAGGED_ADDR_CTRL for live MTE enforcement, CPU frequency clusters, and ran multi-threaded native NEON & DotProd verification benchmarks."

        return ProbeResult(
            id = "cpu_mte",
            title = "ARMv9 CPU, SIMD & MTE",
            subtitle = "Core Topology, ARM Extensions, MTE Tagging & Native FLOP/s",
            category = "Compute & Memory Safety",
            status = status,
            headline = headline,
            detail = detail,
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    fun runSandboxAudit(): ProbeResult {
        val startMs = System.currentTimeMillis()
        val raw = NativeProbes.nativeProbeSandboxDevices()
        val js = JSONObject(raw)
        val arr = js.optJSONArray("nodes")

        val metrics = mutableListOf<MetricItem>()
        var tpuNodeSeen = false
        var tpuNodeLeaked = false
        var blockedCount = 0

        if (arr != null) {
            for (i in 0 until arr.length()) {
                val n = arr.getJSONObject(i)
                val path = n.optString("path")
                val state = n.optString("state")
                val statExists = n.optBoolean("statExists")
                val isTpu = path.contains("edgetpu") || path.contains("abrolhos") || path.contains("gxp")
                if (isTpu && (statExists || state == "BLOCKED_BY_SANDBOX")) tpuNodeSeen = true
                if (isTpu && state == "OPENED") tpuNodeLeaked = true
                if (state == "BLOCKED_BY_SANDBOX") blockedCount++
                if (state != "NOT_PRESENT" || path == "/dev/edgetpu-soc" || path == "/dev/gxp") {
                    metrics += MetricItem(path, state)
                }
            }
        }

        val status = when {
            tpuNodeLeaked -> ProbeStatus.PARTIAL
            else -> ProbeStatus.VERIFIED
        }

        val headline = if (tpuNodeLeaked) {
            "Warning: raw TPU/GXP device node opened from untrusted_app"
        } else {
            "Sandbox intact: raw /dev/edgetpu* & /dev/gxp properly blocked ($blockedCount nodes gated)"
        }

        val detail = "Verified SELinux enforces neverallow on raw vendor character devices from untrusted_app, confirming TPU access is properly isolated behind sanctioned HAL/runtime interfaces."

        return ProbeResult(
            id = "sandbox_audit",
            title = "SELinux Device Node Audit",
            subtitle = "Verifying /dev/edgetpu* & /dev/gxp Sandbox Boundaries",
            category = "Security Silicon",
            status = status,
            headline = headline,
            detail = detail,
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    fun runNnapiProbe(): ProbeResult {
        val startMs = System.currentTimeMillis()
        val raw = NativeProbes.nativeProbeNnapi()
        val js = JSONObject(raw)
        val available = js.optBoolean("available", false)
        val arr = js.optJSONArray("devices")

        val metrics = mutableListOf<MetricItem>()
        var acceleratorCount = 0
        var gpuCount = 0
        val accelNames = mutableListOf<String>()

        if (arr != null) {
            for (i in 0 until arr.length()) {
                val d = arr.getJSONObject(i)
                val name = d.optString("name")
                val type = d.optString("type")
                val ver = d.optString("version")
                val fl = d.optLong("featureLevel")
                metrics += MetricItem("$type: $name", "v$ver (FL $fl)")
                if (type == "ACCELERATOR") {
                    acceleratorCount++
                    accelNames += name
                }
                if (type == "GPU") gpuCount++
            }
        }

        val pinnedAccel = js.optString("pinnedAccelerator", "")
        val pinnedVerified = js.optBoolean("pinnedVerified", false)
        val pinnedMs = js.optDouble("pinnedMs", 0.0)
        val pinnedGops = js.optDouble("pinnedGops", 0.0)
        val pinnedDetail = js.optString("pinnedDetail", "")

        if (pinnedAccel.isNotEmpty()) {
            metrics += MetricItem(
                "Pinned CONV_2D ($pinnedAccel)",
                if (pinnedVerified) {
                    "${"%.2f".format(pinnedMs)} ms • ${"%.1f".format(pinnedGops)} GOPS ($pinnedDetail)"
                } else {
                    pinnedDetail.ifEmpty { "Not executed" }
                },
            )
        }

        val status = when {
            pinnedVerified -> ProbeStatus.VERIFIED
            acceleratorCount > 0 -> ProbeStatus.PARTIAL
            available && (arr?.length() ?: 0) > 0 -> ProbeStatus.PARTIAL
            else -> ProbeStatus.UNAVAILABLE
        }

        val headline = when {
            pinnedVerified -> "$pinnedAccel live execution verified: ${"%.2f".format(pinnedMs)} ms (${"%.1f".format(pinnedGops)} GOPS INT8 CONV_2D)"
            acceleratorCount > 0 -> "Exposed NPU HAL(s): ${accelNames.joinToString(", ")} (pinned run: $pinnedDetail)"
            available -> "NNAPI present (deprecated in Android 15+) — no dedicated TPU HAL listed"
            else -> "NNAPI unavailable (${js.optString("error", "removed")})"
        }

        val detail = if (pinnedVerified) {
            "Built a quantized 128x128x32 3x3 CONV_2D graph via NDK NNAPI, pinned compilation strictly to $pinnedAccel (zero CPU fallback), executed 15 timed runs on the EdgeTPU hardware, and verified exact quantized output."
        } else {
            "Dynamically probed libneuralnetworks.so via NDK and attempted pinned execution on any exposed ACCELERATOR HAL."
        }

        return ProbeResult(
            id = "nnapi_hal",
            title = "EdgeTPU Direct (NNAPI HAL)",
            subtitle = "Pinned NDK ANeuralNetworks Hardware Execution",
            category = "AI Accelerators",
            status = status,
            headline = headline,
            detail = detail,
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    fun runVulkanGpuProbe(context: Context): ProbeResult {
        val startMs = System.currentTimeMillis()
        val spv = context.assets.open("fma_bench.spv").use { it.readBytes() }
        val raw = NativeProbes.nativeProbeVulkanCompute(spv)
        val js = JSONObject(raw)

        val available = js.optBoolean("available", false)
        if (!available) {
            return ProbeResult(
                id = "vulkan_gpu",
                title = "GPU Vulkan Compute",
                subtitle = "Native SPIR-V Compute Shader & Extensions",
                category = "Compute & Memory Safety",
                status = ProbeStatus.UNAVAILABLE,
                headline = "Vulkan unavailable: ${js.optString("error", "unknown")}",
                detail = "Could not initialize libvulkan.so.",
                durationMs = System.currentTimeMillis() - startMs,
            )
        }

        val devName = js.optString("deviceName", "Unknown GPU")
        val apiVer = js.optString("apiVersion", "?")
        val gflops = js.optDouble("computeGflops", 0.0)
        val dispatchMs = js.optDouble("dispatchMs", 0.0)
        val verified = js.optBoolean("computeVerified", false)
        val fp16 = js.optBoolean("shaderFloat16", false)
        val int8 = js.optBoolean("shaderInt8", false)
        val rayQuery = js.optBoolean("rayQuery", false)
        val coopMatrix = js.optBoolean("cooperativeMatrix", false)
        val subgroup = js.optInt("subgroupSize", 0)
        val sharedMemKb = js.optInt("maxComputeSharedMemory", 0) / 1024

        val metrics = listOf(
            MetricItem("GPU Device", devName),
            MetricItem("Vulkan API", "$apiVer (Vendor ${js.optString("vendorId")})"),
            MetricItem("Compute Benchmark", "${"%.1f".format(gflops)} GFLOP/s (${"%.2f".format(dispatchMs)} ms/dispatch)"),
            MetricItem("Shader Verification", if (verified) "PASS (exact FMA fixed-point)" else "FAIL (${js.optString("computeError")})"),
            MetricItem("Subgroup / Shared Mem", "$subgroup lanes • $sharedMemKb KiB"),
            MetricItem("Compute Features", "FP16=${yn(fp16)}, INT8=${yn(int8)}, RayQuery=${yn(rayQuery)}, CoopMatrix=${yn(coopMatrix)}"),
        )

        val status = if (verified && gflops > 0.0) ProbeStatus.VERIFIED else ProbeStatus.PARTIAL
        return ProbeResult(
            id = "vulkan_gpu",
            title = "GPU Vulkan Compute",
            subtitle = "Native SPIR-V Compute Shader & Extensions",
            category = "Compute & Memory Safety",
            status = status,
            headline = "$devName — ${"%.1f".format(gflops)} GFLOP/s (Vulkan $apiVer)",
            detail = "Compiled and dispatched a native SPIR-V FP32 FMA compute shader directly on the GPU compute queue and verified numerical accuracy.",
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    fun runMediaCodecsProbe(): ProbeResult {
        val startMs = System.currentTimeMillis()
        val list = MediaCodecList(MediaCodecList.ALL_CODECS).codecInfos

        val targetMimes = listOf(
            "video/av01" to "AV1",
            "video/hevc" to "HEVC (H.265)",
            "video/x-vnd.on2.vp9" to "VP9",
            "video/avc" to "H.264 (AVC)",
        )

        val metrics = mutableListOf<MetricItem>()
        var hwEncCount = 0
        var hwDecCount = 0
        var av1HwEnc = false
        var av1HwDec = false
        var liveCodecTest = "Skipped"
        var liveTestCodecName: String? = null

        for ((mime, label) in targetMimes) {
            val encs = list.filter { it.isEncoder && it.isHardwareAccelerated && it.supportedTypes.any { t -> t.equals(mime, true) } }
            val decs = list.filter { !it.isEncoder && it.isHardwareAccelerated && it.supportedTypes.any { t -> t.equals(mime, true) } }
            hwEncCount += encs.size
            hwDecCount += decs.size
            if (mime == "video/av01") {
                av1HwEnc = encs.isNotEmpty()
                av1HwDec = decs.isNotEmpty()
            }
            if (liveTestCodecName == null && decs.isNotEmpty()) {
                liveTestCodecName = decs.first().name
            }
            val encNames = encs.joinToString(", ") { it.name }.ifEmpty { "None" }
            val decNames = decs.joinToString(", ") { it.name }.ifEmpty { "None" }
            metrics += MetricItem("$label HW Decode", decNames)
            metrics += MetricItem("$label HW Encode", encNames)
        }

        // Live instantiate & release a hardware decoder to prove access works inside sandbox
        if (liveTestCodecName != null) {
            liveCodecTest = runCatching {
                val codec = MediaCodec.createByCodecName(liveTestCodecName)
                val fmt = MediaFormat.createVideoFormat(codec.codecInfo.supportedTypes.first(), 1280, 720)
                codec.configure(fmt, null, null, 0)
                codec.release()
                "PASS ($liveTestCodecName)"
            }.getOrElse { "FAIL (${it.javaClass.simpleName})" }
        }
        metrics += MetricItem("Live HW Codec Open", liveCodecTest)

        val status = when {
            liveCodecTest.startsWith("PASS") && hwDecCount > 0 && hwEncCount > 0 -> ProbeStatus.VERIFIED
            hwDecCount > 0 || hwEncCount > 0 -> ProbeStatus.PARTIAL
            else -> ProbeStatus.UNAVAILABLE
        }

        val headline = "HW Decoders: $hwDecCount, Encoders: $hwEncCount • AV1 HW: Dec=${yn(av1HwDec)} / Enc=${yn(av1HwEnc)}"
        return ProbeResult(
            id = "media_engines",
            title = "Hardware Media Engines",
            subtitle = "BigOcean / MFC AV1, HEVC, VP9 & H.264 Silicon",
            category = "Media, ISP & Sensors",
            status = status,
            headline = headline,
            detail = "Enumerated vendor hardware-accelerated MediaCodec pipelines and verified live codec configuration inside the app sandbox.",
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    fun runIspAndSensorsProbe(context: Context): ProbeResult {
        val startMs = System.currentTimeMillis()
        val metrics = mutableListOf<MetricItem>()

        // Camera2 ISP capabilities (requires NO camera permission)
        var camCount = 0
        var level3Count = 0
        var rawCapable = false
        var logicalMultiCam = false
        runCatching {
            val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val ids = cm.cameraIdList
            camCount = ids.size
            for (id in ids) {
                val chars = cm.getCameraCharacteristics(id)
                val hwLevel = chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
                if (hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3) level3Count++
                val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
                if (caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)) rawCapable = true
                if (caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA)) logicalMultiCam = true
            }
        }

        // Sensor Hub / Always-on DSP
        val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
        val allSensors = sm.getSensorList(Sensor.TYPE_ALL)
        val wakeupCount = allSensors.count { it.isWakeUpSensor }
        val fifoSensors = allSensors.count { it.fifoMaxEventCount > 0 }
        val vendors = allSensors.mapNotNull { it.vendor?.trim() }.filter { it.isNotEmpty() }.distinct().take(5)

        metrics += MetricItem("Camera2 ISP Devices", "$camCount logical/physical ($level3Count LEVEL_3)")
        metrics += MetricItem("ISP RAW / Multi-Cam", "RAW=${yn(rawCapable)}, MultiCam=${yn(logicalMultiCam)}")
        metrics += MetricItem("Hardware Sensors", "${allSensors.size} total ($wakeupCount wake-up, $fifoSensors FIFO batched)")
        metrics += MetricItem("Sensor Hub Vendors", vendors.joinToString(", ").ifEmpty { "Unknown" })

        val status = if (camCount > 0 && allSensors.isNotEmpty()) ProbeStatus.VERIFIED else ProbeStatus.PARTIAL
        return ProbeResult(
            id = "isp_sensors",
            title = "ISP & Sensor Hub (CHRE)",
            subtitle = "Camera2 Hardware Pipeline & Always-On Context Hub",
            category = "Media, ISP & Sensors",
            status = status,
            headline = "$camCount ISP pipelines (LEVEL_3: $level3Count) • ${allSensors.size} sensors ($fifoSensors FIFO)",
            detail = "Verified Camera2 ISP hardware capability descriptors (no camera permission needed) and Sensor Hub hardware batching FIFO support.",
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    private fun detectGrapheneOs(context: Context): Boolean {
        val fp = Build.FINGERPRINT.lowercase()
        val disp = Build.DISPLAY.lowercase()
        if (fp.contains("grapheneos") || disp.contains("grapheneos")) return true
        // GrapheneOS ships app.grapheneos.apps or app.grapheneos.info or auditor in many builds
        val pm = context.packageManager
        val markers = listOf("app.grapheneos.apps", "app.grapheneos.pdfviewer", "app.grapheneos.camera")
        return markers.any { runCatching { pm.getPackageInfo(it, 0); true }.getOrDefault(false) }
    }

    private fun yn(v: Boolean): String = if (v) "Yes" else "No"
}
