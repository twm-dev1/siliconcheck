package com.siliconcheck.app.probes

import android.content.Context
import android.os.Process
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

object NativeLogCapture {
    /** Reads recent logcat entries for THIS process PID only (zero special permissions needed). */
    fun readOwnProcessLogs(maxLines: Int = 25): List<String> {
        return runCatching {
            val pid = Process.myPid()
            val proc = ProcessBuilder("logcat", "-d", "-v", "tag", "--pid=$pid")
                .redirectErrorStream(true)
                .start()
            val text = proc.inputStream.bufferedReader().use { it.readText() }
            proc.waitFor()
            text.lineSequence()
                .map { it.trim() }
                .filter { line ->
                    line.isNotEmpty() &&
                        !line.startsWith("--------- beginning") &&
                        (line.contains("litert", true) ||
                            line.contains("tensor", true) ||
                            line.contains("edgetpu", true) ||
                            line.contains("southbound", true) ||
                            line.contains("compiler", true) ||
                            line.contains("dispatch", true) ||
                            line.contains("npu", true) ||
                            line.contains("tflite", true) ||
                            line.startsWith("E/") ||
                            line.startsWith("W/"))
                }
                .toList()
                .takeLast(maxLines)
        }.getOrDefault(emptyList())
    }

    fun clearOwnProcessLogs() {
        runCatching {
            ProcessBuilder("logcat", "-c").start().waitFor()
        }
    }
}

object LiteRtTpuProbe {
    private const val MODEL_ASSET = "mobilenet_v2_int8.tflite"
    private const val INPUT_BYTES = 1 * 224 * 224 * 3 // Signed INT8 [1, 224, 224, 3]

    private data class BackendRun(
        val success: Boolean,
        val medianMs: Double = 0.0,
        val nativeLastMs: Double = 0.0,
        val fullyAccelerated: Boolean = false,
        val nonCpuFullyAccelerated: Boolean = false,
        val top1Idx: Int = -1,
        val output: ByteArray? = null,
        val error: String? = null,
    )

    fun run(context: Context): ProbeResult {
        val startMs = System.currentTimeMillis()
        val metrics = mutableListOf<MetricItem>()

        NativeLogCapture.clearOwnProcessLogs()

        val nativeLibDir = File(context.applicationInfo.nativeLibraryDir)
        val hasDispatchSo = File(nativeLibDir, "libLiteRtDispatch_GoogleTensor.so").isFile
        val hasPluginSo = File(nativeLibDir, "libLiteRtCompilerPlugin_google_tensor.so").isFile
        metrics += MetricItem("Tensor NPU Dispatch .so", if (hasDispatchSo) "Bundled & Ready" else "Missing")
        metrics += MetricItem("Tensor Compiler Plugin", if (hasPluginSo) "Bundled & Ready" else "Missing")

        val provider = BuiltinNpuAcceleratorProvider(context)
        val deviceSupported = runCatching { provider.isDeviceSupported() }.getOrDefault(false)
        metrics += MetricItem("LiteRT NPU Device Support", if (deviceSupported) "Yes" else "No / Unlisted")

        var env: Environment? = null
        var availableAccels = emptySet<Accelerator>()
        var envError: String? = null

        try {
            env = Environment.create(
                context,
                provider,
                mapOf(
                    Environment.Option.DispatchLibraryDir to nativeLibDir.absolutePath,
                    Environment.Option.CompilerPluginLibraryDir to nativeLibDir.absolutePath,
                ),
            )
            availableAccels = env.getAvailableAccelerators()
            metrics += MetricItem("Available Accelerators", availableAccels.joinToString(", ") { it.name })
        } catch (e: Throwable) {
            envError = "${e.javaClass.simpleName}: ${e.message}"
            metrics += MetricItem("LiteRT Env Init", "Error: ${e.message?.take(80)}")
        }

        val inputData = ByteArray(INPUT_BYTES) { idx -> ((idx * 31 + 17) and 0xFF).toByte() }

        // 1. Strict NPU (no CPU fallback)
        val npuStrict = if (env != null) {
            runBackend(context, env, Accelerator.NPU, disableFallback = true, inputData = inputData, runs = 10)
        } else {
            BackendRun(false, error = envError ?: "Environment unavailable")
        }

        val npuLogsAfterStrict = NativeLogCapture.readOwnProcessLogs(12)

        // 2. NPU with fallback allowed (diagnostic: checks partial delegation vs total compiler failure)
        val npuFallback = if (env != null && !npuStrict.success) {
            runBackend(context, env, Accelerator.NPU, disableFallback = false, inputData = inputData, runs = 5)
        } else {
            null
        }

        // 3. GPU & CPU baselines
        val gpuRun = if (env != null) {
            runBackend(context, env, Accelerator.GPU, disableFallback = true, inputData = inputData, runs = 10)
        } else {
            BackendRun(false, error = envError ?: "Environment unavailable")
        }

        val cpuRun = if (env != null) {
            runBackend(context, env, Accelerator.CPU, disableFallback = false, inputData = inputData, runs = 5)
        } else {
            BackendRun(false, error = envError ?: "Environment unavailable")
        }

        runCatching { env?.close() }

        metrics += MetricItem(
            "TPU / NPU (Strict)",
            if (npuStrict.success) {
                "${"%.2f".format(npuStrict.medianMs)} ms (${"%.0f".format(1000.0 / npuStrict.medianMs)} FPS, nonCpu=${npuStrict.nonCpuFullyAccelerated})"
            } else {
                "Failed (${npuStrict.error?.take(90) ?: "unknown"})"
            },
        )
        if (npuFallback != null) {
            metrics += MetricItem(
                "TPU / NPU (Fallback Mode)",
                if (npuFallback.success) {
                    "${"%.2f".format(npuFallback.medianMs)} ms (full=${npuFallback.fullyAccelerated}, nonCpu=${npuFallback.nonCpuFullyAccelerated})"
                } else {
                    "Failed (${npuFallback.error?.take(90) ?: "unknown"})"
                },
            )
        }
        metrics += MetricItem(
            "GPU Delegate (Strict)",
            if (gpuRun.success) {
                "${"%.2f".format(gpuRun.medianMs)} ms (${"%.0f".format(1000.0 / gpuRun.medianMs)} FPS)"
            } else {
                "Unavailable (${gpuRun.error?.take(70) ?: "failed"})"
            },
        )
        metrics += MetricItem(
            "CPU Baseline",
            if (cpuRun.success) {
                "${"%.2f".format(cpuRun.medianMs)} ms (${"%.0f".format(1000.0 / cpuRun.medianMs)} FPS)"
            } else {
                "Failed (${cpuRun.error?.take(70) ?: "error"})"
            },
        )

        if (npuStrict.success && cpuRun.success && npuStrict.medianMs > 0.0) {
            val speedup = cpuRun.medianMs / npuStrict.medianMs
            metrics += MetricItem("TPU vs CPU Speedup", "${"%.2f".format(speedup)}x")
            metrics += MetricItem("Output Match (TPU vs CPU)", verifyOutputs(npuStrict.output, cpuRun.output))
        }

        // Attach captured native compiler / SouthBound diagnostic log lines!
        if (!npuStrict.success && npuLogsAfterStrict.isNotEmpty()) {
            npuLogsAfterStrict.takeLast(6).forEachIndexed { idx, line ->
                metrics += MetricItem("NPU Native Log #${idx + 1}", line.take(180))
            }
        }

        val npuTrueHardware = npuStrict.success && (npuStrict.nonCpuFullyAccelerated || npuStrict.fullyAccelerated)
        val status = when {
            npuTrueHardware -> ProbeStatus.VERIFIED
            npuStrict.success || (npuFallback?.success == true && npuFallback.nonCpuFullyAccelerated) || gpuRun.success -> ProbeStatus.PARTIAL
            cpuRun.success -> ProbeStatus.UNAVAILABLE
            else -> ProbeStatus.BLOCKED
        }

        val headline = when {
            npuTrueHardware && cpuRun.success ->
                "Tensor TPU verified: ${"%.2f".format(npuStrict.medianMs)} ms (${"%.1f".format(cpuRun.medianMs / npuStrict.medianMs)}x faster than CPU)"
            npuTrueHardware ->
                "Tensor TPU verified: ${"%.2f".format(npuStrict.medianMs)} ms (non-CPU fully accelerated)"
            gpuRun.success ->
                "NPU compile failed (see native logs below); GPU=${"%.2f".format(gpuRun.medianMs)} ms, CPU=${"%.2f".format(cpuRun.medianMs)} ms"
            cpuRun.success ->
                "LiteRT CPU only (${"%.2f".format(cpuRun.medianMs)} ms) — see NPU native logs"
            else ->
                "LiteRT failed: ${envError ?: npuStrict.error ?: "unknown error"}"
        }

        val detail = buildString {
            append("Compiled MobileNetV2 signed INT8 (224x224) using LiteRT 2.5.0 with bundled Google Tensor NPU runtime. ")
            if (npuTrueHardware) {
                append("CompiledModel confirmed non-CPU acceleration with auto-fallback disabled.")
            } else {
                append("Captured native compiler/dispatch logcat lines from the isolated :probe process to pinpoint the exact Tensor NPU compilation failure.")
            }
        }

        return ProbeResult(
            id = "litert_tpu",
            title = "Tensor TPU / NPU (LiteRT 2.5)",
            subtitle = "Bundled Google Tensor NPU Runtime + Native Diagnostics",
            category = "AI Accelerators",
            status = status,
            headline = headline,
            detail = detail,
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    private fun runBackend(
        context: Context,
        env: Environment,
        accelerator: Accelerator,
        disableFallback: Boolean,
        inputData: ByteArray,
        runs: Int,
    ): BackendRun {
        var model: CompiledModel? = null
        return try {
            val opts = CompiledModel.Options(accelerator).apply {
                if (disableFallback) disableAutoFallbackToCpu()
            }
            model = CompiledModel.create(context.assets, MODEL_ASSET, opts, env)
            val inputs = model.createInputBuffers(0)
            val outputs = model.createOutputBuffers(0)

            val inBuf = ByteBuffer.allocateDirect(inputData.size).order(ByteOrder.nativeOrder())
            inBuf.put(inputData)
            inBuf.rewind()
            inputs[0].write(inBuf)

            model.run(inputs, outputs, 0)

            val timesMs = DoubleArray(runs)
            for (i in 0 until runs) {
                val t0 = System.nanoTime()
                model.run(inputs, outputs, 0)
                val t1 = System.nanoTime()
                timesMs[i] = (t1 - t0) / 1_000_000.0
            }
            timesMs.sort()
            val median = timesMs[runs / 2]
            val nativeNs = runCatching { model.lastNativeInferenceDurationNanoseconds }.getOrDefault(0L)

            val outArr = outputs[0].readInt8()
            var bestIdx = 0
            var bestVal = Int.MIN_VALUE
            for (i in outArr.indices) {
                val s = outArr[i].toInt()
                if (s > bestVal) {
                    bestVal = s
                    bestIdx = i
                }
            }

            val full = runCatching { model.isFullyAccelerated() }.getOrDefault(false)
            val nonCpu = runCatching { model.isNonCpuFullyAccelerated() }.getOrDefault(false)

            inputs.forEach { runCatching { it.close() } }
            outputs.forEach { runCatching { it.close() } }

            BackendRun(
                success = true,
                medianMs = median,
                nativeLastMs = nativeNs / 1_000_000.0,
                fullyAccelerated = full,
                nonCpuFullyAccelerated = nonCpu,
                top1Idx = bestIdx,
                output = outArr,
            )
        } catch (e: Throwable) {
            BackendRun(success = false, error = "${e.javaClass.simpleName}: ${e.message}")
        } finally {
            runCatching { model?.close() }
        }
    }

    private fun verifyOutputs(a: ByteArray?, b: ByteArray?): String {
        if (a == null || b == null || a.size != b.size) return "N/A"
        var maxDiff = 0
        for (i in a.indices) {
            val d = abs(a[i].toInt() - b[i].toInt())
            if (d > maxDiff) maxDiff = d
        }
        return if (maxDiff <= 6) "PASS (max Δ=$maxDiff/255)" else "Divergent (max Δ=$maxDiff/255)"
    }
}
