package com.siliconcheck.app.probes

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

object LiteRtTpuProbe {
    private const val MODEL_ASSET = "mobilenet_v2_1.0_224_quant.tflite"
    private const val INPUT_BYTES = 1 * 224 * 224 * 3 // UINT8 [1, 224, 224, 3]
    private const val OUTPUT_BYTES = 1001             // UINT8 [1, 1001]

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

        val nativeLibDir = File(context.applicationInfo.nativeLibraryDir)
        val hasDispatchSo = File(nativeLibDir, "libLiteRtDispatch_GoogleTensor.so").isFile
        val hasPluginSo = File(nativeLibDir, "libLiteRtCompilerPlugin_google_tensor.so").isFile
        metrics += MetricItem("Tensor NPU Dispatch .so", if (hasDispatchSo) "Bundled & Ready" else "Missing")
        metrics += MetricItem("Tensor Compiler Plugin", if (hasPluginSo) "Bundled & Ready" else "Missing")

        val provider = BuiltinNpuAcceleratorProvider(context)
        val deviceSupported = runCatching { provider.isDeviceSupported() }.getOrDefault(false)
        val libReady = runCatching { provider.isLibraryReady() }.getOrDefault(false)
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

        // Deterministic synthetic input tensor (gradient pattern)
        val inputData = ByteArray(INPUT_BYTES) { idx -> ((idx * 31 + 17) and 0xFF).toByte() }

        val npuRun = if (env != null) {
            runBackend(context, env, Accelerator.NPU, disableFallback = true, inputData = inputData, runs = 10)
        } else {
            BackendRun(false, error = envError ?: "Environment unavailable")
        }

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
            if (npuRun.success) {
                "${"%.2f".format(npuRun.medianMs)} ms (${"%.0f".format(1000.0 / npuRun.medianMs)} FPS, nonCpu=${npuRun.nonCpuFullyAccelerated})"
            } else {
                "Unavailable (${npuRun.error?.take(70) ?: "failed"})"
            },
        )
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

        if (npuRun.success && cpuRun.success && npuRun.medianMs > 0.0) {
            val speedup = cpuRun.medianMs / npuRun.medianMs
            metrics += MetricItem("TPU vs CPU Speedup", "${"%.2f".format(speedup)}x")
            val match = verifyOutputs(npuRun.output, cpuRun.output)
            metrics += MetricItem("Output Match (TPU vs CPU)", match)
        } else if (gpuRun.success && cpuRun.success && gpuRun.medianMs > 0.0) {
            val speedup = cpuRun.medianMs / gpuRun.medianMs
            metrics += MetricItem("GPU vs CPU Speedup", "${"%.2f".format(speedup)}x")
        }

        val npuTrueHardware = npuRun.success && (npuRun.nonCpuFullyAccelerated || npuRun.fullyAccelerated)
        val status = when {
            npuTrueHardware -> ProbeStatus.VERIFIED
            npuRun.success || gpuRun.success -> ProbeStatus.PARTIAL
            cpuRun.success -> ProbeStatus.UNAVAILABLE
            else -> ProbeStatus.BLOCKED
        }

        val headline = when {
            npuTrueHardware && cpuRun.success ->
                "Tensor TPU verified: ${"%.2f".format(npuRun.medianMs)} ms (${"%.1f".format(cpuRun.medianMs / npuRun.medianMs)}x faster than CPU)"
            npuTrueHardware ->
                "Tensor TPU verified: ${"%.2f".format(npuRun.medianMs)} ms (non-CPU fully accelerated)"
            gpuRun.success ->
                "TPU unavailable; LiteRT GPU accelerated (${"%.2f".format(gpuRun.medianMs)} ms)"
            cpuRun.success ->
                "LiteRT CPU only (${"%.2f".format(cpuRun.medianMs)} ms) — Tensor NPU rejected or unsupported"
            else ->
                "LiteRT failed: ${envError ?: npuRun.error ?: "unknown error"}"
        }

        val detail = buildString {
            append("Compiled MobileNetV2 INT8 (224x224) using LiteRT 2.5.0 with bundled Google Tensor NPU runtime (zero Play Services). ")
            if (npuTrueHardware) {
                append("CompiledModel confirmed non-CPU acceleration with auto-fallback disabled.")
            } else if (npuRun.error != null) {
                append("NPU detail: ${npuRun.error}")
            }
        }

        return ProbeResult(
            id = "litert_tpu",
            title = "Tensor TPU / NPU (LiteRT 2.5)",
            subtitle = "Bundled Google Tensor NPU Runtime — Zero Play Services",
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

            // Warmup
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

            val outBuf = ByteBuffer.allocateDirect(OUTPUT_BYTES).order(ByteOrder.nativeOrder())
            outputs[0].read(outBuf)
            outBuf.rewind()
            val outArr = ByteArray(OUTPUT_BYTES)
            outBuf.get(outArr)

            var bestIdx = 0
            var bestVal = -1
            for (i in outArr.indices) {
                val u = outArr[i].toInt() and 0xFF
                if (u > bestVal) {
                    bestVal = u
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
            val d = abs((a[i].toInt() and 0xFF) - (b[i].toInt() and 0xFF))
            if (d > maxDiff) maxDiff = d
        }
        return if (maxDiff <= 6) "PASS (max Δ=$maxDiff/255)" else "Divergent (max Δ=$maxDiff/255)"
    }
}
