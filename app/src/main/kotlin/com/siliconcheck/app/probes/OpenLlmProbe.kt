package com.siliconcheck.app.probes

import android.content.Context
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.LogSeverity
import java.io.File

object OpenLlmProbe {
    const val DEFAULT_MODEL_NAME = "SmolLM2_135M_Instruct.litertlm"
    const val DEFAULT_MODEL_URL =
        "https://huggingface.co/litert-community/SmolLM2-135M-Instruct/resolve/main/SmolLM2_135M_Instruct.litertlm"
    private const val TEST_PROMPT = "In one short sentence, what does a Tensor Processing Unit (TPU) do?"

    fun modelsDir(context: Context): File = File(context.filesDir, "llm_models").apply { mkdirs() }

    fun findActiveModel(context: Context): File? {
        val dir = modelsDir(context)
        val files = dir.listFiles { f -> f.isFile && (f.name.endsWith(".litertlm") || f.name.endsWith(".task")) && f.length() > 1_000_000L }
            ?.sortedByDescending { it.lastModified() }
        return files?.firstOrNull()
    }

    private data class LlmBackendRun(
        val name: String,
        val success: Boolean,
        val initMs: Long = 0L,
        val inferMs: Long = 0L,
        val approxTokPerSec: Double = 0.0,
        val text: String = "",
        val statsSummary: String = "",
        val error: String? = null,
    )

    fun run(context: Context): ProbeResult {
        val startMs = System.currentTimeMillis()
        val modelFile = findActiveModel(context)

        if (modelFile == null) {
            return ProbeResult(
                id = "open_llm",
                title = "Open-Weights LLM (LiteRT-LM)",
                subtitle = "On-Device LLM via LiteRT-LM 0.21 — Zero AICore / Play Services",
                category = "AI Accelerators",
                status = ProbeStatus.PENDING,
                headline = "No .litertlm model downloaded yet — tap Download SmolLM2 (136 MB) or Pick .litertlm",
                detail = "Runs an open-weights .litertlm model (such as ungated SmolLM2-135M-Instruct, Qwen3-0.6B, or a sideloaded Gemma 3 .litertlm) completely locally on GrapheneOS across GPU, CPU, and NPU backends.",
                metrics = listOf(
                    MetricItem("Runtime", "LiteRT-LM 0.21.0 (bundled)"),
                    MetricItem("Recommended Model", "$DEFAULT_MODEL_NAME (136 MB, ungated)"),
                ),
                durationMs = System.currentTimeMillis() - startMs,
            )
        }

        val metrics = mutableListOf(
            MetricItem("Model File", "${modelFile.name} (${"%.1f".format(modelFile.length() / 1024.0 / 1024.0)} MB)"),
            MetricItem("Runtime", "LiteRT-LM 0.21.0 (zero Play Services)"),
        )

        runCatching { Engine.setNativeMinLogSeverity(LogSeverity.WARNING) }
        val cacheDir = File(context.cacheDir, "litertlm_cache").apply { mkdirs() }.absolutePath
        val nativeDir = context.applicationInfo.nativeLibraryDir

        // Test GPU, CPU, and NPU backends sequentially
        val gpuRun = runBackend("GPU", modelFile.absolutePath, Backend.GPU(), cacheDir)
        val cpuRun = runBackend("CPU", modelFile.absolutePath, Backend.CPU(), cacheDir)

        NativeLogCapture.clearOwnProcessLogs()
        val npuRun = runBackend("NPU", modelFile.absolutePath, Backend.NPU(nativeDir), cacheDir)
        val npuLogs = if (!npuRun.success) NativeLogCapture.readOwnProcessLogs(4) else emptyList()

        for (r in listOf(gpuRun, cpuRun, npuRun)) {
            metrics += MetricItem(
                "LLM ${r.name} Backend",
                if (r.success) {
                    "init ${r.initMs} ms • infer ${r.inferMs} ms (~${"%.1f".format(r.approxTokPerSec)} tok/s)"
                } else {
                    "Unavailable (${r.error?.take(95) ?: "failed"})"
                },
            )
            if (r.statsSummary.isNotEmpty()) {
                metrics += MetricItem("${r.name} ExecutorStats", r.statsSummary)
            }
        }

        val bestRun = listOf(npuRun, gpuRun, cpuRun).firstOrNull { it.success }
        if (bestRun != null && bestRun.text.isNotEmpty()) {
            metrics += MetricItem("Prompt", TEST_PROMPT)
            metrics += MetricItem("Response (${bestRun.name})", bestRun.text.take(220))
        }
        if (npuLogs.isNotEmpty()) {
            npuLogs.takeLast(3).forEachIndexed { idx, line ->
                metrics += MetricItem("LLM NPU Log #${idx + 1}", line.take(160))
            }
        }

        val status = when {
            npuRun.success || gpuRun.success || cpuRun.success -> ProbeStatus.VERIFIED
            else -> ProbeStatus.BLOCKED
        }

        val headline = when {
            npuRun.success -> "On-device LLM verified on NPU (~${"%.1f".format(npuRun.approxTokPerSec)} tok/s)"
            gpuRun.success && cpuRun.success ->
                "On-device LLM verified: GPU ~${"%.1f".format(gpuRun.approxTokPerSec)} tok/s • CPU ~${"%.1f".format(cpuRun.approxTokPerSec)} tok/s"
            gpuRun.success -> "On-device LLM verified on GPU (~${"%.1f".format(gpuRun.approxTokPerSec)} tok/s)"
            cpuRun.success -> "On-device LLM verified on CPU (~${"%.1f".format(cpuRun.approxTokPerSec)} tok/s)"
            else -> "LLM failed on all backends (${gpuRun.error ?: cpuRun.error})"
        }

        return ProbeResult(
            id = "open_llm",
            title = "Open-Weights LLM (LiteRT-LM)",
            subtitle = "On-Device LLM via LiteRT-LM 0.21 — Zero AICore / Play Services",
            category = "AI Accelerators",
            status = status,
            headline = headline,
            detail = "Executed live on-device generative LLM inference completely locally on GrapheneOS without AICore or Google Play Services.",
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    private fun runBackend(
        name: String,
        modelPath: String,
        backend: Backend,
        cacheDir: String,
    ): LlmBackendRun {
        var engine: Engine? = null
        return try {
            val tInit0 = System.currentTimeMillis()
            val config = EngineConfig(
                modelPath = modelPath,
                backend = backend,
                maxNumTokens = 256,
                cacheDir = cacheDir,
            )
            engine = Engine(config)
            engine.initialize()
            val initMs = System.currentTimeMillis() - tInit0

            val tInf0 = System.currentTimeMillis()
            val msg = engine.createConversation(ConversationConfig()).use { conv ->
                conv.sendMessage(TEST_PROMPT)
            }
            val inferMs = (System.currentTimeMillis() - tInf0).coerceAtLeast(1L)

            val text = msg.contents.contents
                .filterIsInstance<Content.Text>()
                .joinToString("") { it.text }
                .trim()
                .ifEmpty { msg.contents.toString().trim() }

            // Estimate token count (~1.3 tokens per whitespace-separated word, or chars/4)
            val estTokens = maxOf(1.0, text.length / 4.0)
            val tokPerSec = estTokens / (inferMs / 1000.0)

            val stats = msg.executorStats?.metrics
                ?.entries
                ?.take(4)
                ?.joinToString(", ") { "${it.key}=${"%.2f".format(it.value)}" }
                .orEmpty()

            LlmBackendRun(
                name = name,
                success = text.isNotEmpty(),
                initMs = initMs,
                inferMs = inferMs,
                approxTokPerSec = tokPerSec,
                text = text,
                statsSummary = stats,
                error = if (text.isEmpty()) "Empty response" else null,
            )
        } catch (e: Throwable) {
            LlmBackendRun(name = name, success = false, error = "${e.javaClass.simpleName}: ${e.message}")
        } finally {
            runCatching { engine?.close() }
        }
    }
}
