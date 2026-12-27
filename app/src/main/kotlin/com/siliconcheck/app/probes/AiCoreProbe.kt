package com.siliconcheck.app.probes

import android.content.Context
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.prompt.Generation
import kotlinx.coroutines.withTimeout

object AiCoreProbe {
    suspend fun run(context: Context): ProbeResult {
        val startMs = System.currentTimeMillis()
        val pm = context.packageManager
        val metrics = mutableListOf<MetricItem>()

        val aicoreInfo = inspectPackage(pm, "com.google.android.aicore")
        val pcsInfo = inspectPackage(pm, "com.google.android.as.oss")
        val gmsInfo = inspectPackage(pm, "com.google.android.gms")

        metrics += MetricItem("AICore Package", aicoreInfo)
        metrics += MetricItem("Private Compute Services", pcsInfo)
        metrics += MetricItem("Google Play Services", gmsInfo)

        var featureStatus = -1
        var statusLabel = "ERROR"
        var baseModelName: String? = null
        var tokenLimit: Int? = null
        var thinkingAvailable: Boolean? = null
        var inferenceText: String? = null
        var inferenceMs: Long? = null
        var errorDetail: String? = null

        val client = runCatching {
            // Ensure MlKitContext is initialized even under aggressive R8 / process setups
            runCatching {
                val clazz = Class.forName("com.google.mlkit.common.sdkinternal.MlKitContext")
                val initMethod = clazz.getMethod("initializeIfNeeded", Context::class.java)
                initMethod.invoke(null, context.applicationContext)
            }
            Generation.getClient()
        }.getOrElse { e ->
            val topFrame = e.stackTrace.firstOrNull()?.let { " @ ${it.className.substringAfterLast('.')}.${it.methodName}:${it.lineNumber}" }.orEmpty()
            errorDetail = "Client init failed: ${e.javaClass.simpleName}: ${e.message}$topFrame"
            metrics += MetricItem("Init Error", errorDetail.take(120))
            null
        }

        if (client != null) {
            try {
                featureStatus = withTimeout(10_000L) { client.checkStatus() }
                statusLabel = when (featureStatus) {
                    FeatureStatus.AVAILABLE -> "AVAILABLE (Ready)"
                    FeatureStatus.DOWNLOADABLE -> "DOWNLOADABLE (Weights Not Downloaded)"
                    FeatureStatus.DOWNLOADING -> "DOWNLOADING"
                    FeatureStatus.UNAVAILABLE -> "UNAVAILABLE"
                    else -> "CODE_$featureStatus"
                }
                metrics += MetricItem("ML Kit GenAI Status", statusLabel)

                runCatching { withTimeout(5_000L) { client.getBaseModelName() } }
                    .getOrNull()
                    ?.takeIf { it.isNotBlank() }
                    ?.let {
                        baseModelName = it
                        metrics += MetricItem("Gemini Nano Model", it)
                    }

                runCatching { withTimeout(5_000L) { client.getTokenLimit() } }
                    .getOrNull()
                    ?.let {
                        tokenLimit = it
                        metrics += MetricItem("Token Limit", it.toString())
                    }

                runCatching { withTimeout(5_000L) { client.getAvailableFeatures() } }
                    .getOrNull()
                    ?.takeIf { it.isNotEmpty() }
                    ?.let { feats ->
                        metrics += MetricItem("GenAI Features", feats.joinToString(", "))
                    }

                if (featureStatus == FeatureStatus.AVAILABLE) {
                    val t0 = System.currentTimeMillis()
                    val resp = withTimeout(25_000L) {
                        client.generateContent("Reply with only the single word: VERIFIED")
                    }
                    inferenceMs = System.currentTimeMillis() - t0
                    inferenceText = resp.candidates.firstOrNull()?.text?.trim().orEmpty()
                    metrics += MetricItem("Live Inference", "${inferenceMs} ms -> \"${inferenceText.take(40)}\"")
                }
            } catch (e: Throwable) {
                errorDetail = "${e.javaClass.simpleName}: ${e.message}"
                metrics += MetricItem("AICore Error", errorDetail.take(100))
            } finally {
                runCatching { client.close() }
            }
        }

        val status = when {
            featureStatus == FeatureStatus.AVAILABLE && !inferenceText.isNullOrBlank() -> ProbeStatus.VERIFIED
            featureStatus == FeatureStatus.DOWNLOADABLE || featureStatus == FeatureStatus.DOWNLOADING -> ProbeStatus.PARTIAL
            aicoreInfo.startsWith("Installed") -> ProbeStatus.BLOCKED
            else -> ProbeStatus.UNAVAILABLE
        }

        val headline = when (status) {
            ProbeStatus.VERIFIED ->
                "AICore live (${baseModelName ?: "Gemini Nano"}): responded in ${inferenceMs} ms"
            ProbeStatus.PARTIAL ->
                "AICore reachable ($statusLabel) — model weights not yet provisioned"
            ProbeStatus.BLOCKED ->
                "AICore installed but $statusLabel${errorDetail?.let { " ($it)" } ?: ""}"
            else ->
                "AICore not installed or unavailable ($statusLabel)"
        }

        val detail = when (status) {
            ProbeStatus.VERIFIED ->
                "ML Kit GenAI successfully connected to com.google.android.aicore and executed an on-device Gemini Nano prompt."
            else ->
                "On GrapheneOS, AICore typically requires Sandboxed Google Play, com.google.android.aicore, and privileged model provisioning that Google servers often block outside stock Pixel OS. Use the LiteRT TPU probe above for Play-Services-free TPU verification."
        }

        return ProbeResult(
            id = "aicore_genai",
            title = "AICore / Gemini Nano",
            subtitle = "ML Kit GenAI Prompt API (com.google.android.aicore)",
            category = "AI Accelerators",
            status = status,
            headline = headline,
            detail = detail,
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    private fun inspectPackage(pm: PackageManager, pkg: String): String {
        return runCatching {
            val pi = pm.getPackageInfo(pkg, 0)
            val isSys = ((pi.applicationInfo?.flags ?: 0) and ApplicationInfo.FLAG_SYSTEM) != 0
            "Installed v${pi.versionName ?: "?"} (${if (isSys) "system" else "sandboxed/user"})"
        }.getOrElse { "Not installed" }
    }
}
