package com.siliconcheck.app.ui

import android.app.Application
import android.net.Uri
import android.os.Build
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.siliconcheck.app.probes.AiCoreProbe
import com.siliconcheck.app.probes.InstalledAppsInventory
import com.siliconcheck.app.probes.InstalledAppsProbe
import com.siliconcheck.app.probes.IsolatedProbeRunner
import com.siliconcheck.app.probes.IsolatedProbeService
import com.siliconcheck.app.probes.OpenLlmProbe
import com.siliconcheck.app.probes.PlatformHardwareProbes
import com.siliconcheck.app.probes.ProbeResult
import com.siliconcheck.app.probes.ProbeStatus
import com.siliconcheck.app.probes.TitanSecurityProbe
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

data class LlmDownloadState(
    val isDownloading: Boolean = false,
    val progress: Float = 0f,
    val statusText: String = "",
    val activeModelName: String? = null,
)

data class DashboardState(
    val deviceSummary: String = "${Build.MODEL} (${Build.DEVICE})",
    val osSummary: String = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT}) • Patch ${Build.VERSION.SECURITY_PATCH}",
    val isRunningAll: Boolean = false,
    val llmDownload: LlmDownloadState = LlmDownloadState(),
    val installedApps: InstalledAppsInventory? = null,
    val probes: List<ProbeResult> = initialProbes(),
) {
    val verifiedCount: Int get() = probes.count { it.status == ProbeStatus.VERIFIED }
    val partialCount: Int get() = probes.count { it.status == ProbeStatus.PARTIAL }
    val completedCount: Int get() = probes.count { it.status != ProbeStatus.PENDING && it.status != ProbeStatus.RUNNING }

    fun toReportJson(indentSpaces: Int = 2): String = JSONObject().apply {
        val isoFormat = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        put("app", "SiliconCheck 0.5.0")
        put("generatedAt", isoFormat.format(Date()))
        put("device", Build.MODEL)
        put("codename", Build.DEVICE)
        put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}".trim() else Build.HARDWARE)
        put("android", Build.VERSION.RELEASE)
        put("api", Build.VERSION.SDK_INT)
        put("securityPatch", Build.VERSION.SECURITY_PATCH)
        put("verified", verifiedCount)
        put("total", probes.size)
        put("probes", JSONArray().apply { probes.forEach { put(it.toJson()) } })
        if (installedApps != null) {
            put("installedApps", installedApps.toJson())
        }
    }.let { if (indentSpaces > 0) it.toString(indentSpaces) else it.toString() }

    companion object {
        fun initialProbes(): List<ProbeResult> = listOf(
            ProbeResult("installed_apps", "Installed Apps Audit", "Google Apps & Full Installed Package Inventory", "Installed Software", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("titan_strongbox", "Titan M2 / M3 StrongBox", "Dedicated Hardware Security Coprocessor & Key Attestation", "Security Silicon", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("sandbox_audit", "SELinux Device Node Audit", "Verifying /dev/edgetpu* & /dev/gxp Sandbox Boundaries", "Security Silicon", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("litert_tpu", "Tensor TPU / NPU (LiteRT 2.5)", "Bundled Google Tensor NPU Runtime + Native Diagnostics", "AI Accelerators", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("nnapi_hal", "EdgeTPU Direct (NNAPI HAL)", "Pinned NDK ANeuralNetworks Hardware Execution", "AI Accelerators", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("open_llm", "Open-Weights LLM (LiteRT-LM)", "On-Device LLM via LiteRT-LM 0.21 — Zero AICore / Play Services", "AI Accelerators", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("aicore_genai", "AICore / Gemini Nano", "ML Kit GenAI Prompt API (com.google.android.aicore)", "AI Accelerators", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("vulkan_gpu", "GPU Vulkan Compute", "Native SPIR-V Compute Shader & Extensions", "Compute & Memory Safety", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("cpu_mte", "ARMv9 CPU, SIMD & MTE", "Core Topology, ARM Extensions, MTE Tagging & Native FLOP/s", "Compute & Memory Safety", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("media_engines", "Hardware Media Engines", "BigOcean / MFC AV1, HEVC, VP9 & H.264 Silicon", "Media, ISP & Sensors", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("isp_sensors", "ISP & Sensor Hub (CHRE)", "Camera2 Hardware Pipeline & Always-On Context Hub", "Media, ISP & Sensors", ProbeStatus.PENDING, "Waiting to run…", ""),
        )
    }
}

class SiliconViewModel(application: Application) : AndroidViewModel(application) {
    private val _state = MutableStateFlow(
        DashboardState(
            llmDownload = LlmDownloadState(
                activeModelName = OpenLlmProbe.findActiveModel(application)?.name,
            ),
        ),
    )
    val state: StateFlow<DashboardState> = _state.asStateFlow()

    private var runJob: Job? = null
    private var downloadJob: Job? = null

    init {
        runAllProbes()
    }

    fun runAllProbes() {
        runJob?.cancel()
        runJob = viewModelScope.launch {
            _state.update {
                it.copy(
                    isRunningAll = true,
                    probes = DashboardState.initialProbes(),
                )
            }
            val ids = DashboardState.initialProbes().map { it.id }
            for (id in ids) {
                executeProbeById(id)
            }
            _state.update { it.copy(isRunningAll = false) }
        }
    }

    fun runSingleProbe(id: String) {
        viewModelScope.launch {
            executeProbeById(id)
        }
    }

    fun downloadDefaultLlmModel() {
        if (_state.value.llmDownload.isDownloading) return
        downloadJob?.cancel()
        downloadJob = viewModelScope.launch {
            val ctx = getApplication<Application>()
            val target = File(OpenLlmProbe.modelsDir(ctx), OpenLlmProbe.DEFAULT_MODEL_NAME)
            val tmp = File(OpenLlmProbe.modelsDir(ctx), "${OpenLlmProbe.DEFAULT_MODEL_NAME}.part")
            _state.update {
                it.copy(
                    llmDownload = it.llmDownload.copy(
                        isDownloading = true,
                        progress = 0f,
                        statusText = "Connecting to Hugging Face…",
                    ),
                )
            }

            val err = withContext(Dispatchers.IO) {
                try {
                    val conn = (URL(OpenLlmProbe.DEFAULT_MODEL_URL).openConnection() as HttpURLConnection).apply {
                        instanceFollowRedirects = true
                        connectTimeout = 20_000
                        readTimeout = 30_000
                        setRequestProperty("User-Agent", "SiliconCheck/0.5.0")
                    }
                    conn.connect()
                    if (conn.responseCode !in 200..299) {
                        return@withContext "HTTP ${conn.responseCode}: ${conn.responseMessage}"
                    }
                    val total = conn.contentLengthLong
                    conn.inputStream.use { input ->
                        tmp.outputStream().use { out ->
                            val buf = ByteArray(64 * 1024)
                            var downloaded = 0L
                            var lastUiUpdate = 0L
                            while (true) {
                                val n = input.read(buf)
                                if (n <= 0) break
                                out.write(buf, 0, n)
                                downloaded += n
                                val now = System.currentTimeMillis()
                                if (now - lastUiUpdate > 150L) {
                                    lastUiUpdate = now
                                    val pct = if (total > 0) downloaded.toFloat() / total.toFloat() else 0f
                                    val mbDone = downloaded / 1024.0 / 1024.0
                                    val mbTot = if (total > 0) total / 1024.0 / 1024.0 else 136.2
                                    _state.update {
                                        it.copy(
                                            llmDownload = it.llmDownload.copy(
                                                isDownloading = true,
                                                progress = pct.coerceIn(0f, 1f),
                                                statusText = "Downloading ${"%.1f".format(mbDone)} / ${"%.1f".format(mbTot)} MB…",
                                            ),
                                        )
                                    }
                                }
                            }
                        }
                    }
                    if (target.exists()) target.delete()
                    if (!tmp.renameTo(target)) {
                        tmp.copyTo(target, overwrite = true)
                        tmp.delete()
                    }
                    null
                } catch (e: Throwable) {
                    runCatching { tmp.delete() }
                    "${e.javaClass.simpleName}: ${e.message}"
                }
            }

            if (err == null) {
                _state.update {
                    it.copy(
                        llmDownload = LlmDownloadState(
                            isDownloading = false,
                            progress = 1f,
                            statusText = "Ready: ${target.name}",
                            activeModelName = target.name,
                        ),
                    )
                }
                executeProbeById("open_llm")
            } else {
                _state.update {
                    it.copy(
                        llmDownload = it.llmDownload.copy(
                            isDownloading = false,
                            statusText = "Download failed: $err",
                        ),
                    )
                }
            }
        }
    }

    fun importLocalLlmModel(uri: Uri) {
        if (_state.value.llmDownload.isDownloading) return
        viewModelScope.launch {
            val ctx = getApplication<Application>()
            _state.update {
                it.copy(
                    llmDownload = it.llmDownload.copy(
                        isDownloading = true,
                        progress = 0f,
                        statusText = "Importing local model…",
                    ),
                )
            }
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val fileName = resolveDisplayName(ctx, uri)
                        ?.takeIf { it.endsWith(".litertlm") || it.endsWith(".task") }
                        ?: "imported_model.litertlm"
                    val dest = File(OpenLlmProbe.modelsDir(ctx), fileName)
                    ctx.contentResolver.openInputStream(uri)?.use { inp ->
                        dest.outputStream().use { out -> inp.copyTo(out, 64 * 1024) }
                    } ?: error("Could not open selected file")
                    dest.setLastModified(System.currentTimeMillis())
                    dest.name
                }
            }
            result.onSuccess { name ->
                _state.update {
                    it.copy(
                        llmDownload = LlmDownloadState(
                            isDownloading = false,
                            progress = 1f,
                            statusText = "Imported: $name",
                            activeModelName = name,
                        ),
                    )
                }
                executeProbeById("open_llm")
            }.onFailure { e ->
                _state.update {
                    it.copy(
                        llmDownload = it.llmDownload.copy(
                            isDownloading = false,
                            statusText = "Import failed: ${e.message}",
                        ),
                    )
                }
            }
        }
    }

    fun saveJsonToUri(
        uri: Uri,
        jsonContent: String,
        onResult: (Boolean, String) -> Unit,
    ) {
        viewModelScope.launch {
            val ctx = getApplication<Application>()
            val outcome = withContext(Dispatchers.IO) {
                runCatching {
                    val bytes = jsonContent.toByteArray(Charsets.UTF_8)
                    ctx.contentResolver.openOutputStream(uri, "wt")?.use { out ->
                        out.write(bytes)
                        out.flush()
                    } ?: error("Could not open destination file")
                    val name = resolveDisplayName(ctx, uri) ?: "report.json"
                    val sizeKb = (bytes.size / 1024.0)
                    "Saved $name (${"%.1f".format(sizeKb)} KB)"
                }
            }
            outcome.onSuccess { msg -> onResult(true, msg) }
                .onFailure { e -> onResult(false, "Save failed: ${e.message}") }
        }
    }

    private fun resolveDisplayName(ctx: Application, uri: Uri): String? {
        return runCatching {
            ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()
    }

    private suspend fun executeProbeById(id: String) {
        markRunning(id)
        val ctx = getApplication<Application>()
        val result = withContext(Dispatchers.Default) {
            when (id) {
                "installed_apps" -> {
                    val out = InstalledAppsProbe.run(ctx)
                    _state.update { it.copy(installedApps = out.inventory) }
                    out.probeResult
                }
                "titan_strongbox" -> TitanSecurityProbe.run(ctx)
                "sandbox_audit" -> IsolatedProbeRunner.runIsolated(
                    ctx,
                    IsolatedProbeService.PROBE_SANDBOX,
                    "SELinux Device Node Audit",
                    "Verifying /dev/edgetpu* & /dev/gxp Sandbox Boundaries",
                    "Security Silicon",
                )
                "litert_tpu" -> IsolatedProbeRunner.runIsolated(
                    ctx,
                    IsolatedProbeService.PROBE_LITERT_TPU,
                    "Tensor TPU / NPU (LiteRT 2.5)",
                    "Bundled Google Tensor NPU Runtime + Native Diagnostics",
                    "AI Accelerators",
                    timeoutMs = 60_000L,
                )
                "nnapi_hal" -> IsolatedProbeRunner.runIsolated(
                    ctx,
                    IsolatedProbeService.PROBE_NNAPI,
                    "EdgeTPU Direct (NNAPI HAL)",
                    "Pinned NDK ANeuralNetworks Hardware Execution",
                    "AI Accelerators",
                )
                "open_llm" -> IsolatedProbeRunner.runIsolated(
                    ctx,
                    IsolatedProbeService.PROBE_OPEN_LLM,
                    "Open-Weights LLM (LiteRT-LM)",
                    "On-Device LLM via LiteRT-LM 0.21 — Zero AICore / Play Services",
                    "AI Accelerators",
                    timeoutMs = 120_000L,
                )
                "aicore_genai" -> AiCoreProbe.run(ctx)
                "vulkan_gpu" -> IsolatedProbeRunner.runIsolated(
                    ctx,
                    IsolatedProbeService.PROBE_VULKAN_GPU,
                    "GPU Vulkan Compute",
                    "Native SPIR-V Compute Shader & Extensions",
                    "Compute & Memory Safety",
                )
                "cpu_mte" -> IsolatedProbeRunner.runIsolated(
                    ctx,
                    IsolatedProbeService.PROBE_CPU_MTE,
                    "ARMv9 CPU, SIMD & MTE",
                    "Core Topology, ARM Extensions, MTE Tagging & Native FLOP/s",
                    "Compute & Memory Safety",
                )
                "media_engines" -> PlatformHardwareProbes.runMediaCodecsProbe()
                "isp_sensors" -> PlatformHardwareProbes.runIspAndSensorsProbe(ctx)
                else -> return@withContext null
            }
        } ?: return

        _state.update { st ->
            st.copy(probes = st.probes.map { if (it.id == id) result else it })
        }
    }

    private fun markRunning(id: String) {
        _state.update { st ->
            st.copy(
                probes = st.probes.map {
                    if (it.id == id) it.copy(status = ProbeStatus.RUNNING, headline = "Running hardware verification…") else it
                },
            )
        }
    }
}
