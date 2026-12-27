package com.siliconcheck.app.ui

import android.app.Application
import android.os.Build
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.siliconcheck.app.probes.AiCoreProbe
import com.siliconcheck.app.probes.IsolatedProbeRunner
import com.siliconcheck.app.probes.IsolatedProbeService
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

data class DashboardState(
    val deviceSummary: String = "${Build.MODEL} (${Build.DEVICE})",
    val osSummary: String = "Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT}) • Patch ${Build.VERSION.SECURITY_PATCH}",
    val isRunningAll: Boolean = false,
    val probes: List<ProbeResult> = initialProbes(),
) {
    val verifiedCount: Int get() = probes.count { it.status == ProbeStatus.VERIFIED }
    val partialCount: Int get() = probes.count { it.status == ProbeStatus.PARTIAL }
    val completedCount: Int get() = probes.count { it.status != ProbeStatus.PENDING && it.status != ProbeStatus.RUNNING }

    fun toReportJson(): String = JSONObject().apply {
        put("app", "SiliconCheck 0.2.0")
        put("device", Build.MODEL)
        put("codename", Build.DEVICE)
        put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}".trim() else Build.HARDWARE)
        put("android", Build.VERSION.RELEASE)
        put("api", Build.VERSION.SDK_INT)
        put("securityPatch", Build.VERSION.SECURITY_PATCH)
        put("verified", verifiedCount)
        put("total", probes.size)
        put("probes", JSONArray().apply { probes.forEach { put(it.toJson()) } })
    }.toString(2)

    companion object {
        fun initialProbes(): List<ProbeResult> = listOf(
            ProbeResult("titan_strongbox", "Titan M2 / M3 StrongBox", "Dedicated Hardware Security Coprocessor & Key Attestation", "Security Silicon", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("sandbox_audit", "SELinux Device Node Audit", "Verifying /dev/edgetpu* & /dev/gxp Sandbox Boundaries", "Security Silicon", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("litert_tpu", "Tensor TPU / NPU (LiteRT 2.5)", "Bundled Google Tensor NPU Runtime — Zero Play Services", "AI Accelerators", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("aicore_genai", "AICore / Gemini Nano", "ML Kit GenAI Prompt API (com.google.android.aicore)", "AI Accelerators", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("nnapi_hal", "EdgeTPU Direct (NNAPI HAL)", "Pinned NDK ANeuralNetworks Hardware Execution", "AI Accelerators", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("vulkan_gpu", "GPU Vulkan Compute", "Native SPIR-V Compute Shader & Extensions", "Compute & Memory Safety", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("cpu_mte", "ARMv9 CPU, SIMD & MTE", "Core Topology, ARM Extensions, MTE Tagging & Native FLOP/s", "Compute & Memory Safety", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("media_engines", "Hardware Media Engines", "BigOcean / MFC AV1, HEVC, VP9 & H.264 Silicon", "Media, ISP & Sensors", ProbeStatus.PENDING, "Waiting to run…", ""),
            ProbeResult("isp_sensors", "ISP & Sensor Hub (CHRE)", "Camera2 Hardware Pipeline & Always-On Context Hub", "Media, ISP & Sensors", ProbeStatus.PENDING, "Waiting to run…", ""),
        )
    }
}

class SiliconViewModel(application: Application) : AndroidViewModel(application) {
    private val _state = MutableStateFlow(DashboardState())
    val state: StateFlow<DashboardState> = _state.asStateFlow()

    private var runJob: Job? = null

    init {
        runAllProbes()
    }

    fun runAllProbes() {
        runJob?.cancel()
        runJob = viewModelScope.launch {
            _state.update { it.copy(isRunningAll = true, probes = DashboardState.initialProbes()) }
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

    private suspend fun executeProbeById(id: String) {
        markRunning(id)
        val ctx = getApplication<Application>()
        val result = withContext(Dispatchers.Default) {
            when (id) {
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
                    "Bundled Google Tensor NPU Runtime — Zero Play Services",
                    "AI Accelerators",
                    timeoutMs = 60_000L,
                )
                "aicore_genai" -> AiCoreProbe.run(ctx)
                "nnapi_hal" -> IsolatedProbeRunner.runIsolated(
                    ctx,
                    IsolatedProbeService.PROBE_NNAPI,
                    "Legacy NNAPI HAL Discovery",
                    "NDK ANeuralNetworks Device Enumeration",
                    "AI Accelerators",
                )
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
