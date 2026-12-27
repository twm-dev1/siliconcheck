package com.siliconcheck.app.probes

import android.app.Service
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.withTimeout
import org.json.JSONObject
import java.util.concurrent.Executors

/**
 * Runs native vendor-driver probes (LiteRT TPU, Vulkan GPU, NNAPI, CPU/MTE) inside a dedicated
 * `:probe` child process. If a vendor NPU/GPU library triggers an MTE SIGSEGV on GrapheneOS,
 * only the child process dies and the main UI cleanly reports the crash instead of force-closing.
 */
class IsolatedProbeService : Service() {
    private val executor = Executors.newSingleThreadExecutor()

    private val incomingHandler = Handler(Looper.getMainLooper()) { msg ->
        val probeId = msg.data.getString(KEY_PROBE_ID) ?: return@Handler true
        val replyTo = msg.replyTo ?: return@Handler true
        executor.execute {
            val result = try {
                when (probeId) {
                    PROBE_LITERT_TPU -> LiteRtTpuProbe.run(applicationContext)
                    PROBE_OPEN_LLM -> OpenLlmProbe.run(applicationContext)
                    PROBE_VULKAN_GPU -> PlatformHardwareProbes.runVulkanGpuProbe(applicationContext)
                    PROBE_NNAPI -> PlatformHardwareProbes.runNnapiProbe()
                    PROBE_CPU_MTE -> PlatformHardwareProbes.runDeviceAndCpuMte(applicationContext)
                    PROBE_SANDBOX -> PlatformHardwareProbes.runSandboxAudit()
                    else -> ProbeResult(
                        id = probeId,
                        title = probeId,
                        subtitle = "",
                        category = "Unknown",
                        status = ProbeStatus.UNAVAILABLE,
                        headline = "Unknown probe",
                        detail = "",
                    )
                }
            } catch (t: Throwable) {
                ProbeResult(
                    id = probeId,
                    title = probeId,
                    subtitle = "Isolated Native Probe",
                    category = "Hardware",
                    status = ProbeStatus.CRASHED,
                    headline = "Probe exception: ${t.javaClass.simpleName}",
                    detail = t.message ?: "Unhandled exception in isolated probe process",
                )
            }

            val reply = Message.obtain(null, MSG_RESULT).apply {
                data = Bundle().apply {
                    putString(KEY_RESULT_JSON, result.toJson().toString())
                }
            }
            runCatching { replyTo.send(reply) }
        }
        true
    }

    private val messenger = Messenger(incomingHandler)

    override fun onBind(intent: Intent?): IBinder = messenger.binder

    override fun onDestroy() {
        executor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        const val MSG_RUN_PROBE = 1
        const val MSG_RESULT = 2
        const val KEY_PROBE_ID = "probe_id"
        const val KEY_RESULT_JSON = "result_json"

        const val PROBE_LITERT_TPU = "litert_tpu"
        const val PROBE_OPEN_LLM = "open_llm"
        const val PROBE_VULKAN_GPU = "vulkan_gpu"
        const val PROBE_NNAPI = "nnapi_hal"
        const val PROBE_CPU_MTE = "cpu_mte"
        const val PROBE_SANDBOX = "sandbox_audit"
    }
}

object IsolatedProbeRunner {
    suspend fun runIsolated(
        context: Context,
        probeId: String,
        title: String,
        subtitle: String,
        category: String,
        timeoutMs: Long = 45_000L,
    ): ProbeResult {
        val startMs = System.currentTimeMillis()
        val deferred = CompletableDeferred<ProbeResult>()

        val replyMessenger = Messenger(Handler(Looper.getMainLooper()) { msg ->
            if (msg.what == IsolatedProbeService.MSG_RESULT) {
                val jsonStr = msg.data.getString(IsolatedProbeService.KEY_RESULT_JSON)
                if (jsonStr != null) {
                    runCatching { ProbeResult.fromJson(JSONObject(jsonStr)) }
                        .onSuccess { deferred.complete(it) }
                        .onFailure {
                            deferred.complete(
                                ProbeResult(
                                    id = probeId,
                                    title = title,
                                    subtitle = subtitle,
                                    category = category,
                                    status = ProbeStatus.CRASHED,
                                    headline = "Failed to decode probe output",
                                    detail = it.message.orEmpty(),
                                    durationMs = System.currentTimeMillis() - startMs,
                                ),
                            )
                        }
                }
            }
            true
        })

        val connection = object : ServiceConnection {
            override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
                val remote = Messenger(service)
                val msg = Message.obtain(null, IsolatedProbeService.MSG_RUN_PROBE).apply {
                    replyTo = replyMessenger
                    data = Bundle().apply {
                        putString(IsolatedProbeService.KEY_PROBE_ID, probeId)
                    }
                }
                runCatching { remote.send(msg) }.onFailure {
                    deferred.complete(
                        ProbeResult(
                            id = probeId,
                            title = title,
                            subtitle = subtitle,
                            category = category,
                            status = ProbeStatus.CRASHED,
                            headline = "Failed to dispatch probe to isolated process",
                            detail = it.message.orEmpty(),
                            durationMs = System.currentTimeMillis() - startMs,
                        ),
                    )
                }
            }

            override fun onServiceDisconnected(name: ComponentName?) {
                if (!deferred.isCompleted) {
                    deferred.complete(
                        ProbeResult(
                            id = probeId,
                            title = title,
                            subtitle = subtitle,
                            category = category,
                            status = ProbeStatus.CRASHED,
                            headline = "Isolated native driver process crashed (possible MTE/SEGV)",
                            detail = "The vendor native library crashed inside the isolated :probe process (main app stayed alive). On GrapheneOS with Pixel 10/11 MTE enabled, toggling 'Exploit protection compatibility mode' for SiliconCheck lets you test whether the vendor driver has a memory-tagging bug.",
                            metrics = listOf(
                                MetricItem("Crash Isolation", "Contained in :probe child process"),
                                MetricItem("Likely Cause", "Vendor driver SIGSEGV / ARM MTE fault"),
                            ),
                            durationMs = System.currentTimeMillis() - startMs,
                        ),
                    )
                }
            }
        }

        val intent = Intent(context, IsolatedProbeService::class.java)
        val bound = context.bindService(intent, connection, Context.BIND_AUTO_CREATE)
        if (!bound) {
            return ProbeResult(
                id = probeId,
                title = title,
                subtitle = subtitle,
                category = category,
                status = ProbeStatus.CRASHED,
                headline = "Could not bind isolated probe service",
                detail = "bindService returned false.",
                durationMs = System.currentTimeMillis() - startMs,
            )
        }

        return try {
            withTimeout(timeoutMs) { deferred.await() }
        } catch (e: Throwable) {
            ProbeResult(
                id = probeId,
                title = title,
                subtitle = subtitle,
                category = category,
                status = ProbeStatus.CRASHED,
                headline = "Probe timed out or failed (${e.javaClass.simpleName})",
                detail = e.message ?: "Timed out after ${timeoutMs / 1000}s",
                durationMs = System.currentTimeMillis() - startMs,
            )
        } finally {
            runCatching { context.unbindService(connection) }
        }
    }
}
