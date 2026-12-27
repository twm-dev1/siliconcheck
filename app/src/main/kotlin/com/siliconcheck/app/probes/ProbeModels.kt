package com.siliconcheck.app.probes

import org.json.JSONArray
import org.json.JSONObject

enum class ProbeStatus {
    VERIFIED,
    PARTIAL,
    BLOCKED,
    UNAVAILABLE,
    CRASHED,
    RUNNING,
    PENDING,
}

data class MetricItem(
    val label: String,
    val value: String,
)

data class ProbeResult(
    val id: String,
    val title: String,
    val subtitle: String,
    val category: String,
    val status: ProbeStatus,
    val headline: String,
    val detail: String,
    val metrics: List<MetricItem> = emptyList(),
    val durationMs: Long = 0L,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("id", id)
        put("title", title)
        put("subtitle", subtitle)
        put("category", category)
        put("status", status.name)
        put("headline", headline)
        put("detail", detail)
        put("durationMs", durationMs)
        put("metrics", JSONArray().apply {
            metrics.forEach { m ->
                put(JSONObject().put("label", m.label).put("value", m.value))
            }
        })
    }

    companion object {
        fun fromJson(obj: JSONObject): ProbeResult {
            val metricsArr = obj.optJSONArray("metrics") ?: JSONArray()
            val metrics = buildList {
                for (i in 0 until metricsArr.length()) {
                    val m = metricsArr.getJSONObject(i)
                    add(MetricItem(m.optString("label"), m.optString("value")))
                }
            }
            return ProbeResult(
                id = obj.optString("id"),
                title = obj.optString("title"),
                subtitle = obj.optString("subtitle"),
                category = obj.optString("category"),
                status = runCatching { ProbeStatus.valueOf(obj.optString("status")) }.getOrDefault(ProbeStatus.UNAVAILABLE),
                headline = obj.optString("headline"),
                detail = obj.optString("detail"),
                metrics = metrics,
                durationMs = obj.optLong("durationMs", 0L),
            )
        }
    }
}
