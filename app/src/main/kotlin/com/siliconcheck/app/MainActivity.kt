package com.siliconcheck.app

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Apps
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.CloudDownload
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.DataObject
import androidx.compose.material.icons.outlined.ErrorOutline
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.siliconcheck.app.probes.InstalledAppsInventory
import com.siliconcheck.app.probes.ProbeResult
import com.siliconcheck.app.probes.ProbeStatus
import com.siliconcheck.app.ui.DashboardState
import com.siliconcheck.app.ui.LlmDownloadState
import com.siliconcheck.app.ui.SiliconViewModel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val BgCanvas = Color(0xFF0B1117)
private val CardSurface = Color(0xFF131C26)
private val CardBorder = Color(0xFF223142)
private val AccentEmerald = Color(0xFF10B981)
private val AccentCyan = Color(0xFF38BDF8)
private val AccentAmber = Color(0xFFF59E0B)
private val AccentCoral = Color(0xFFEF4444)
private val AccentSlate = Color(0xFF64748B)
private val TextPrimary = Color(0xFFF1F5F9)
private val TextMuted = Color(0xFF94A3B8)

private val SiliconColors = darkColorScheme(
    primary = AccentEmerald,
    secondary = AccentCyan,
    background = BgCanvas,
    surface = CardSurface,
    onPrimary = Color(0xFF042018),
    onBackground = TextPrimary,
    onSurface = TextPrimary,
)

class MainActivity : ComponentActivity() {
    private val viewModel: SiliconViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            MaterialTheme(colorScheme = SiliconColors) {
                val state by viewModel.state.collectAsStateWithLifecycle()
                val filePicker = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.OpenDocument(),
                ) { uri: Uri? ->
                    if (uri != null) viewModel.importLocalLlmModel(uri)
                }

                var pendingJsonExport by remember { mutableStateOf<String?>(null) }
                val saveJsonLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.CreateDocument("application/json"),
                ) { uri: Uri? ->
                    val payload = pendingJsonExport
                    pendingJsonExport = null
                    if (uri != null && payload != null) {
                        viewModel.saveJsonToUri(uri, payload) { _, message ->
                            Toast.makeText(this@MainActivity, message, Toast.LENGTH_LONG).show()
                        }
                    }
                }

                SiliconCheckScreen(
                    state = state,
                    onRunAll = { viewModel.runAllProbes() },
                    onRunSingle = { viewModel.runSingleProbe(it) },
                    onDownloadDefaultLlm = { viewModel.downloadDefaultLlmModel() },
                    onPickLocalLlm = { filePicker.launch(arrayOf("*/*")) },
                    onSaveJsonFile = { defaultName, jsonPayload ->
                        pendingJsonExport = jsonPayload
                        saveJsonLauncher.launch(defaultName)
                    },
                )
            }
        }
    }
}

@Composable
private fun SiliconCheckScreen(
    state: DashboardState,
    onRunAll: () -> Unit,
    onRunSingle: (String) -> Unit,
    onDownloadDefaultLlm: () -> Unit,
    onPickLocalLlm: () -> Unit,
    onSaveJsonFile: (String, String) -> Unit,
) {
    val context = LocalContext.current
    val categories = remember(state.probes) {
        state.probes.groupBy { it.category }
    }

    Scaffold(
        containerColor = BgCanvas,
    ) { innerPadding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item(key = "hero") {
                HeroSummaryCard(
                    state = state,
                    onRunAll = onRunAll,
                    onSaveJson = {
                        onSaveJsonFile(
                            defaultJsonFilename("siliconcheck"),
                            state.toReportJson(indentSpaces = 2),
                        )
                    },
                    onCopyReport = {
                        copyToClipboardSafe(
                            context = context,
                            label = "SiliconCheck Report",
                            text = state.toReportJson(indentSpaces = 2),
                            compactFallback = { state.toReportJson(indentSpaces = 0) },
                            toastText = "JSON diagnostic report copied",
                        )
                    },
                )
            }

            categories.forEach { (category, list) ->
                item(key = "cat_$category") {
                    Text(
                        text = category.uppercase(),
                        color = AccentCyan,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.4.sp,
                        modifier = Modifier.padding(top = 8.dp, start = 4.dp),
                    )
                }
                items(list, key = { it.id }) { probe ->
                    ProbeCard(
                        probe = probe,
                        llmDownload = if (probe.id == "open_llm") state.llmDownload else null,
                        installedApps = if (probe.id == "installed_apps") state.installedApps else null,
                        onRerun = { onRunSingle(probe.id) },
                        onDownloadDefaultLlm = onDownloadDefaultLlm,
                        onPickLocalLlm = onPickLocalLlm,
                        onCopyAppsMarkdown = {
                            val inv = state.installedApps ?: return@ProbeCard
                            copyToClipboardSafe(
                                context = context,
                                label = "SiliconCheck Installed Apps",
                                text = inv.toGoogleAppsMarkdown(),
                                toastText = "Copied ${inv.totalGoogleCount} Google apps + ${inv.otherUserApps.size} other user apps",
                            )
                        },
                        onCopyAppsJson = {
                            val inv = state.installedApps ?: return@ProbeCard
                            copyToClipboardSafe(
                                context = context,
                                label = "SiliconCheck Installed Apps JSON",
                                text = inv.toJson().toString(2),
                                compactFallback = { inv.toJson().toString() },
                                toastText = "Copied ${inv.allApps.size} installed apps (JSON)",
                            )
                        },
                        onSaveAppsJson = {
                            val inv = state.installedApps ?: return@ProbeCard
                            onSaveJsonFile(
                                defaultJsonFilename("siliconcheck-apps"),
                                inv.toJson().toString(2),
                            )
                        },
                    )
                }
            }

            item { Spacer(Modifier.height(24.dp)) }
        }
    }
}

@Composable
private fun HeroSummaryCard(
    state: DashboardState,
    onRunAll: () -> Unit,
    onSaveJson: () -> Unit,
    onCopyReport: () -> Unit,
) {
    val total = state.probes.size
    val progress = if (total > 0) state.completedCount.toFloat() / total else 0f
    val verdictColor = when {
        state.isRunningAll -> AccentCyan
        state.verifiedCount >= 7 -> AccentEmerald
        state.verifiedCount >= 4 -> AccentAmber
        else -> AccentCoral
    }
    val verdictText = when {
        state.isRunningAll -> "Verifying Pixel hardware suite (${state.completedCount}/$total)…"
        state.verifiedCount >= 7 -> "Hardware Suite Ready (${state.verifiedCount}/$total verified)"
        else -> "${state.verifiedCount}/$total Verified • ${state.partialCount} Partial"
    }

    Surface(
        shape = RoundedCornerShape(18.dp),
        color = CardSurface,
        border = BorderStroke(1.dp, CardBorder),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(modifier = Modifier.padding(18.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier
                        .size(40.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(AccentEmerald.copy(alpha = 0.14f)),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(Icons.Outlined.Memory, contentDescription = null, tint = AccentEmerald)
                }
                Spacer(Modifier.width(12.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "SiliconCheck",
                        color = TextPrimary,
                        fontSize = 20.sp,
                        fontWeight = FontWeight.Bold,
                    )
                    Text(
                        text = state.deviceSummary,
                        color = AccentCyan,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }

            Spacer(Modifier.height(6.dp))
            Text(text = state.osSummary, color = TextMuted, fontSize = 12.sp)

            Spacer(Modifier.height(14.dp))
            Text(
                text = verdictText,
                color = verdictColor,
                fontSize = 15.sp,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(8.dp))
            LinearProgressIndicator(
                progress = { progress },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(CircleShape),
                color = verdictColor,
                trackColor = CardBorder,
            )

            Spacer(Modifier.height(16.dp))
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Button(
                    onClick = onRunAll,
                    enabled = !state.isRunningAll,
                    colors = ButtonDefaults.buttonColors(containerColor = AccentEmerald),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                    modifier = Modifier.weight(1f),
                ) {
                    Icon(Icons.Outlined.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(if (state.isRunningAll) "Running…" else "Run All", maxLines = 1)
                }
                OutlinedButton(
                    onClick = onSaveJson,
                    border = BorderStroke(1.dp, AccentCyan.copy(alpha = 0.6f)),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                    modifier = Modifier.weight(1f),
                ) {
                    Icon(Icons.Outlined.Save, contentDescription = null, tint = AccentCyan, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Save JSON", color = AccentCyan, maxLines = 1)
                }
                OutlinedButton(
                    onClick = onCopyReport,
                    border = BorderStroke(1.dp, CardBorder),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                ) {
                    Icon(Icons.Outlined.ContentCopy, contentDescription = "Copy JSON", tint = TextPrimary, modifier = Modifier.size(18.dp))
                }
            }
        }
    }
}

@Composable
private fun ProbeCard(
    probe: ProbeResult,
    llmDownload: LlmDownloadState?,
    installedApps: InstalledAppsInventory?,
    onRerun: () -> Unit,
    onDownloadDefaultLlm: () -> Unit,
    onPickLocalLlm: () -> Unit,
    onCopyAppsMarkdown: () -> Unit,
    onCopyAppsJson: () -> Unit,
    onSaveAppsJson: () -> Unit,
) {
    var expanded by remember(probe.id) {
        mutableStateOf(
            probe.id == "installed_apps" ||
                probe.id == "titan_strongbox" ||
                probe.id == "litert_tpu" ||
                probe.id == "nnapi_hal" ||
                probe.id == "open_llm",
        )
    }
    val statusColor = when (probe.status) {
        ProbeStatus.VERIFIED -> AccentEmerald
        ProbeStatus.PARTIAL -> AccentAmber
        ProbeStatus.BLOCKED, ProbeStatus.CRASHED -> AccentCoral
        ProbeStatus.RUNNING -> AccentCyan
        ProbeStatus.UNAVAILABLE, ProbeStatus.PENDING -> AccentSlate
    }

    Surface(
        shape = RoundedCornerShape(14.dp),
        color = CardSurface,
        border = BorderStroke(1.dp, if (probe.status == ProbeStatus.CRASHED) AccentCoral.copy(alpha = 0.6f) else CardBorder),
        modifier = Modifier
            .fillMaxWidth()
            .clickable { expanded = !expanded },
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                when (probe.status) {
                    ProbeStatus.RUNNING -> CircularProgressIndicator(
                        modifier = Modifier.size(20.dp),
                        strokeWidth = 2.dp,
                        color = AccentCyan,
                    )
                    ProbeStatus.VERIFIED -> Icon(Icons.Outlined.CheckCircle, null, tint = AccentEmerald, modifier = Modifier.size(20.dp))
                    ProbeStatus.PARTIAL -> Icon(Icons.Outlined.WarningAmber, null, tint = AccentAmber, modifier = Modifier.size(20.dp))
                    else -> Icon(Icons.Outlined.ErrorOutline, null, tint = statusColor, modifier = Modifier.size(20.dp))
                }
                Spacer(Modifier.width(10.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(probe.title, color = TextPrimary, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                    Text(probe.subtitle, color = TextMuted, fontSize = 11.sp)
                }
                StatusBadge(probe.status.name, statusColor)
                IconButton(onClick = onRerun, modifier = Modifier.size(32.dp)) {
                    Icon(Icons.Outlined.Refresh, contentDescription = "Re-run", tint = TextMuted, modifier = Modifier.size(18.dp))
                }
                Icon(
                    imageVector = if (expanded) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore,
                    contentDescription = null,
                    tint = TextMuted,
                    modifier = Modifier.size(18.dp),
                )
            }

            Spacer(Modifier.height(8.dp))
            Text(
                text = probe.headline,
                color = if (probe.status == ProbeStatus.VERIFIED) TextPrimary else statusColor,
                fontSize = 13.sp,
                fontWeight = FontWeight.Medium,
            )

            // Quick copy controls for the Installed Apps Audit card
            if (installedApps != null) {
                Spacer(Modifier.height(10.dp))
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Button(
                        onClick = onCopyAppsMarkdown,
                        colors = ButtonDefaults.buttonColors(containerColor = AccentEmerald, contentColor = Color(0xFF042018)),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(Icons.Outlined.Apps, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Copy Apps List", fontSize = 12.sp, maxLines = 1)
                    }
                    OutlinedButton(
                        onClick = onSaveAppsJson,
                        border = BorderStroke(1.dp, AccentCyan.copy(alpha = 0.6f)),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(Icons.Outlined.Save, contentDescription = null, tint = AccentCyan, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Save JSON", color = AccentCyan, fontSize = 12.sp, maxLines = 1)
                    }
                    OutlinedButton(
                        onClick = onCopyAppsJson,
                        border = BorderStroke(1.dp, CardBorder),
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                    ) {
                        Icon(Icons.Outlined.DataObject, contentDescription = "Copy Apps JSON", tint = TextPrimary, modifier = Modifier.size(16.dp))
                    }
                }
            }

            // Extra interactive controls for the Open-Weights LLM card
            if (llmDownload != null) {
                Spacer(Modifier.height(10.dp))
                if (llmDownload.isDownloading) {
                    Text(llmDownload.statusText, color = AccentCyan, fontSize = 12.sp)
                    Spacer(Modifier.height(6.dp))
                    LinearProgressIndicator(
                        progress = { llmDownload.progress },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(5.dp)
                            .clip(CircleShape),
                        color = AccentCyan,
                        trackColor = CardBorder,
                    )
                } else {
                    if (llmDownload.statusText.isNotEmpty()) {
                        Text(llmDownload.statusText, color = TextMuted, fontSize = 11.sp)
                        Spacer(Modifier.height(6.dp))
                    }
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Button(
                            onClick = onDownloadDefaultLlm,
                            colors = ButtonDefaults.buttonColors(containerColor = AccentCyan, contentColor = Color(0xFF041C2B)),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                            modifier = Modifier.weight(1f),
                        ) {
                            Icon(Icons.Outlined.CloudDownload, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = if (llmDownload.activeModelName != null) "Re-download SmolLM2" else "Download SmolLM2 (136M)",
                                fontSize = 12.sp,
                                maxLines = 1,
                            )
                        }
                        OutlinedButton(
                            onClick = onPickLocalLlm,
                            border = BorderStroke(1.dp, CardBorder),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                        ) {
                            Icon(Icons.Outlined.FolderOpen, contentDescription = null, tint = TextPrimary, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(5.dp))
                            Text("Pick .litertlm", color = TextPrimary, fontSize = 12.sp)
                        }
                    }
                }
            }

            AnimatedVisibility(visible = expanded && (probe.metrics.isNotEmpty() || probe.detail.isNotEmpty())) {
                Column(modifier = Modifier.padding(top = 10.dp)) {
                    if (probe.detail.isNotEmpty()) {
                        Text(probe.detail, color = TextMuted, fontSize = 12.sp, lineHeight = 16.sp)
                        Spacer(Modifier.height(10.dp))
                    }
                    HorizontalDivider(color = CardBorder)
                    Spacer(Modifier.height(8.dp))
                    probe.metrics.forEach { m ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 3.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = m.label,
                                color = TextMuted,
                                fontSize = 12.sp,
                                modifier = Modifier.weight(0.42f),
                            )
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = m.value,
                                color = TextPrimary,
                                fontSize = 12.sp,
                                fontFamily = FontFamily.Monospace,
                                modifier = Modifier.weight(0.58f),
                            )
                        }
                    }
                    if (probe.durationMs > 0) {
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = "Completed in ${probe.durationMs} ms",
                            color = AccentSlate,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun StatusBadge(label: String, color: Color) {
    Surface(
        shape = RoundedCornerShape(6.dp),
        color = color.copy(alpha = 0.16f),
        border = BorderStroke(1.dp, color.copy(alpha = 0.45f)),
    ) {
        Text(
            text = label,
            color = color,
            fontSize = 10.sp,
            fontWeight = FontWeight.Bold,
            letterSpacing = 0.6.sp,
            modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp),
        )
    }
}

private fun copyToClipboardSafe(
    context: Context,
    label: String,
    text: String,
    toastText: String,
    compactFallback: (() -> String)? = null,
) {
    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
    val copied = runCatching {
        cm.setPrimaryClip(ClipData.newPlainText(label, text))
        true
    }.getOrElse {
        if (compactFallback != null) {
            runCatching {
                cm.setPrimaryClip(ClipData.newPlainText(label, compactFallback()))
                true
            }.getOrDefault(false)
        } else {
            false
        }
    }
    val msg = if (copied) toastText else "Failed to copy (payload too large for clipboard)"
    Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
}

private fun defaultJsonFilename(prefix: String): String {
    val stamp = SimpleDateFormat("yyyyMMdd-HHmm", Locale.US).format(Date())
    val dev = (Build.DEVICE ?: "android").lowercase().replace(Regex("[^a-z0-9_-]"), "")
    return "$prefix-$dev-$stamp.json"
}
