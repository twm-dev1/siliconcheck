package com.siliconcheck.app.probes

import android.content.Context
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageInfo
import android.content.pm.PackageManager
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.security.cert.CertificateFactory
import java.security.cert.X509Certificate
import javax.security.auth.x500.X500Principal

data class InstalledAppInfo(
    val packageName: String,
    val label: String,
    val versionName: String,
    val versionCode: Long,
    val isSystem: Boolean,
    val isUpdatedSystem: Boolean,
    val enabled: Boolean,
    val hasLauncher: Boolean,
    val installer: String?,
    val isGoogle: Boolean,
    val googleReason: String?,
    val signerOrg: String?,
) {
    val isUserFacingGoogle: Boolean
        get() = isGoogle && (!isSystem || isUpdatedSystem || hasLauncher)

    fun toJson(compact: Boolean = false): JSONObject = JSONObject().apply {
        put("packageName", packageName)
        put("label", label)
        put("versionName", versionName)
        if (!compact) {
            put("versionCode", versionCode)
            put("isSystem", isSystem)
            put("isUpdatedSystem", isUpdatedSystem)
            put("enabled", enabled)
            put("hasLauncher", hasLauncher)
            if (installer != null) put("installer", installer)
            put("isGoogle", isGoogle)
            if (googleReason != null) put("googleReason", googleReason)
            if (signerOrg != null) put("signerOrg", signerOrg)
        } else {
            put("enabled", enabled)
            if (hasLauncher) put("hasLauncher", true)
        }
    }
}

data class InstalledAppsInventory(
    val allApps: List<InstalledAppInfo>,
) {
    val googleUserApps: List<InstalledAppInfo> = allApps
        .filter { it.isUserFacingGoogle }
        .sortedWith(compareBy(String.CASE_INSENSITIVE_ORDER) { it.label })

    val googleSystemPackages: List<InstalledAppInfo> = allApps
        .filter { it.isGoogle && !it.isUserFacingGoogle }
        .sortedBy { it.packageName }

    val otherUserApps: List<InstalledAppInfo> = allApps
        .filter { !it.isGoogle && (!it.isSystem || it.isUpdatedSystem || it.hasLauncher) }
        .sortedWith(compareBy(String.CASE_INSENSITIVE_ORDER) { it.label })

    val otherSystemPackages: List<InstalledAppInfo> = allApps
        .filter { !it.isGoogle && it.isSystem && !it.isUpdatedSystem && !it.hasLauncher }
        .sortedBy { it.packageName }

    val totalGoogleCount: Int
        get() = googleUserApps.size + googleSystemPackages.size

    fun toJson(): JSONObject = JSONObject().apply {
        put("totalPackages", allApps.size)
        put("googleUserAppsCount", googleUserApps.size)
        put("googleSystemPackagesCount", googleSystemPackages.size)
        put("otherUserAppsCount", otherUserApps.size)
        put("otherSystemPackagesCount", otherSystemPackages.size)
        put("googleUserApps", JSONArray().apply { googleUserApps.forEach { put(it.toJson()) } })
        put("googleSystemPackages", JSONArray().apply { googleSystemPackages.forEach { put(it.toJson()) } })
        put("otherUserApps", JSONArray().apply { otherUserApps.forEach { put(it.toJson()) } })
        put("otherSystemPackages", JSONArray().apply { otherSystemPackages.forEach { put(it.toJson(compact = true)) } })
    }

    fun toGoogleAppsMarkdown(
        deviceLabel: String = "${Build.MODEL ?: "Android"} / Android ${Build.VERSION.RELEASE ?: "?"}",
    ): String = buildString {
        appendLine("# Installed Apps Audit ($deviceLabel)")
        appendLine("Total packages scanned: ${allApps.size} | Google user/launchable: ${googleUserApps.size} | Google system/background: ${googleSystemPackages.size} | Other user apps: ${otherUserApps.size}")
        appendLine()
        appendLine("## Google Apps (User-Installed / Launchable) [${googleUserApps.size}]")
        if (googleUserApps.isEmpty()) {
            appendLine("- None detected")
        } else {
            googleUserApps.forEach { app ->
                appendLine("- **${app.label}** (`${app.packageName}`) — v${app.versionName}${formatTags(app)}")
            }
        }
        if (googleSystemPackages.isNotEmpty()) {
            appendLine()
            appendLine("## Google System / Background Packages [${googleSystemPackages.size}]")
            googleSystemPackages.forEach { app ->
                appendLine("- **${app.label}** (`${app.packageName}`) — v${app.versionName}${formatTags(app)}")
            }
        }
        appendLine()
        appendLine("## Other User / Launchable Apps [${otherUserApps.size}]")
        if (otherUserApps.isEmpty()) {
            appendLine("- None detected")
        } else {
            otherUserApps.forEach { app ->
                appendLine("- **${app.label}** (`${app.packageName}`) — v${app.versionName}${formatTags(app)}")
            }
        }
    }.trimEnd()

    private fun formatTags(app: InstalledAppInfo): String {
        val tags = mutableListOf<String>()
        InstalledAppsClassifier.friendlyInstaller(app.installer)?.let { tags += it }
        if (app.isUpdatedSystem) {
            tags += "updated-system"
        } else if (app.isSystem) {
            tags += "system"
        }
        if (!app.enabled) tags += "disabled"
        if (!app.hasLauncher && !app.isSystem) tags += "no-launcher"
        return if (tags.isEmpty()) "" else " [${tags.joinToString(", ")}]"
    }
}

object InstalledAppsClassifier {
    private val GOOGLE_PACKAGE_PREFIXES = listOf(
        "com.google.",
        "com.android.chrome",
        "com.chrome.",
        "com.fitbit.",
        "com.nest.",
        "com.waymo.",
        "com.waze.",
        "com.breel.wallpapers",
        "com.verily.",
        "com.deepmind.",
    )

    private val KNOWN_GOOGLE_PACKAGES = setOf(
        "com.android.vending",
        "com.android.chrome",
        "com.waze",
        "com.niksoftware.snapseed",
        "com.android.hotwordenrollment.okgoogle",
        "com.android.hotwordenrollment.xgoogle",
        "com.android.hotwordenrollment.tgoogle",
    )

    private val GOOGLE_SIGNER_KEYWORDS = listOf(
        "google",
        "youtube",
        "fitbit",
        "waze",
        "nest labs",
        "waymo",
    )

    fun classifyGoogle(
        packageName: String,
        signerSubjectDn: String?,
        installer: String? = null,
    ): String? {
        val pkgLower = packageName.lowercase()
        if (pkgLower.startsWith("com.google.")) {
            return "package:com.google.*"
        }
        if (pkgLower in KNOWN_GOOGLE_PACKAGES || GOOGLE_PACKAGE_PREFIXES.any { pkgLower.startsWith(it) }) {
            return "known-google-package"
        }
        val org = extractSignerOrg(signerSubjectDn)
        if (org != null) {
            val orgLower = org.lowercase()
            if (GOOGLE_SIGNER_KEYWORDS.any { orgLower.contains(it) }) {
                // Google Play App Signing signs third-party Play Store apps with CN=Android, O=Google Inc.
                if (installer == "com.android.vending" && isPlayAppSigningCert(signerSubjectDn)) {
                    return null
                }
                return "signer:$org"
            }
        }
        return null
    }

    private fun isPlayAppSigningCert(subjectDn: String?): Boolean {
        if (subjectDn.isNullOrBlank()) return false
        val attrs = parseRfc2253Attributes(subjectDn)
        val cn = attrs["CN"]?.lowercase().orEmpty()
        val org = attrs["O"]?.lowercase().orEmpty()
        return cn == "android" && org.contains("google")
    }

    /**
     * Parses the Organization (`O=`) or Organizational Unit (`OU=`) attribute from an RFC 2253
     * X.500 distinguished name (e.g. `CN=Android,OU=Google Inc.,O=Google Inc.,L=Mountain View,ST=CA,C=US`).
     */
    fun extractSignerOrg(subjectDn: String?): String? {
        if (subjectDn.isNullOrBlank()) return null
        val attrs = parseRfc2253Attributes(subjectDn)
        return attrs["O"]?.takeIf { it.isNotBlank() }
            ?: attrs["OU"]?.takeIf { it.isNotBlank() }
    }

    private fun parseRfc2253Attributes(dn: String): Map<String, String> {
        val result = LinkedHashMap<String, String>()
        val parts = mutableListOf<String>()
        val current = StringBuilder()
        var escaped = false
        var inQuotes = false
        for (ch in dn) {
            when {
                escaped -> {
                    current.append(ch)
                    escaped = false
                }
                ch == '\\' -> escaped = true
                ch == '"' -> inQuotes = !inQuotes
                ch == ',' && !inQuotes -> {
                    parts += current.toString()
                    current.clear()
                }
                else -> current.append(ch)
            }
        }
        if (current.isNotEmpty()) parts += current.toString()

        for (part in parts) {
            val idx = part.indexOf('=')
            if (idx > 0) {
                val key = part.substring(0, idx).trim().uppercase()
                val value = part.substring(idx + 1).trim()
                if (key !in result && value.isNotEmpty()) {
                    result[key] = value
                }
            }
        }
        return result
    }

    fun friendlyInstaller(installer: String?): String? = when (installer) {
        null -> null
        "com.android.vending" -> "Play Store"
        "app.grapheneos.apps" -> "GrapheneOS Apps"
        "dev.imranr.obtainium", "dev.imranr.obtainium.fdroid" -> "Obtainium"
        "org.fdroid.fdroid", "org.fdroid.basic" -> "F-Droid"
        "com.looker.droidify" -> "Droid-ify"
        "com.machiav3lli.fdroid" -> "Neo Store"
        "com.aurora.store" -> "Aurora Store"
        "com.google.android.packageinstaller", "com.android.packageinstaller" -> "Package Installer"
        else -> installer
    }
}

object InstalledAppsProbe {
    data class RunOutput(
        val probeResult: ProbeResult,
        val inventory: InstalledAppsInventory,
    )

    fun run(context: Context): RunOutput {
        val startMs = System.currentTimeMillis()
        val pm = context.packageManager

        val launcherPackages = queryLauncherPackages(pm)
        val packages = queryInstalledPackages(pm)

        val apps = packages.mapNotNull { pi ->
            val appInfo = pi.applicationInfo ?: return@mapNotNull null
            val pkg = pi.packageName
            val flags = appInfo.flags
            val isSystem = (flags and ApplicationInfo.FLAG_SYSTEM) != 0
            val isUpdatedSystem = (flags and ApplicationInfo.FLAG_UPDATED_SYSTEM_APP) != 0
            val hasLauncher = pkg in launcherPackages
            val label = runCatching { pm.getApplicationLabel(appInfo).toString().trim() }
                .getOrNull()
                ?.takeIf { it.isNotEmpty() }
                ?: pkg
            val installer = queryInstaller(pm, pkg)

            // Fetch signing cert individually for user/launchable/updated packages to avoid
            // Binder TransactionTooLargeException on devices with many system packages.
            val subjectDn = if (!isSystem || isUpdatedSystem || hasLauncher) {
                querySignerSubjectDn(pm, pkg)
            } else {
                null
            }
            val signerOrg = InstalledAppsClassifier.extractSignerOrg(subjectDn)
            val googleReason = InstalledAppsClassifier.classifyGoogle(pkg, subjectDn, installer)

            InstalledAppInfo(
                packageName = pkg,
                label = label,
                versionName = pi.versionName ?: "?",
                versionCode = pi.longVersionCode,
                isSystem = isSystem,
                isUpdatedSystem = isUpdatedSystem,
                enabled = appInfo.enabled,
                hasLauncher = hasLauncher,
                installer = installer,
                isGoogle = googleReason != null,
                googleReason = googleReason,
                signerOrg = signerOrg,
            )
        }

        val inventory = InstalledAppsInventory(apps)
        val fullVisibility = apps.size > 20
        val status = if (fullVisibility) ProbeStatus.VERIFIED else ProbeStatus.PARTIAL

        val metrics = mutableListOf(
            MetricItem(
                "Package Visibility",
                if (fullVisibility) "Full (${apps.size} packages)" else "Restricted (${apps.size} packages)",
            ),
            MetricItem("Google Apps (User / Launchable)", "${inventory.googleUserApps.size}"),
            MetricItem("Google System / Background", "${inventory.googleSystemPackages.size}"),
            MetricItem("Other User / Launchable Apps", "${inventory.otherUserApps.size}"),
            MetricItem("Other System Packages", "${inventory.otherSystemPackages.size}"),
        )

        inventory.googleUserApps.forEach { app ->
            val extras = buildList {
                add("v${app.versionName}")
                InstalledAppsClassifier.friendlyInstaller(app.installer)?.let { add(it) }
                if (!app.enabled) add("disabled")
                if (app.isSystem && !app.isUpdatedSystem) add("system")
            }.joinToString(" • ")
            metrics += MetricItem(app.label, "${app.packageName} ($extras)")
        }

        val maxSysRows = 15
        inventory.googleSystemPackages.take(maxSysRows).forEach { app ->
            val dis = if (app.enabled) "" else " [disabled]"
            metrics += MetricItem("Sys: ${app.label}", "${app.packageName} (v${app.versionName})$dis")
        }
        if (inventory.googleSystemPackages.size > maxSysRows) {
            val extra = inventory.googleSystemPackages.size - maxSysRows
            metrics += MetricItem("More Google System Pkgs", "+$extra more (included in Copy / JSON export)")
        }

        val headline = buildString {
            append("${inventory.googleUserApps.size} Google apps")
            if (inventory.googleSystemPackages.isNotEmpty()) {
                append(" (+${inventory.googleSystemPackages.size} sys)")
            }
            append(" • ${inventory.otherUserApps.size} other user apps • ${apps.size} total")
        }

        val detail = "Enumerated installed packages via PackageManager (QUERY_ALL_PACKAGES), classifying Google / Alphabet apps by package prefix, known package IDs, and APK signing certificate organization. Use the buttons above to copy a formatted Google/user apps list or the full JSON package inventory."

        val probeResult = ProbeResult(
            id = "installed_apps",
            title = "Installed Apps Audit",
            subtitle = "Google Apps & Full Installed Package Inventory",
            category = "Installed Software",
            status = status,
            headline = headline,
            detail = detail,
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )

        return RunOutput(probeResult, inventory)
    }

    private fun queryInstalledPackages(pm: PackageManager): List<PackageInfo> {
        return runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                pm.getInstalledPackages(PackageManager.PackageInfoFlags.of(0L))
            } else {
                @Suppress("DEPRECATION")
                pm.getInstalledPackages(0)
            }
        }.getOrDefault(emptyList())
    }

    private fun queryLauncherPackages(pm: PackageManager): Set<String> {
        val intent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        return runCatching {
            val resolved = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                pm.queryIntentActivities(intent, PackageManager.ResolveInfoFlags.of(0L))
            } else {
                @Suppress("DEPRECATION")
                pm.queryIntentActivities(intent, 0)
            }
            resolved.mapNotNull { it.activityInfo?.packageName }.toSet()
        }.getOrDefault(emptySet())
    }

    private fun queryInstaller(pm: PackageManager, pkg: String): String? {
        return runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val src = pm.getInstallSourceInfo(pkg)
                src.installingPackageName ?: src.initiatingPackageName
            } else {
                @Suppress("DEPRECATION")
                pm.getInstallerPackageName(pkg)
            }
        }.getOrNull()
    }

    private fun querySignerSubjectDn(pm: PackageManager, pkg: String): String? {
        return runCatching {
            val pi = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                pm.getPackageInfo(
                    pkg,
                    PackageManager.PackageInfoFlags.of(PackageManager.GET_SIGNING_CERTIFICATES.toLong()),
                )
            } else {
                @Suppress("DEPRECATION")
                pm.getPackageInfo(pkg, PackageManager.GET_SIGNING_CERTIFICATES)
            }
            val si = pi.signingInfo ?: return null
            val sigs = if (si.hasMultipleSigners()) si.apkContentsSigners else si.signingCertificateHistory
            val raw = sigs?.firstOrNull()?.toByteArray() ?: return null
            val cf = CertificateFactory.getInstance("X.509")
            val cert = cf.generateCertificate(ByteArrayInputStream(raw)) as? X509Certificate ?: return null
            cert.subjectX500Principal.getName(X500Principal.RFC2253)
        }.getOrNull()
    }
}
