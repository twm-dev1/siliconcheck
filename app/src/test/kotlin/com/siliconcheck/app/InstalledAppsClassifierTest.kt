package com.siliconcheck.app

import com.siliconcheck.app.probes.InstalledAppInfo
import com.siliconcheck.app.probes.InstalledAppsClassifier
import com.siliconcheck.app.probes.InstalledAppsInventory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class InstalledAppsClassifierTest {

    @Test
    fun detectsComGooglePackages() {
        assertEquals(
            "package:com.google.*",
            InstalledAppsClassifier.classifyGoogle("com.google.android.gm", null),
        )
        assertEquals(
            "package:com.google.*",
            InstalledAppsClassifier.classifyGoogle("com.google.android.apps.maps", null),
        )
    }

    @Test
    fun detectsNonComGoogleOwnedPackages() {
        assertEquals(
            "known-google-package",
            InstalledAppsClassifier.classifyGoogle("com.android.vending", null),
        )
        assertEquals(
            "known-google-package",
            InstalledAppsClassifier.classifyGoogle("com.android.chrome", null),
        )
        assertEquals(
            "known-google-package",
            InstalledAppsClassifier.classifyGoogle("com.waze", null),
        )
        assertEquals(
            "known-google-package",
            InstalledAppsClassifier.classifyGoogle("com.fitbit.FitbitMobile", null),
        )
        assertEquals(
            "known-google-package",
            InstalledAppsClassifier.classifyGoogle("com.niksoftware.snapseed", null),
        )
    }

    @Test
    fun detectsGoogleBySigningCertificateOrg() {
        val dn = "CN=Android,OU=Android,O=Google Inc.,L=Mountain View,ST=California,C=US"
        assertEquals("Google Inc.", InstalledAppsClassifier.extractSignerOrg(dn))
        assertEquals(
            "signer:Google Inc.",
            InstalledAppsClassifier.classifyGoogle("com.some.acquired.app", dn),
        )

        val escapedDn = "CN=Release,O=Google\\, LLC,C=US"
        assertEquals("Google, LLC", InstalledAppsClassifier.extractSignerOrg(escapedDn))
        assertEquals(
            "signer:Google, LLC",
            InstalledAppsClassifier.classifyGoogle("com.other.app", escapedDn),
        )
    }

    @Test
    fun doesNotFlagGrapheneOsOrThirdPartyApps() {
        assertNull(
            InstalledAppsClassifier.classifyGoogle(
                "app.grapheneos.camera",
                "CN=GrapheneOS,O=GrapheneOS,C=CA",
            ),
        )
        assertNull(
            InstalledAppsClassifier.classifyGoogle(
                "com.android.settings",
                "CN=Android,O=Android",
            ),
        )
        assertNull(
            InstalledAppsClassifier.classifyGoogle(
                "org.thoughtcrime.securesms",
                "CN=Signal,O=Signal Foundation",
            ),
        )
        // Third-party Play Store apps using Google Play App Signing should not be flagged as Google apps
        assertNull(
            InstalledAppsClassifier.classifyGoogle(
                packageName = "com.Slack",
                signerSubjectDn = "CN=Android,OU=Android,O=Google Inc.,L=Mountain View,ST=California,C=US",
                installer = "com.android.vending",
            ),
        )
    }

    @Test
    fun groupsInventoryAndFormatsMarkdown() {
        val apps = listOf(
            InstalledAppInfo(
                packageName = "com.google.android.apps.photos",
                label = "Photos",
                versionName = "7.10",
                versionCode = 710,
                isSystem = false,
                isUpdatedSystem = false,
                enabled = true,
                hasLauncher = true,
                installer = "com.android.vending",
                isGoogle = true,
                googleReason = "package:com.google.*",
                signerOrg = "Google Inc.",
            ),
            InstalledAppInfo(
                packageName = "com.google.android.gms",
                label = "Google Play services",
                versionName = "25.01",
                versionCode = 2501,
                isSystem = false,
                isUpdatedSystem = false,
                enabled = true,
                hasLauncher = false,
                installer = "app.grapheneos.apps",
                isGoogle = true,
                googleReason = "package:com.google.*",
                signerOrg = "Google Inc.",
            ),
            InstalledAppInfo(
                packageName = "com.google.pixel.camera.services",
                label = "Pixel Camera Services",
                versionName = "1.0",
                versionCode = 1,
                isSystem = true,
                isUpdatedSystem = false,
                enabled = true,
                hasLauncher = false,
                installer = null,
                isGoogle = true,
                googleReason = "package:com.google.*",
                signerOrg = null,
            ),
            InstalledAppInfo(
                packageName = "org.thoughtcrime.securesms",
                label = "Signal",
                versionName = "7.20",
                versionCode = 720,
                isSystem = false,
                isUpdatedSystem = false,
                enabled = true,
                hasLauncher = true,
                installer = "dev.imranr.obtainium",
                isGoogle = false,
                googleReason = null,
                signerOrg = "Signal Foundation",
            ),
            InstalledAppInfo(
                packageName = "com.android.settings",
                label = "Settings",
                versionName = "16",
                versionCode = 36,
                isSystem = true,
                isUpdatedSystem = false,
                enabled = true,
                hasLauncher = false,
                installer = null,
                isGoogle = false,
                googleReason = null,
                signerOrg = null,
            ),
        )

        val inv = InstalledAppsInventory(apps)
        assertEquals(2, inv.googleUserApps.size)
        assertEquals(1, inv.googleSystemPackages.size)
        assertEquals(1, inv.otherUserApps.size)
        assertEquals(1, inv.otherSystemPackages.size)
        assertEquals(3, inv.totalGoogleCount)

        val md = inv.toGoogleAppsMarkdown(deviceLabel = "Pixel 10 / Android 16")
        assertTrue(md.contains("## Google Apps (User-Installed / Launchable) [2]"))
        assertTrue(md.contains("**Photos** (`com.google.android.apps.photos`) — v7.10 [Play Store]"))
        assertTrue(md.contains("**Google Play services** (`com.google.android.gms`) — v25.01 [GrapheneOS Apps, no-launcher]"))
        assertTrue(md.contains("## Google System / Background Packages [1]"))
        assertTrue(md.contains("## Other User / Launchable Apps [1]"))
        assertTrue(md.contains("**Signal** (`org.thoughtcrime.securesms`) — v7.20 [Obtainium]"))
        assertNotNull(InstalledAppsClassifier.friendlyInstaller("dev.imranr.obtainium"))
    }
}
