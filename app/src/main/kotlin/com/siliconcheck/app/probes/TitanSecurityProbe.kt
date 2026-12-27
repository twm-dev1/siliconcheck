package com.siliconcheck.app.probes

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.security.keystore.StrongBoxUnavailableException
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.SecureRandom
import java.security.Signature
import java.security.cert.X509Certificate
import java.security.spec.ECGenParameterSpec
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.spec.GCMParameterSpec
import kotlin.system.measureNanoTime

data class AttestationInfo(
    val attestationVersion: Int,
    val attestationSecurityLevel: String,
    val keymasterVersion: Int,
    val keymasterSecurityLevel: String,
    val verifiedBootState: String?,
    val deviceLocked: Boolean?,
    val osVersion: Int?,
    val osPatchLevel: Int?,
    val vendorPatchLevel: Int?,
    val bootPatchLevel: Int?,
)

object KeyAttestationParser {
    private const val ATTESTATION_OID = "1.3.6.1.4.1.11129.2.1.17"

    fun parseFromCertificate(cert: X509Certificate): AttestationInfo? {
        val extBytes = cert.getExtensionValue(ATTESTATION_OID) ?: return null
        return parseExtensionBytes(extBytes)
    }

    fun parseExtensionBytes(extBytes: ByteArray): AttestationInfo? {
        return runCatching {
            val outer = DerReader(extBytes).readTlv() ?: return null
            val seqBytes = if (outer.tag == 0x04) outer.value else extBytes
            val rootSeq = DerReader(seqBytes).readTlv() ?: return null
            if (rootSeq.tag != 0x30) return null

            val r = DerReader(rootSeq.value)
            val attVer = r.readTlv()?.asInt() ?: -1
            val attSec = securityLevelName(r.readTlv()?.asInt() ?: -1)
            val kmVer = r.readTlv()?.asInt() ?: -1
            val kmSec = securityLevelName(r.readTlv()?.asInt() ?: -1)
            r.readTlv() // attestationChallenge
            r.readTlv() // uniqueId
            r.readTlv() // softwareEnforced
            val teeEnforced = r.readTlv()

            var bootState: String? = null
            var deviceLocked: Boolean? = null
            var osVer: Int? = null
            var osPatch: Int? = null
            var vendorPatch: Int? = null
            var bootPatch: Int? = null

            if (teeEnforced != null && teeEnforced.tag == 0x30) {
                val tr = DerReader(teeEnforced.value)
                while (tr.hasRemaining()) {
                    val field = tr.readTlv() ?: break
                    // Context-specific constructed tags carry authorization tag numbers
                    if ((field.tagClass == 2) && field.constructed) {
                        when (field.tagNumber) {
                            704 -> { // RootOfTrust SEQUENCE
                                val rotSeq = DerReader(field.value).readTlv()
                                if (rotSeq != null && rotSeq.tag == 0x30) {
                                    val rr = DerReader(rotSeq.value)
                                    rr.readTlv() // verifiedBootKey
                                    deviceLocked = rr.readTlv()?.asBoolean()
                                    bootState = verifiedBootName(rr.readTlv()?.asInt() ?: -1)
                                }
                            }
                            705 -> osVer = DerReader(field.value).readTlv()?.asInt()
                            706 -> osPatch = DerReader(field.value).readTlv()?.asInt()
                            718 -> vendorPatch = DerReader(field.value).readTlv()?.asInt()
                            719 -> bootPatch = DerReader(field.value).readTlv()?.asInt()
                        }
                    }
                }
            }

            AttestationInfo(
                attestationVersion = attVer,
                attestationSecurityLevel = attSec,
                keymasterVersion = kmVer,
                keymasterSecurityLevel = kmSec,
                verifiedBootState = bootState,
                deviceLocked = deviceLocked,
                osVersion = osVer,
                osPatchLevel = osPatch,
                vendorPatchLevel = vendorPatch,
                bootPatchLevel = bootPatch,
            )
        }.getOrNull()
    }

    private fun securityLevelName(level: Int): String = when (level) {
        0 -> "SOFTWARE"
        1 -> "TRUSTED_ENVIRONMENT (TEE)"
        2 -> "STRONGBOX (Hardware SE)"
        else -> "UNKNOWN ($level)"
    }

    private fun verifiedBootName(state: Int): String = when (state) {
        0 -> "VERIFIED (Stock Key)"
        1 -> "SELF_SIGNED (Custom AVB / GrapheneOS)"
        2 -> "UNVERIFIED (Unlocked)"
        3 -> "FAILED"
        else -> "UNKNOWN ($state)"
    }

    private data class Tlv(
        val tag: Int,
        val tagClass: Int,
        val constructed: Boolean,
        val tagNumber: Int,
        val value: ByteArray,
    ) {
        fun asInt(): Int {
            var res = 0
            for (b in value) {
                res = (res shl 8) or (b.toInt() and 0xFF)
            }
            return res
        }

        fun asBoolean(): Boolean = value.isNotEmpty() && value[0].toInt() != 0
    }

    private class DerReader(private val data: ByteArray) {
        private var pos = 0

        fun hasRemaining(): Boolean = pos < data.size

        fun readTlv(): Tlv? {
            if (pos >= data.size) return null
            val first = data[pos++].toInt() and 0xFF
            val tagClass = (first ushr 6) and 0x03
            val constructed = (first and 0x20) != 0
            var tagNum = first and 0x1F
            if (tagNum == 0x1F) {
                tagNum = 0
                while (pos < data.size) {
                    val b = data[pos++].toInt() and 0xFF
                    tagNum = (tagNum shl 7) or (b and 0x7F)
                    if ((b and 0x80) == 0) break
                }
            }
            if (pos >= data.size) return null
            var len = data[pos++].toInt() and 0xFF
            if ((len and 0x80) != 0) {
                val numOctets = len and 0x7F
                if (numOctets == 0 || numOctets > 4 || pos + numOctets > data.size) return null
                len = 0
                repeat(numOctets) {
                    len = (len shl 8) or (data[pos++].toInt() and 0xFF)
                }
            }
            if (len < 0 || pos + len > data.size) return null
            val value = data.copyOfRange(pos, pos + len)
            pos += len
            return Tlv(first, tagClass, constructed, tagNum, value)
        }
    }
}

object TitanSecurityProbe {
    private const val EC_ALIAS = "siliconcheck_strongbox_ec_probe"
    private const val AES_ALIAS = "siliconcheck_strongbox_aes_probe"

    fun run(context: Context): ProbeResult {
        val startMs = System.currentTimeMillis()
        val pm = context.packageManager
        val hasStrongBoxFeature = pm.hasSystemFeature(PackageManager.FEATURE_STRONGBOX_KEYSTORE)
        val hasHwKeystore = pm.hasSystemFeature(PackageManager.FEATURE_HARDWARE_KEYSTORE)
        val strongBoxVer = getFeatureVersion(pm, PackageManager.FEATURE_STRONGBOX_KEYSTORE)
        val hwKeystoreVer = getFeatureVersion(pm, PackageManager.FEATURE_HARDWARE_KEYSTORE)

        val expectedChip = inferTitanGeneration(strongBoxVer)
        val metrics = mutableListOf(
            MetricItem("Expected Security Chip", expectedChip),
            MetricItem("StrongBox Feature", if (hasStrongBoxFeature) "Yes (v$strongBoxVer)" else "No"),
            MetricItem("TEE Keystore Feature", if (hasHwKeystore) "Yes (v$hwKeystoreVer)" else "No"),
        )

        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        var ecVerified = false
        var aesVerified = false
        var attestation: AttestationInfo? = null
        var certChainLen = 0
        var signMs = 0.0
        var errMsg: String? = null

        try {
            ks.deleteEntry(EC_ALIAS)
            ks.deleteEntry(AES_ALIAS)

            // 1. StrongBox EC P-256 KeyGen + Attestation + Hardware Sign/Verify
            val challenge = ByteArray(32).also { SecureRandom().nextBytes(it) }
            val kpg = KeyPairGenerator.getInstance(KeyProperties.KEY_ALGORITHM_EC, "AndroidKeyStore")
            val ecSpec = KeyGenParameterSpec.Builder(
                EC_ALIAS,
                KeyProperties.PURPOSE_SIGN or KeyProperties.PURPOSE_VERIFY,
            )
                .setAlgorithmParameterSpec(ECGenParameterSpec("secp256r1"))
                .setDigests(KeyProperties.DIGEST_SHA256)
                .setAttestationChallenge(challenge)
                .setIsStrongBoxBacked(true)
                .build()

            kpg.initialize(ecSpec)
            val keyPair = kpg.generateKeyPair()

            val chain = ks.getCertificateChain(EC_ALIAS)
            certChainLen = chain?.size ?: 0
            val leaf = chain?.firstOrNull() as? X509Certificate
            if (leaf != null) {
                attestation = KeyAttestationParser.parseFromCertificate(leaf)
            }

            val payload = "SiliconCheck-Titan-Probe-${System.nanoTime()}".toByteArray()
            var sigBytes = ByteArray(0)
            val signNs = measureNanoTime {
                val signer = Signature.getInstance("SHA256withECDSA")
                signer.initSign(keyPair.private)
                signer.update(payload)
                sigBytes = signer.sign()
            }
            signMs = signNs / 1_000_000.0

            val verifier = Signature.getInstance("SHA256withECDSA")
            verifier.initVerify(keyPair.public)
            verifier.update(payload)
            ecVerified = verifier.verify(sigBytes)

            // 2. StrongBox AES-256-GCM KeyGen + Encrypt/Decrypt round-trip
            val kg = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
            val aesSpec = KeyGenParameterSpec.Builder(
                AES_ALIAS,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
            )
                .setKeySize(256)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setIsStrongBoxBacked(true)
                .build()
            kg.init(aesSpec)
            val secretKey = kg.generateKey()

            val enc = Cipher.getInstance("AES/GCM/NoPadding")
            enc.init(Cipher.ENCRYPT_MODE, secretKey)
            val ct = enc.doFinal(payload)
            val dec = Cipher.getInstance("AES/GCM/NoPadding")
            dec.init(Cipher.DECRYPT_MODE, secretKey, GCMParameterSpec(128, enc.iv))
            val pt = dec.doFinal(ct)
            aesVerified = pt.contentEquals(payload)
        } catch (e: StrongBoxUnavailableException) {
            errMsg = "StrongBox unavailable: ${e.message}"
        } catch (e: Throwable) {
            errMsg = "${e.javaClass.simpleName}: ${e.message}"
        } finally {
            runCatching { ks.deleteEntry(EC_ALIAS) }
            runCatching { ks.deleteEntry(AES_ALIAS) }
        }

        metrics += MetricItem("StrongBox ECDSA P-256", if (ecVerified) "PASS (${"%.2f".format(signMs)} ms)" else "FAIL")
        metrics += MetricItem("StrongBox AES-256-GCM", if (aesVerified) "PASS" else "FAIL")
        metrics += MetricItem("Attestation Chain", "$certChainLen certificates")
        if (attestation != null) {
            metrics += MetricItem("Attestation Level", attestation.attestationSecurityLevel)
            metrics += MetricItem("KeyMint Level", "${attestation.keymasterSecurityLevel} (KM ${attestation.keymasterVersion})")
            attestation.verifiedBootState?.let { metrics += MetricItem("Verified Boot", it) }
            attestation.deviceLocked?.let { metrics += MetricItem("Bootloader Locked", if (it) "Yes" else "No") }
            attestation.osPatchLevel?.let { metrics += MetricItem("Attested OS Patch", it.toString()) }
            attestation.vendorPatchLevel?.let { metrics += MetricItem("Attested Vendor Patch", it.toString()) }
        }

        val strongBoxAttested = attestation?.keymasterSecurityLevel?.startsWith("STRONGBOX") == true
        val status = when {
            ecVerified && aesVerified && strongBoxAttested -> ProbeStatus.VERIFIED
            ecVerified || aesVerified -> ProbeStatus.PARTIAL
            !hasStrongBoxFeature -> ProbeStatus.UNAVAILABLE
            else -> ProbeStatus.BLOCKED
        }

        val headline = when (status) {
            ProbeStatus.VERIFIED -> "$expectedChip StrongBox verified (KM ${attestation?.keymasterVersion ?: strongBoxVer}, ${"%.1f".format(signMs)} ms ECDSA)"
            ProbeStatus.PARTIAL -> "StrongBox partially verified (${errMsg ?: "attestation metadata unavailable"})"
            else -> errMsg ?: "StrongBox hardware security module unavailable"
        }

        val detail = if (status == ProbeStatus.VERIFIED) {
            "Generated ephemeral EC P-256 & AES-256-GCM keys directly inside the dedicated StrongBox security chip, signed and verified live data, and parsed the hardware-signed X.509 attestation certificate."
        } else {
            errMsg ?: "Could not execute StrongBox-backed cryptographic operations."
        }

        return ProbeResult(
            id = "titan_strongbox",
            title = "Titan M2 / M3 StrongBox",
            subtitle = "Dedicated Hardware Security Coprocessor & Key Attestation",
            category = "Security Silicon",
            status = status,
            headline = headline,
            detail = detail,
            metrics = metrics,
            durationMs = System.currentTimeMillis() - startMs,
        )
    }

    private fun getFeatureVersion(pm: PackageManager, feature: String): Int {
        return pm.systemAvailableFeatures
            .firstOrNull { it.name == feature }
            ?.version ?: 0
    }

    private fun inferTitanGeneration(strongBoxVer: Int): String {
        val model = Build.MODEL.lowercase()
        val soc = if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL.lowercase() else ""
        return when {
            model.contains("pixel 11") || soc.contains("g6") || strongBoxVer >= 400 -> "Titan M3 (Pixel 11 / KeyMint v$strongBoxVer)"
            model.contains("pixel 10") || soc.contains("g5") -> "Titan M2 / M3 (Pixel 10 / KeyMint v$strongBoxVer)"
            model.contains("pixel 6") || model.contains("pixel 7") || model.contains("pixel 8") || model.contains("pixel 9") ->
                "Titan M2 (KeyMint v$strongBoxVer)"
            else -> "StrongBox HSM (v$strongBoxVer)"
        }
    }
}
