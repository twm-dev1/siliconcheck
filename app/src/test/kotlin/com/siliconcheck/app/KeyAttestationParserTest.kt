package com.siliconcheck.app

import com.siliconcheck.app.probes.KeyAttestationParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream

class KeyAttestationParserTest {
    private fun derTlv(tag: Int, content: ByteArray): ByteArray {
        val out = ByteArrayOutputStream()
        out.write(tag)
        writeLength(out, content.size)
        out.write(content)
        return out.toByteArray()
    }

    private fun derContextTag(tagNum: Int, content: ByteArray): ByteArray {
        val out = ByteArrayOutputStream()
        if (tagNum < 31) {
            out.write(0xA0 or tagNum)
        } else {
            out.write(0xBF)
            val parts = mutableListOf<Int>()
            var n = tagNum
            parts.add(n and 0x7F)
            n = n ushr 7
            while (n > 0) {
                parts.add((n and 0x7F) or 0x80)
                n = n ushr 7
            }
            for (b in parts.asReversed()) out.write(b)
        }
        writeLength(out, content.size)
        out.write(content)
        return out.toByteArray()
    }

    private fun writeLength(out: ByteArrayOutputStream, len: Int) {
        if (len < 128) {
            out.write(len)
        } else if (len < 256) {
            out.write(0x81)
            out.write(len)
        } else {
            out.write(0x82)
            out.write((len ushr 8) and 0xFF)
            out.write(len and 0xFF)
        }
    }

    private fun derInt(v: Int): ByteArray {
        val bytes = when {
            v < 0x80 -> byteArrayOf(v.toByte())
            v < 0x8000 -> byteArrayOf((v ushr 8).toByte(), (v and 0xFF).toByte())
            v < 0x800000 -> byteArrayOf((v ushr 16).toByte(), ((v ushr 8) and 0xFF).toByte(), (v and 0xFF).toByte())
            else -> byteArrayOf((v ushr 24).toByte(), ((v ushr 16) and 0xFF).toByte(), ((v ushr 8) and 0xFF).toByte(), (v and 0xFF).toByte())
        }
        return derTlv(0x02, bytes)
    }

    @Test
    fun parsesStrongBoxGrapheneOsAttestation() {
        val rootOfTrust = derTlv(
            0x30,
            derTlv(0x04, ByteArray(32) { 0x11 }) +
                derTlv(0x01, byteArrayOf(0xFF.toByte())) + // deviceLocked = true
                derTlv(0x0A, byteArrayOf(1)),              // SELF_SIGNED (GrapheneOS custom AVB)
        )
        val teeEnforced = derTlv(
            0x30,
            derContextTag(704, rootOfTrust) +
                derContextTag(705, derInt(160000)) +
                derContextTag(706, derInt(202612)),
        )
        val keyDesc = derTlv(
            0x30,
            derInt(300) +                       // attestationVersion = 300
                derTlv(0x0A, byteArrayOf(2)) +  // STRONGBOX
                derInt(400) +                   // KeyMint 4.0 (Titan M3)
                derTlv(0x0A, byteArrayOf(2)) +  // STRONGBOX
                derTlv(0x04, byteArrayOf(1, 2, 3, 4)) +
                derTlv(0x04, ByteArray(0)) +
                derTlv(0x30, ByteArray(0)) +
                teeEnforced,
        )
        val wrappedExt = derTlv(0x04, keyDesc)

        val parsed = KeyAttestationParser.parseExtensionBytes(wrappedExt)
        assertNotNull(parsed)
        assertEquals(300, parsed!!.attestationVersion)
        assertEquals(400, parsed.keymasterVersion)
        assertTrue(parsed.attestationSecurityLevel.startsWith("STRONGBOX"))
        assertTrue(parsed.keymasterSecurityLevel.startsWith("STRONGBOX"))
        assertEquals(true, parsed.deviceLocked)
        assertTrue(parsed.verifiedBootState!!.contains("SELF_SIGNED"))
        assertEquals(202612, parsed.osPatchLevel)
    }
}
