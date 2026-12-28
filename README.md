# SiliconCheck

A Pixel hardware verification suite for GrapheneOS (built with Pixel 10 / Tensor G5 and Pixel 11 / Tensor G6 + Titan M2/M3 security silicon in mind). SiliconCheck tests and verifies whether apps can access the full suite of specialized hardware processors available on your device.

## Verified Subsystems

- **Installed Apps Audit:** Enumerates all installed user and system packages (`QUERY_ALL_PACKAGES`), identifies Google / Alphabet apps by package namespace, known Google package IDs, and APK signing certificate organization, and provides one-tap Markdown & JSON clipboard export.
- **Titan M2 / M3 StrongBox:** Generates ephemeral StrongBox-backed EC P-256 and AES-256-GCM keys, performs live hardware sign/verify & encrypt/decrypt round-trips, and parses the X.509 Hardware Key Attestation extension (`1.3.6.1.4.1.11129.2.1.17`) for KeyMint level, bootloader lock state, and Verified Boot (`SELF_SIGNED` on GrapheneOS).
- **SELinux Device Node Audit:** Confirms raw `/dev/edgetpu*` and `/dev/gxp` nodes are properly blocked from `untrusted_app`.
- **Tensor TPU / NPU (LiteRT 2.5):** Uses the bundled Google Tensor NPU runtime (`libLiteRtCompilerPlugin_google_tensor.so` + `libLiteRtDispatch_GoogleTensor.so`) to run quantized MobileNetV2 strictly on NPU (`disableAutoFallbackToCpu()`), GPU, and CPU, measuring real speedup and output agreement—no Play Services required.
- **AICore / Gemini Nano (ML Kit GenAI 1.0):** Inspects `com.google.android.aicore`, checks feature status, and executes a live prompt if provisioned.
- **Legacy NNAPI HAL Discovery:** Dynamically enumerates any NNAPI devices exposed by `libneuralnetworks.so`.
- **GPU Vulkan Compute:** Queries Vulkan 1.1+ capabilities (PowerVR DXT/CXTP or Mali) and executes a compiled SPIR-V FP32 FMA compute shader to measure real GPU GFLOP/s.
- **ARMv9 CPU, SIMD & MTE:** Reads `AT_HWCAP`/`AT_HWCAP2` (`NEON`, `DotProd`, `I8MM`, `BF16`, `SVE2`, `SME`, `AES`, `SHA3`, `PAC`, `BTI`, `MTE`), verifies active process MTE mode via `prctl(PR_GET_TAGGED_ADDR_CTRL)`, detects core frequency clusters, and runs native NEON & DotProd benchmarks.
- **Hardware Media Engines:** Enumerates hardware AV1 (BigOcean), HEVC, VP9, and H.264 encoders/decoders and live-configures a hardware decoder.
- **ISP & Sensor Hub (CHRE):** Reads Camera2 `LEVEL_3`/RAW/multi-cam ISP descriptors (no Camera permission required) and Sensor Hub FIFO batching capabilities.

All native vendor-driver probes run inside an isolated `:probe` worker process so vendor driver crashes (such as ARM MTE faults) are caught cleanly without crashing the UI.

## Install with Obtainium

Add this repository as a GitHub source:

https://github.com/twm-dev1/siliconcheck

## AppVerifier

```
com.siliconcheck.app
8E:F4:C8:7F:96:FB:49:36:6D:B0:84:95:C5:3D:FE:9B:9F:42:D3:5D:2B:AA:6E:B6:0B:46:81:64:7B:BB:48:35
```

## Build

Requires Android SDK (`sdk.dir=...` in `local.properties`), NDK 30, CMake 3.31.6, and JDK 21. Release signing uses `$HOME/.android/siliconcheck-release.jks` and `$HOME/.android/siliconcheck-release.password` (alias `siliconcheck`).

```bash
./gradlew :app:testDebugUnitTest :app:assembleRelease
```
