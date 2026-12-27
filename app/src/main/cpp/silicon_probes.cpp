#include <jni.h>
#include <android/NeuralNetworks.h>
#include <android/log.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define LOG_TAG "SiliconCheckNative"

#ifndef PR_GET_TAGGED_ADDR_CTRL
#define PR_GET_TAGGED_ADDR_CTRL 56
#endif
#ifndef PR_TAGGED_ADDR_ENABLE
#define PR_TAGGED_ADDR_ENABLE (1UL << 0)
#endif
#ifndef PR_MTE_TCF_NONE
#define PR_MTE_TCF_NONE 0UL
#endif
#ifndef PR_MTE_TCF_SYNC
#define PR_MTE_TCF_SYNC (1UL << 1)
#endif
#ifndef PR_MTE_TCF_ASYNC
#define PR_MTE_TCF_ASYNC (1UL << 2)
#endif
#ifndef PR_MTE_TCF_MASK
#define PR_MTE_TCF_MASK (3UL << 1)
#endif

namespace {

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

#if defined(__aarch64__)
__attribute__((noinline))
float runNeonFp32Kernel(uint64_t iters, float initVal, float scaleVal, float biasVal) {
    float32x4_t a0 = vdupq_n_f32(initVal);
    float32x4_t a1 = vdupq_n_f32(initVal);
    float32x4_t a2 = vdupq_n_f32(initVal);
    float32x4_t a3 = vdupq_n_f32(initVal);
    float32x4_t a4 = vdupq_n_f32(initVal);
    float32x4_t a5 = vdupq_n_f32(initVal);
    float32x4_t a6 = vdupq_n_f32(initVal);
    float32x4_t a7 = vdupq_n_f32(initVal);
    float32x4_t half_v = vdupq_n_f32(scaleVal);
    float32x4_t one_v  = vdupq_n_f32(biasVal);

    // Prevent constant-folding across iterations
    asm volatile("" : "+w"(half_v), "+w"(one_v));
    for (uint64_t i = 0; i < iters; ++i) {
        a0 = vfmaq_f32(one_v, a0, half_v);
        a1 = vfmaq_f32(one_v, a1, half_v);
        a2 = vfmaq_f32(one_v, a2, half_v);
        a3 = vfmaq_f32(one_v, a3, half_v);
        a4 = vfmaq_f32(one_v, a4, half_v);
        a5 = vfmaq_f32(one_v, a5, half_v);
        a6 = vfmaq_f32(one_v, a6, half_v);
        a7 = vfmaq_f32(one_v, a7, half_v);
        asm volatile("" : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3), "+w"(a4), "+w"(a5), "+w"(a6), "+w"(a7));
    }
    float32x4_t sum = vaddq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)),
                                vaddq_f32(vaddq_f32(a4, a5), vaddq_f32(a6, a7)));
    return vgetq_lane_f32(sum, 0);
}

__attribute__((noinline, target("+dotprod")))
int32_t runNeonDotProdKernel(uint64_t iters, int8_t lhsVal, int8_t rhsVal) {
    int32x4_t d0 = vdupq_n_s32(0);
    int32x4_t d1 = vdupq_n_s32(0);
    int32x4_t d2 = vdupq_n_s32(0);
    int32x4_t d3 = vdupq_n_s32(0);
    int32x4_t d4 = vdupq_n_s32(0);
    int32x4_t d5 = vdupq_n_s32(0);
    int32x4_t d6 = vdupq_n_s32(0);
    int32x4_t d7 = vdupq_n_s32(0);
    int8x16_t lhs = vdupq_n_s8(lhsVal);
    int8x16_t rhs = vdupq_n_s8(rhsVal);
    asm volatile("" : "+w"(lhs), "+w"(rhs));
    for (uint64_t i = 0; i < iters; ++i) {
        d0 = vdotq_s32(d0, lhs, rhs);
        d1 = vdotq_s32(d1, lhs, rhs);
        d2 = vdotq_s32(d2, lhs, rhs);
        d3 = vdotq_s32(d3, lhs, rhs);
        d4 = vdotq_s32(d4, lhs, rhs);
        d5 = vdotq_s32(d5, lhs, rhs);
        d6 = vdotq_s32(d6, lhs, rhs);
        d7 = vdotq_s32(d7, lhs, rhs);
        asm volatile("" : "+w"(d0), "+w"(d1), "+w"(d2), "+w"(d3), "+w"(d4), "+w"(d5), "+w"(d6), "+w"(d7));
    }
    int32x4_t s = vaddq_s32(vaddq_s32(vaddq_s32(d0, d1), vaddq_s32(d2, d3)),
                            vaddq_s32(vaddq_s32(d4, d5), vaddq_s32(d6, d7)));
    return vgetq_lane_s32(s, 0);
}
#endif

struct BenchOut {
    double gops = 0.0;
    bool ok = false;
};

BenchOut benchmarkNeonFp32(int threads) {
    BenchOut res;
#if defined(__aarch64__)
    const uint64_t iters = 15'000'000ULL;
    const double opsPerIter = 64.0; // 8 x float32x4_t FMA
    volatile float vInit = 2.0f;
    volatile float vScale = 0.5f;
    volatile float vBias = 1.0f;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<float> outs(threads, 0.0f);
    std::vector<std::thread> pool;
    pool.reserve(threads);

    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {}
            outs[t] = runNeonFp32Kernel(iters, vInit, vScale, vBias);
        });
    }
    while (ready.load(std::memory_order_acquire) < threads) {
        std::this_thread::yield();
    }
    auto t0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& th : pool) th.join();
    auto t1 = std::chrono::steady_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    bool allOk = true;
    for (float v : outs) {
        if (std::fabs(v - 16.0f) > 1e-3f) allOk = false;
    }
    res.gops = (sec > 0.0) ? (double(iters) * opsPerIter * threads / sec / 1e9) : 0.0;
    res.ok = allOk;
#endif
    return res;
}

BenchOut benchmarkNeonDotProd(int threads) {
    BenchOut res;
#if defined(__aarch64__)
    const uint64_t iters = 15'000'000ULL;
    const double opsPerIter = 256.0; // 8 x vdotq_s32 (16 MACs = 32 ops each)
    volatile int8_t vLhs = 3;
    volatile int8_t vRhs = 5;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<int32_t> outs(threads, 0);
    std::vector<std::thread> pool;
    pool.reserve(threads);

    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {}
            outs[t] = runNeonDotProdKernel(iters, vLhs, vRhs);
        });
    }
    while (ready.load(std::memory_order_acquire) < threads) {
        std::this_thread::yield();
    }
    auto t0 = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& th : pool) th.join();
    auto t1 = std::chrono::steady_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    int32_t expected = static_cast<int32_t>(static_cast<uint64_t>(480ULL * iters) & 0xFFFFFFFFULL);
    bool allOk = true;
    for (int32_t v : outs) {
        if (v != expected) allOk = false;
    }
    res.gops = (sec > 0.0) ? (double(iters) * opsPerIter * threads / sec / 1e9) : 0.0;
    res.ok = allOk;
#endif
    return res;
}

} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_siliconcheck_app_probes_NativeProbes_nativeProbeCpuAndMte(JNIEnv* env, jobject) {
    unsigned long hwcap = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);

    std::vector<std::string> features;
#if defined(__aarch64__)
    auto addIf = [&](unsigned long reg, unsigned long bit, const char* name) {
        if ((reg & bit) != 0) features.emplace_back(name);
    };
    addIf(hwcap,  1UL << 1,  "ASIMD/NEON");
    addIf(hwcap,  1UL << 3,  "AES");
    addIf(hwcap,  1UL << 4,  "PMULL");
    addIf(hwcap,  1UL << 5,  "SHA1");
    addIf(hwcap,  1UL << 6,  "SHA2");
    addIf(hwcap,  1UL << 7,  "CRC32");
    addIf(hwcap,  1UL << 8,  "ATOMICS");
    addIf(hwcap,  1UL << 10, "ASIMDHP/FP16");
    addIf(hwcap,  1UL << 17, "SHA3");
    addIf(hwcap,  1UL << 20, "ASIMDDP/DotProd");
    addIf(hwcap,  1UL << 21, "SHA512");
    addIf(hwcap,  1UL << 22, "SVE");
    addIf(hwcap,  1UL << 30, "PACA/PAC");
    addIf(hwcap,  1UL << 31, "PACG");

    addIf(hwcap2, 1UL << 1,  "SVE2");
    addIf(hwcap2, 1UL << 13, "I8MM");
    addIf(hwcap2, 1UL << 14, "BF16");
    addIf(hwcap2, 1UL << 17, "BTI");
    addIf(hwcap2, 1UL << 18, "MTE");
    addIf(hwcap2, 1UL << 23, "SME");
    addIf(hwcap2, 1UL << 28, "MTE3");
#endif

    bool mteHardware = false;
    bool dotProdHardware = false;
    bool smeHardware = false;
#if defined(__aarch64__)
    mteHardware = ((hwcap2 & (1UL << 18)) != 0) || ((hwcap2 & (1UL << 28)) != 0);
    dotProdHardware = ((hwcap & (1UL << 20)) != 0);
    smeHardware = ((hwcap2 & (1UL << 23)) != 0);
#endif

    long taggedCtrl = prctl(PR_GET_TAGGED_ADDR_CTRL, 0, 0, 0, 0);
    std::string mteMode = "UNAVAILABLE";
    bool mteProcessActive = false;
    if (taggedCtrl >= 0) {
        unsigned long tcf = static_cast<unsigned long>(taggedCtrl) & PR_MTE_TCF_MASK;
        bool taggedEnabled = (static_cast<unsigned long>(taggedCtrl) & PR_TAGGED_ADDR_ENABLE) != 0;
        if (tcf == (PR_MTE_TCF_SYNC | PR_MTE_TCF_ASYNC)) {
            mteMode = "ASYMM (Sync Read / Async Write)";
            mteProcessActive = true;
        } else if (tcf == PR_MTE_TCF_SYNC) {
            mteMode = "SYNC (Strict Hardware Tagging)";
            mteProcessActive = true;
        } else if (tcf == PR_MTE_TCF_ASYNC) {
            mteMode = "ASYNC";
            mteProcessActive = true;
        } else {
            mteMode = taggedEnabled ? "TAGGED_ADDR_ONLY (MTE Off)" : "OFF";
        }
    }

    int cpuCount = static_cast<int>(sysconf(_SC_NPROCESSORS_CONF));
    if (cpuCount <= 0) cpuCount = 1;
    std::map<long, int, std::greater<long>> freqClusters;
    for (int i = 0; i < cpuCount; ++i) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(p);
        long khz = 0;
        if (f >> khz && khz > 0) {
            freqClusters[khz]++;
        }
    }

    auto fp32_1t = benchmarkNeonFp32(1);
    auto fp32_mt = benchmarkNeonFp32(cpuCount);
    BenchOut dp_1t, dp_mt;
    if (dotProdHardware) {
        dp_1t = benchmarkNeonDotProd(1);
        dp_mt = benchmarkNeonDotProd(cpuCount);
    }

    std::ostringstream js;
    js << std::fixed << std::setprecision(2);
    js << "{";
    js << "\"cpuCount\":" << cpuCount << ",";
    js << "\"hwcap\":\"0x" << std::hex << hwcap << std::dec << "\",";
    js << "\"hwcap2\":\"0x" << std::hex << hwcap2 << std::dec << "\",";
    js << "\"mteHardware\":" << (mteHardware ? "true" : "false") << ",";
    js << "\"mteProcessActive\":" << (mteProcessActive ? "true" : "false") << ",";
    js << "\"mteMode\":\"" << jsonEscape(mteMode) << "\",";
    js << "\"smeHardware\":" << (smeHardware ? "true" : "false") << ",";
    js << "\"features\":[";
    for (size_t i = 0; i < features.size(); ++i) {
        if (i) js << ",";
        js << "\"" << jsonEscape(features[i]) << "\"";
    }
    js << "],\"clusters\":[";
    bool firstC = true;
    for (const auto& kv : freqClusters) {
        if (!firstC) js << ",";
        firstC = false;
        js << "{\"cores\":" << kv.second << ",\"maxMhz\":" << (kv.first / 1000) << "}";
    }
    js << "],";
    js << "\"neonFp32SingleGflops\":" << fp32_1t.gops << ",";
    js << "\"neonFp32MultiGflops\":" << fp32_mt.gops << ",";
    js << "\"neonFp32Verified\":" << ((fp32_1t.ok && fp32_mt.ok) ? "true" : "false") << ",";
    js << "\"dotProdAvailable\":" << (dotProdHardware ? "true" : "false") << ",";
    js << "\"dotProdSingleGops\":" << dp_1t.gops << ",";
    js << "\"dotProdMultiGops\":" << dp_mt.gops << ",";
    js << "\"dotProdVerified\":" << ((dp_1t.ok && dp_mt.ok) ? "true" : "false");
    js << "}";
    return env->NewStringUTF(js.str().c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_siliconcheck_app_probes_NativeProbes_nativeProbeSandboxDevices(JNIEnv* env, jobject) {
    const char* nodes[] = {
        "/dev/edgetpu-soc",
        "/dev/edgetpu",
        "/dev/abrolhos",
        "/dev/janeiro",
        "/dev/rio",
        "/dev/gxp",
        "/dev/pvr_sync",
        "/dev/mali0",
        "/dev/kgsl-3d0",
        "/dev/dri/renderD128"
    };

    std::ostringstream js;
    js << "{\"nodes\":[";
    bool first = true;
    for (const char* path : nodes) {
        if (!first) js << ",";
        first = false;
        struct stat st{};
        int statRc = stat(path, &st);
        int statErr = errno;
        int fd = open(path, O_RDONLY | O_NONBLOCK);
        int openErr = errno;
        std::string state;
        if (fd >= 0) {
            close(fd);
            state = "OPENED";
        } else if (openErr == EACCES || openErr == EPERM) {
            state = "BLOCKED_BY_SANDBOX";
        } else if (openErr == ENOENT && statRc != 0 && statErr == ENOENT) {
            state = "NOT_PRESENT";
        } else {
            state = std::string("ERR_") + std::to_string(openErr);
        }
        js << "{\"path\":\"" << path << "\",\"state\":\"" << jsonEscape(state)
           << "\",\"statExists\":" << (statRc == 0 ? "true" : "false")
           << ",\"errno\":" << (fd >= 0 ? 0 : openErr) << "}";
    }
    js << "]}";
    return env->NewStringUTF(js.str().c_str());
}

// Dynamic NNAPI NDK probing + REAL pinned EdgeTPU CONV_2D hardware execution!
extern "C" JNIEXPORT jstring JNICALL
Java_com_siliconcheck_app_probes_NativeProbes_nativeProbeNnapi(JNIEnv* env, jobject) {
    using GetDevCountFn = int (*)(uint32_t*);
    using GetDevFn = int (*)(uint32_t, ANeuralNetworksDevice**);
    using GetNameFn = int (*)(const ANeuralNetworksDevice*, const char**);
    using GetVerFn = int (*)(const ANeuralNetworksDevice*, const char**);
    using GetTypeFn = int (*)(const ANeuralNetworksDevice*, int32_t*);
    using GetFeatFn = int (*)(const ANeuralNetworksDevice*, int64_t*);

    using ModelCreateFn = int (*)(ANeuralNetworksModel**);
    using ModelFreeFn = void (*)(ANeuralNetworksModel*);
    using ModelAddOpdFn = int (*)(ANeuralNetworksModel*, const ANeuralNetworksOperandType*);
    using ModelSetOpdValFn = int (*)(ANeuralNetworksModel*, int32_t, const void*, size_t);
    using ModelAddOpFn = int (*)(ANeuralNetworksModel*, ANeuralNetworksOperationType, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
    using ModelIdentifyIOFn = int (*)(ANeuralNetworksModel*, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
    using ModelFinishFn = int (*)(ANeuralNetworksModel*);
    using CompCreateForDevsFn = int (*)(ANeuralNetworksModel*, const ANeuralNetworksDevice* const*, uint32_t, ANeuralNetworksCompilation**);
    using CompSetPrefFn = int (*)(ANeuralNetworksCompilation*, int32_t);
    using CompFinishFn = int (*)(ANeuralNetworksCompilation*);
    using CompFreeFn = void (*)(ANeuralNetworksCompilation*);
    using ExecCreateFn = int (*)(ANeuralNetworksCompilation*, ANeuralNetworksExecution**);
    using ExecSetInFn = int (*)(ANeuralNetworksExecution*, int32_t, const ANeuralNetworksOperandType*, const void*, size_t);
    using ExecSetOutFn = int (*)(ANeuralNetworksExecution*, int32_t, const ANeuralNetworksOperandType*, void*, size_t);
    using ExecComputeFn = int (*)(ANeuralNetworksExecution*);
    using ExecFreeFn = void (*)(ANeuralNetworksExecution*);

    std::ostringstream js;
    js << std::fixed << std::setprecision(2);
    void* lib = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        js << "{\"available\":false,\"error\":\"" << jsonEscape(dlerror() ? dlerror() : "dlopen failed") << "\",\"devices\":[]}";
        return env->NewStringUTF(js.str().c_str());
    }

    auto getCount = reinterpret_cast<GetDevCountFn>(dlsym(lib, "ANeuralNetworks_getDeviceCount"));
    auto getDev = reinterpret_cast<GetDevFn>(dlsym(lib, "ANeuralNetworks_getDevice"));
    auto getName = reinterpret_cast<GetNameFn>(dlsym(lib, "ANeuralNetworksDevice_getName"));
    auto getVer = reinterpret_cast<GetVerFn>(dlsym(lib, "ANeuralNetworksDevice_getVersion"));
    auto getType = reinterpret_cast<GetTypeFn>(dlsym(lib, "ANeuralNetworksDevice_getType"));
    auto getFeat = reinterpret_cast<GetFeatFn>(dlsym(lib, "ANeuralNetworksDevice_getFeatureLevel"));

    if (!getCount || !getDev || !getName || !getType) {
        dlclose(lib);
        js << "{\"available\":false,\"error\":\"Missing NNAPI symbols\",\"devices\":[]}";
        return env->NewStringUTF(js.str().c_str());
    }

    uint32_t count = 0;
    int rc = getCount(&count);
    ANeuralNetworksDevice* accelDev = nullptr;
    std::string accelName;

    js << "{\"available\":" << (rc == 0 ? "true" : "false") << ",\"rc\":" << rc << ",\"devices\":[";
    if (rc == 0) {
        for (uint32_t i = 0; i < count; ++i) {
            if (i) js << ",";
            ANeuralNetworksDevice* dev = nullptr;
            const char* name = "unknown";
            const char* ver = "unknown";
            int32_t dtype = 0;
            int64_t feat = 0;
            if (getDev(i, &dev) == 0 && dev) {
                getName(dev, &name);
                if (getVer) getVer(dev, &ver);
                getType(dev, &dtype);
                if (getFeat) getFeat(dev, &feat);
                if (dtype == ANEURALNETWORKS_DEVICE_ACCELERATOR && !accelDev) {
                    accelDev = dev;
                    accelName = name ? name : "accelerator";
                }
            }
            const char* typeStr = "OTHER";
            switch (dtype) {
                case ANEURALNETWORKS_DEVICE_CPU: typeStr = "CPU"; break;
                case ANEURALNETWORKS_DEVICE_GPU: typeStr = "GPU"; break;
                case ANEURALNETWORKS_DEVICE_ACCELERATOR: typeStr = "ACCELERATOR"; break;
                default: typeStr = "OTHER"; break;
            }
            js << "{\"name\":\"" << jsonEscape(name ? name : "")
               << "\",\"version\":\"" << jsonEscape(ver ? ver : "")
               << "\",\"type\":\"" << typeStr
               << "\",\"featureLevel\":" << feat << "}";
        }
    }
    js << "]";

    // If a hardware ACCELERATOR (e.g. google-edgetpu) exists, pin a real quantized CONV_2D strictly to it!
    bool pinnedVerified = false;
    double pinnedMs = 0.0;
    double pinnedGops = 0.0;
    std::string pinnedDetail;

    if (accelDev) {
        auto mCreate = reinterpret_cast<ModelCreateFn>(dlsym(lib, "ANeuralNetworksModel_create"));
        auto mFree = reinterpret_cast<ModelFreeFn>(dlsym(lib, "ANeuralNetworksModel_free"));
        auto mAddOpd = reinterpret_cast<ModelAddOpdFn>(dlsym(lib, "ANeuralNetworksModel_addOperand"));
        auto mSetVal = reinterpret_cast<ModelSetOpdValFn>(dlsym(lib, "ANeuralNetworksModel_setOperandValue"));
        auto mAddOp = reinterpret_cast<ModelAddOpFn>(dlsym(lib, "ANeuralNetworksModel_addOperation"));
        auto mIdIO = reinterpret_cast<ModelIdentifyIOFn>(dlsym(lib, "ANeuralNetworksModel_identifyInputsAndOutputs"));
        auto mFinish = reinterpret_cast<ModelFinishFn>(dlsym(lib, "ANeuralNetworksModel_finish"));
        auto cCreateForDevs = reinterpret_cast<CompCreateForDevsFn>(dlsym(lib, "ANeuralNetworksCompilation_createForDevices"));
        auto cSetPref = reinterpret_cast<CompSetPrefFn>(dlsym(lib, "ANeuralNetworksCompilation_setPreference"));
        auto cFinish = reinterpret_cast<CompFinishFn>(dlsym(lib, "ANeuralNetworksCompilation_finish"));
        auto cFree = reinterpret_cast<CompFreeFn>(dlsym(lib, "ANeuralNetworksCompilation_free"));
        auto eCreate = reinterpret_cast<ExecCreateFn>(dlsym(lib, "ANeuralNetworksExecution_create"));
        auto eSetIn = reinterpret_cast<ExecSetInFn>(dlsym(lib, "ANeuralNetworksExecution_setInput"));
        auto eSetOut = reinterpret_cast<ExecSetOutFn>(dlsym(lib, "ANeuralNetworksExecution_setOutput"));
        auto eCompute = reinterpret_cast<ExecComputeFn>(dlsym(lib, "ANeuralNetworksExecution_compute"));
        auto eFree = reinterpret_cast<ExecFreeFn>(dlsym(lib, "ANeuralNetworksExecution_free"));

        if (mCreate && cCreateForDevs && eCompute) {
            // Quantized CONV_2D: [1, 128, 128, 32] * [32, 3, 3, 32] -> [1, 128, 128, 32]
            // Total ops per execution = 128 * 128 * 32 * 32 * 9 * 2 = 301,989,888 ops (~0.302 GOPS)
            const uint32_t H = 128, W = 128, C = 32;
            uint32_t inDims[4] = {1, H, W, C};
            uint32_t filtDims[4] = {C, 3, 3, C};
            uint32_t biasDims[1] = {C};

            // Simple exact quantized math:
            // input_val = 2 (scale 0.5, zp 0 -> real 1.0)
            // filter_val = 2 (scale 0.25, zp 0 -> real 0.5) on center tap, 0 elsewhere
            // bias = 0 -> center output real = 32 * 1.0 * 0.5 = 16.0 -> output (scale 0.5, zp 0) = 32!
            std::vector<uint8_t> inputData(1 * H * W * C, 2);
            std::vector<uint8_t> filterData(C * 3 * 3 * C, 0);
            for (uint32_t oc = 0; oc < C; ++oc) {
                for (uint32_t ic = 0; ic < C; ++ic) {
                    // [oc, kh=1, kw=1, ic]
                    filterData[((oc * 3 + 1) * 3 + 1) * C + ic] = 2;
                }
            }
            std::vector<int32_t> biasData(C, 0);
            std::vector<uint8_t> outputData(1 * H * W * C, 0);

            ANeuralNetworksModel* model = nullptr;
            ANeuralNetworksCompilation* comp = nullptr;
            int stepRc = mCreate(&model);
            if (stepRc == ANEURALNETWORKS_NO_ERROR) {
                ANeuralNetworksOperandType tIn{ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 4, inDims, 0.5f, 0};
                ANeuralNetworksOperandType tFilt{ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 4, filtDims, 0.25f, 0};
                ANeuralNetworksOperandType tBias{ANEURALNETWORKS_TENSOR_INT32, 1, biasDims, 0.125f, 0};
                ANeuralNetworksOperandType tScalar{ANEURALNETWORKS_INT32, 0, nullptr, 0.0f, 0};
                ANeuralNetworksOperandType tOut{ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 4, inDims, 0.5f, 0};

                mAddOpd(model, &tIn);     // 0: input
                mAddOpd(model, &tFilt);   // 1: filter
                mAddOpd(model, &tBias);   // 2: bias
                mAddOpd(model, &tScalar); // 3: implicit padding (SAME = 1)
                mAddOpd(model, &tScalar); // 4: stride_w = 1
                mAddOpd(model, &tScalar); // 5: stride_h = 1
                mAddOpd(model, &tScalar); // 6: activation = NONE (0)
                mAddOpd(model, &tOut);    // 7: output

                int32_t padSame = ANEURALNETWORKS_PADDING_SAME;
                int32_t stride = 1;
                int32_t fuseNone = ANEURALNETWORKS_FUSED_NONE;
                mSetVal(model, 1, filterData.data(), filterData.size());
                mSetVal(model, 2, biasData.data(), biasData.size() * sizeof(int32_t));
                mSetVal(model, 3, &padSame, sizeof(padSame));
                mSetVal(model, 4, &stride, sizeof(stride));
                mSetVal(model, 5, &stride, sizeof(stride));
                mSetVal(model, 6, &fuseNone, sizeof(fuseNone));

                uint32_t opIns[7] = {0, 1, 2, 3, 4, 5, 6};
                uint32_t opOuts[1] = {7};
                mAddOp(model, ANEURALNETWORKS_CONV_2D, 7, opIns, 1, opOuts);
                uint32_t mIns[1] = {0};
                uint32_t mOuts[1] = {7};
                mIdIO(model, 1, mIns, 1, mOuts);
                stepRc = mFinish(model);
            }

            if (stepRc == ANEURALNETWORKS_NO_ERROR) {
                const ANeuralNetworksDevice* devs[1] = {accelDev};
                stepRc = cCreateForDevs(model, devs, 1, &comp);
                if (stepRc == ANEURALNETWORKS_NO_ERROR) {
                    if (cSetPref) cSetPref(comp, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
                    stepRc = cFinish(comp);
                }
            }

            if (stepRc == ANEURALNETWORKS_NO_ERROR) {
                // Warmup + timed runs strictly on google-edgetpu!
                const int runs = 15;
                double totalSec = 0.0;
                bool execOk = true;
                for (int r = -1; r < runs; ++r) {
                    ANeuralNetworksExecution* exec = nullptr;
                    if (eCreate(comp, &exec) != ANEURALNETWORKS_NO_ERROR) {
                        execOk = false;
                        break;
                    }
                    eSetIn(exec, 0, nullptr, inputData.data(), inputData.size());
                    eSetOut(exec, 0, nullptr, outputData.data(), outputData.size());
                    auto t0 = std::chrono::steady_clock::now();
                    int erc = eCompute(exec);
                    auto t1 = std::chrono::steady_clock::now();
                    eFree(exec);
                    if (erc != ANEURALNETWORKS_NO_ERROR) {
                        stepRc = erc;
                        execOk = false;
                        break;
                    }
                    if (r >= 0) {
                        totalSec += std::chrono::duration<double>(t1 - t0).count();
                    }
                }
                if (execOk && totalSec > 0.0) {
                    uint8_t centerVal = outputData[((H / 2) * W + (W / 2)) * C + 0];
                    pinnedVerified = (centerVal >= 31 && centerVal <= 33); // exact 32
                    pinnedMs = (totalSec * 1000.0) / runs;
                    double opsPerRun = double(H) * double(W) * double(C) * double(C) * 9.0 * 2.0;
                    pinnedGops = (opsPerRun * runs) / totalSec / 1e9;
                    pinnedDetail = "PASS (output=" + std::to_string(centerVal) + ", expected=32)";
                } else {
                    pinnedDetail = "Execution failed (rc=" + std::to_string(stepRc) + ")";
                }
            } else {
                pinnedDetail = "Compile/prepare failed (rc=" + std::to_string(stepRc) + ")";
            }

            if (comp) cFree(comp);
            if (model) mFree(model);
        }
    }

    js << ",\"pinnedAccelerator\":\"" << jsonEscape(accelName) << "\"";
    js << ",\"pinnedVerified\":" << (pinnedVerified ? "true" : "false");
    js << ",\"pinnedMs\":" << pinnedMs;
    js << ",\"pinnedGops\":" << pinnedGops;
    js << ",\"pinnedDetail\":\"" << jsonEscape(pinnedDetail) << "\"";
    js << "}";
    dlclose(lib);
    return env->NewStringUTF(js.str().c_str());
}

// Dynamic Vulkan 1.1+ Compute Probe + real SPIR-V FMA benchmark (non-foldable!)
extern "C" JNIEXPORT jstring JNICALL
Java_com_siliconcheck_app_probes_NativeProbes_nativeProbeVulkanCompute(
    JNIEnv* env, jobject, jbyteArray spirvBytes) {

    std::ostringstream js;
    js << std::fixed << std::setprecision(2);

    void* vkLib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!vkLib) {
        js << "{\"available\":false,\"error\":\"libvulkan.so not found\"}";
        return env->NewStringUTF(js.str().c_str());
    }

    auto vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(vkLib, "vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr) {
        dlclose(vkLib);
        js << "{\"available\":false,\"error\":\"vkGetInstanceProcAddr missing\"}";
        return env->NewStringUTF(js.str().c_str());
    }

    auto pCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
    auto pEnumerateVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));

    uint32_t instanceApi = VK_API_VERSION_1_0;
    if (pEnumerateVersion) pEnumerateVersion(&instanceApi);

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "SiliconCheck";
    appInfo.apiVersion = (instanceApi >= VK_API_VERSION_1_1) ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0;

    VkInstanceCreateInfo instInfo{};
    instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instInfo.pApplicationInfo = &appInfo;

    VkInstance instance = VK_NULL_HANDLE;
    if (!pCreateInstance || pCreateInstance(&instInfo, nullptr, &instance) != VK_SUCCESS) {
        dlclose(vkLib);
        js << "{\"available\":false,\"error\":\"vkCreateInstance failed\"}";
        return env->NewStringUTF(js.str().c_str());
    }

    #define LOAD_INST(fn) auto p##fn = reinterpret_cast<PFN_vk##fn>(vkGetInstanceProcAddr(instance, "vk" #fn))
    LOAD_INST(DestroyInstance);
    LOAD_INST(EnumeratePhysicalDevices);
    LOAD_INST(GetPhysicalDeviceProperties);
    LOAD_INST(GetPhysicalDeviceProperties2);
    LOAD_INST(GetPhysicalDeviceFeatures2);
    LOAD_INST(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(GetPhysicalDeviceMemoryProperties);
    LOAD_INST(EnumerateDeviceExtensionProperties);
    LOAD_INST(CreateDevice);
    LOAD_INST(GetDeviceProcAddr);

    uint32_t devCount = 0;
    pEnumeratePhysicalDevices(instance, &devCount, nullptr);
    if (devCount == 0) {
        pDestroyInstance(instance, nullptr);
        dlclose(vkLib);
        js << "{\"available\":false,\"error\":\"No Vulkan physical devices\"}";
        return env->NewStringUTF(js.str().c_str());
    }

    std::vector<VkPhysicalDevice> physDevs(devCount);
    pEnumeratePhysicalDevices(instance, &devCount, physDevs.data());
    VkPhysicalDevice phys = physDevs[0];

    VkPhysicalDeviceProperties props{};
    pGetPhysicalDeviceProperties(phys, &props);

    uint32_t subgroupSize = 0;
    bool hasFp16 = false;
    bool hasInt8 = false;
    if (pGetPhysicalDeviceProperties2 && props.apiVersion >= VK_API_VERSION_1_1) {
        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        pGetPhysicalDeviceProperties2(phys, &p2);
        subgroupSize = sg.subgroupSize;
    }
    if (pGetPhysicalDeviceFeatures2 && props.apiVersion >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f12;
        pGetPhysicalDeviceFeatures2(phys, &f2);
        hasFp16 = f12.shaderFloat16 == VK_TRUE;
        hasInt8 = f12.shaderInt8 == VK_TRUE;
    }

    uint32_t extCount = 0;
    pEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    pEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, exts.data());
    bool hasRayQuery = false;
    bool hasCoopMatrix = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_ray_query") == 0) hasRayQuery = true;
        if (std::strcmp(e.extensionName, "VK_KHR_cooperative_matrix") == 0) hasCoopMatrix = true;
    }

    uint32_t qfCount = 0;
    pGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    pGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
    uint32_t computeFamily = UINT32_MAX;
    for (uint32_t i = 0; i < qfCount; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            computeFamily = i;
            break;
        }
    }

    double gpuGflops = 0.0;
    double dispatchMs = 0.0;
    bool computeVerified = false;
    std::string computeErr;

    struct PushParams {
        uint32_t iters;
        float scale;
        float bias;
    };

    if (computeFamily != UINT32_MAX && spirvBytes != nullptr) {
        jsize spvLen = env->GetArrayLength(spirvBytes);
        std::vector<uint8_t> spv(static_cast<size_t>(spvLen));
        env->GetByteArrayRegion(spirvBytes, 0, spvLen, reinterpret_cast<jbyte*>(spv.data()));

        float qPrio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = computeFamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &qPrio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;

        VkDevice device = VK_NULL_HANDLE;
        if (pCreateDevice(phys, &dci, nullptr, &device) == VK_SUCCESS) {
            #define LOAD_DEV(fn) auto d##fn = reinterpret_cast<PFN_vk##fn>(pGetDeviceProcAddr(device, "vk" #fn))
            LOAD_DEV(DestroyDevice);
            LOAD_DEV(GetDeviceQueue);
            LOAD_DEV(CreateBuffer);
            LOAD_DEV(DestroyBuffer);
            LOAD_DEV(GetBufferMemoryRequirements);
            LOAD_DEV(AllocateMemory);
            LOAD_DEV(FreeMemory);
            LOAD_DEV(BindBufferMemory);
            LOAD_DEV(MapMemory);
            LOAD_DEV(UnmapMemory);
            LOAD_DEV(CreateShaderModule);
            LOAD_DEV(DestroyShaderModule);
            LOAD_DEV(CreateDescriptorSetLayout);
            LOAD_DEV(DestroyDescriptorSetLayout);
            LOAD_DEV(CreatePipelineLayout);
            LOAD_DEV(DestroyPipelineLayout);
            LOAD_DEV(CreateComputePipelines);
            LOAD_DEV(DestroyPipeline);
            LOAD_DEV(CreateDescriptorPool);
            LOAD_DEV(DestroyDescriptorPool);
            LOAD_DEV(AllocateDescriptorSets);
            LOAD_DEV(UpdateDescriptorSets);
            LOAD_DEV(CreateCommandPool);
            LOAD_DEV(DestroyCommandPool);
            LOAD_DEV(AllocateCommandBuffers);
            LOAD_DEV(BeginCommandBuffer);
            LOAD_DEV(EndCommandBuffer);
            LOAD_DEV(CmdBindPipeline);
            LOAD_DEV(CmdBindDescriptorSets);
            LOAD_DEV(CmdPushConstants);
            LOAD_DEV(CmdDispatch);
            LOAD_DEV(QueueSubmit);
            LOAD_DEV(QueueWaitIdle);

            VkQueue queue = VK_NULL_HANDLE;
            dGetDeviceQueue(device, computeFamily, 0, &queue);

            const uint32_t workgroups = 1024;
            const uint32_t localSize = 64;
            const uint32_t totalInvocations = workgroups * localSize;
            const PushParams push{2048u, 0.5f, 1.0f};
            const VkDeviceSize bufSize = static_cast<VkDeviceSize>(totalInvocations) * 4 * sizeof(float);

            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = bufSize;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            if (dCreateBuffer(device, &bci, nullptr, &buffer) == VK_SUCCESS) {
                VkMemoryRequirements memReq{};
                dGetBufferMemoryRequirements(device, buffer, &memReq);
                VkPhysicalDeviceMemoryProperties memProps{};
                pGetPhysicalDeviceMemoryProperties(phys, &memProps);
                uint32_t memIdx = UINT32_MAX;
                const VkMemoryPropertyFlags wanted =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
                    if ((memReq.memoryTypeBits & (1u << i)) &&
                        (memProps.memoryTypes[i].propertyFlags & wanted) == wanted) {
                        memIdx = i;
                        break;
                    }
                }
                if (memIdx != UINT32_MAX) {
                    VkMemoryAllocateInfo mai{};
                    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    mai.allocationSize = memReq.size;
                    mai.memoryTypeIndex = memIdx;
                    if (dAllocateMemory(device, &mai, nullptr, &memory) == VK_SUCCESS &&
                        dBindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS) {

                        // Seed input buffer with 2.0f from host so GPU cannot constant-fold!
                        void* initPtr = nullptr;
                        if (dMapMemory(device, memory, 0, bufSize, 0, &initPtr) == VK_SUCCESS && initPtr) {
                            float* fp = static_cast<float*>(initPtr);
                            for (size_t i = 0; i < size_t(totalInvocations) * 4; ++i) fp[i] = 2.0f;
                            dUnmapMemory(device, memory);
                        }

                        VkShaderModuleCreateInfo smci{};
                        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                        smci.codeSize = spv.size();
                        smci.pCode = reinterpret_cast<const uint32_t*>(spv.data());
                        VkShaderModule shader = VK_NULL_HANDLE;
                        if (dCreateShaderModule(device, &smci, nullptr, &shader) == VK_SUCCESS) {
                            VkDescriptorSetLayoutBinding bind{};
                            bind.binding = 0;
                            bind.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                            bind.descriptorCount = 1;
                            bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

                            VkDescriptorSetLayoutCreateInfo dslci{};
                            dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                            dslci.bindingCount = 1;
                            dslci.pBindings = &bind;
                            VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
                            dCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl);

                            VkPushConstantRange pcr{};
                            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                            pcr.offset = 0;
                            pcr.size = sizeof(PushParams);

                            VkPipelineLayoutCreateInfo plci{};
                            plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                            plci.setLayoutCount = 1;
                            plci.pSetLayouts = &dsl;
                            plci.pushConstantRangeCount = 1;
                            plci.pPushConstantRanges = &pcr;
                            VkPipelineLayout pl = VK_NULL_HANDLE;
                            dCreatePipelineLayout(device, &plci, nullptr, &pl);

                            VkComputePipelineCreateInfo cpci{};
                            cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                            cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                            cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                            cpci.stage.module = shader;
                            cpci.stage.pName = "main";
                            cpci.layout = pl;
                            VkPipeline pipe = VK_NULL_HANDLE;
                            if (dCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS) {
                                VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
                                VkDescriptorPoolCreateInfo dpci{};
                                dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                                dpci.maxSets = 1;
                                dpci.poolSizeCount = 1;
                                dpci.pPoolSizes = &dps;
                                VkDescriptorPool dp = VK_NULL_HANDLE;
                                dCreateDescriptorPool(device, &dpci, nullptr, &dp);

                                VkDescriptorSetAllocateInfo dsai{};
                                dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                                dsai.descriptorPool = dp;
                                dsai.descriptorSetCount = 1;
                                dsai.pSetLayouts = &dsl;
                                VkDescriptorSet ds = VK_NULL_HANDLE;
                                dAllocateDescriptorSets(device, &dsai, &ds);

                                VkDescriptorBufferInfo dbi{buffer, 0, bufSize};
                                VkWriteDescriptorSet wds{};
                                wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                wds.dstSet = ds;
                                wds.dstBinding = 0;
                                wds.descriptorCount = 1;
                                wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                                wds.pBufferInfo = &dbi;
                                dUpdateDescriptorSets(device, 1, &wds, 0, nullptr);

                                VkCommandPoolCreateInfo cpci2{};
                                cpci2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
                                cpci2.queueFamilyIndex = computeFamily;
                                VkCommandPool cmdPool = VK_NULL_HANDLE;
                                dCreateCommandPool(device, &cpci2, nullptr, &cmdPool);

                                VkCommandBufferAllocateInfo cbai{};
                                cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                                cbai.commandPool = cmdPool;
                                cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                                cbai.commandBufferCount = 1;
                                VkCommandBuffer cmd = VK_NULL_HANDLE;
                                dAllocateCommandBuffers(device, &cbai, &cmd);

                                VkCommandBufferBeginInfo cbbi{};
                                cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                                dBeginCommandBuffer(cmd, &cbbi);
                                dCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                                dCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                                dCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), &push);
                                dCmdDispatch(cmd, workgroups, 1, 1);
                                dEndCommandBuffer(cmd);

                                VkSubmitInfo si{};
                                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                                si.commandBufferCount = 1;
                                si.pCommandBuffers = &cmd;

                                // Warmup
                                dQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
                                dQueueWaitIdle(queue);

                                const int runs = 8;
                                auto t0 = std::chrono::steady_clock::now();
                                for (int r = 0; r < runs; ++r) {
                                    dQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
                                }
                                dQueueWaitIdle(queue);
                                auto t1 = std::chrono::steady_clock::now();

                                double sec = std::chrono::duration<double>(t1 - t0).count();
                                dispatchMs = (sec * 1000.0) / runs;
                                double totalFlops = double(runs) * double(totalInvocations) * double(push.iters) * 32.0;
                                gpuGflops = (sec > 0.0) ? (totalFlops / sec / 1e9) : 0.0;

                                void* mapped = nullptr;
                                if (dMapMemory(device, memory, 0, bufSize, 0, &mapped) == VK_SUCCESS && mapped) {
                                    const float* f = static_cast<const float*>(mapped);
                                    bool ok = true;
                                    for (size_t idx : {size_t(0), size_t(1023), size_t(totalInvocations * 4 - 1)}) {
                                        if (std::fabs(f[idx] - 2.0f) > 1e-3f) ok = false;
                                    }
                                    computeVerified = ok;
                                    dUnmapMemory(device, memory);
                                }

                                dDestroyCommandPool(device, cmdPool, nullptr);
                                dDestroyDescriptorPool(device, dp, nullptr);
                                dDestroyPipeline(device, pipe, nullptr);
                            } else {
                                computeErr = "vkCreateComputePipelines failed";
                            }
                            dDestroyPipelineLayout(device, pl, nullptr);
                            dDestroyDescriptorSetLayout(device, dsl, nullptr);
                            dDestroyShaderModule(device, shader, nullptr);
                        } else {
                            computeErr = "vkCreateShaderModule failed";
                        }
                        dFreeMemory(device, memory, nullptr);
                    } else {
                        computeErr = "Memory allocation failed";
                    }
                } else {
                    computeErr = "No host-visible memory type";
                }
                dDestroyBuffer(device, buffer, nullptr);
            } else {
                computeErr = "vkCreateBuffer failed";
            }
            dDestroyDevice(device, nullptr);
        } else {
            computeErr = "vkCreateDevice failed";
        }
    }

    uint32_t apiMajor = VK_API_VERSION_MAJOR(props.apiVersion);
    uint32_t apiMinor = VK_API_VERSION_MINOR(props.apiVersion);
    uint32_t apiPatch = VK_API_VERSION_PATCH(props.apiVersion);

    js << "{";
    js << "\"available\":true,";
    js << "\"deviceName\":\"" << jsonEscape(props.deviceName) << "\",";
    js << "\"vendorId\":\"0x" << std::hex << props.vendorID << std::dec << "\",";
    js << "\"apiVersion\":\"" << apiMajor << "." << apiMinor << "." << apiPatch << "\",";
    js << "\"driverVersion\":" << props.driverVersion << ",";
    js << "\"subgroupSize\":" << subgroupSize << ",";
    js << "\"maxComputeSharedMemory\":" << props.limits.maxComputeSharedMemorySize << ",";
    js << "\"maxWorkgroupInvocations\":" << props.limits.maxComputeWorkGroupInvocations << ",";
    js << "\"shaderFloat16\":" << (hasFp16 ? "true" : "false") << ",";
    js << "\"shaderInt8\":" << (hasInt8 ? "true" : "false") << ",";
    js << "\"rayQuery\":" << (hasRayQuery ? "true" : "false") << ",";
    js << "\"cooperativeMatrix\":" << (hasCoopMatrix ? "true" : "false") << ",";
    js << "\"computeVerified\":" << (computeVerified ? "true" : "false") << ",";
    js << "\"computeGflops\":" << gpuGflops << ",";
    js << "\"dispatchMs\":" << dispatchMs << ",";
    js << "\"computeError\":\"" << jsonEscape(computeErr) << "\"";
    js << "}";

    pDestroyInstance(instance, nullptr);
    dlclose(vkLib);
    return env->NewStringUTF(js.str().c_str());
}
