import java.io.File

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.compose.compiler)
}

val releaseKeystore = File(System.getProperty("user.home"), ".android/siliconcheck-release.jks")
val releaseKeyPasswordFile = File(System.getProperty("user.home"), ".android/siliconcheck-release.password")
val releaseSigningReady = releaseKeystore.isFile && releaseKeyPasswordFile.isFile

android {
    namespace = "com.siliconcheck.app"
    compileSdk = 36
    ndkVersion = "30.0.16248370"

    if (releaseSigningReady) {
        signingConfigs {
            create("release") {
                storeFile = releaseKeystore
                val password = releaseKeyPasswordFile.readText().trim()
                storePassword = password
                keyAlias = "siliconcheck"
                keyPassword = password
            }
        }
    }

    defaultConfig {
        applicationId = "com.siliconcheck.app"
        minSdk = 29
        targetSdk = 36
        versionCode = 3
        versionName = "0.3.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-O3", "-std=c++20", "-Wall", "-Wextra")
                arguments += listOf("-DANDROID_STL=c++_static")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            if (releaseSigningReady) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = false
        aidl = false
        shaders = false
    }

    androidResources {
        noCompress += listOf("tflite", "spv")
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.activity.compose)
    implementation(libs.kotlinx.coroutines.android)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.material.icons.extended)
    implementation(libs.androidx.compose.ui.tooling.preview)
    debugImplementation(libs.androidx.compose.ui.tooling)

    // litertlm-android bundles litert-ynnpack:2.5.0 (drop-in superset of litert:2.5.0) + litert-gpu:2.5.0
    implementation(libs.litert.api)
    implementation(libs.litert.npu.google.tensor)
    implementation(libs.litertlm.android)
    implementation(libs.mlkit.genai.prompt)

    testImplementation(libs.junit)
}
