# Keep JNI entrypoints and LiteRT native callbacks
-keepclasseswithmembernames class * {
    native <methods>;
}
-keep class com.siliconcheck.app.probes.NativeProbes { *; }
-keep class com.google.ai.edge.litert.** { *; }
-keep class org.tensorflow.lite.** { *; }
-keep class com.google.mlkit.genai.** { *; }
-dontwarn com.google.ai.edge.litert.**
-dontwarn org.tensorflow.lite.**
-dontwarn com.google.mlkit.genai.**
