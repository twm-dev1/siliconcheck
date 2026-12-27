cmake_minimum_required(VERSION 3.22.1)
project("siliconcheck_native" LANGUAGES CXX)

add_library(siliconcheck_native SHARED
    silicon_probes.cpp
)

target_compile_features(siliconcheck_native PRIVATE cxx_std_20)

find_library(log-lib log)
find_library(android-lib android)

target_link_libraries(siliconcheck_native
    ${log-lib}
    ${android-lib}
    dl
)
