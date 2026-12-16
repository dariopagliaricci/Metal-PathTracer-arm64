cmake_minimum_required(VERSION 3.24)

if(APPLE)
    project(PathTracerMetal LANGUAGES CXX OBJCXX)
else()
    project(PathTracerMetal LANGUAGES C CXX)
endif()

option(STRICT "Enable strict compiler warnings" OFF)
option(M0_TESTS "Enable Milestone 0 golden image tests" OFF)
option(PATH_TRACER_ENABLE_EMBREE "Enable Embree headless backend" OFF)
option(PATH_TRACER_ENABLE_ASSIMP "Enable Assimp-based PathTracerImport tool" ON)
option(PATH_TRACER_ENABLE_OIDN "Enable OIDN CPU denoising when vendored OIDN binaries are available" ON)
option(PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY "Build only the standalone Embree smoke target" OFF)
option(PT_DEBUG_TOOLS "Enable HWRT/SWRT debug tooling" OFF)
option(PT_MNEE_SWRT_RAYS "Force MNEE rays to use SWRT in HWRT path (debug)" OFF)
option(PT_MNEE_OCCLUSION_PARITY "Compare HWRT vs SWRT MNEE visibility (debug)" OFF)

include(CheckCXXCompilerFlag)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD ${CMAKE_CXX_STANDARD})
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

set(PATH_TRACER_OIDN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/external/oidn/include")
set(PATH_TRACER_OIDN_LIB_DIR "${CMAKE_SOURCE_DIR}/external/oidn/lib")
set(PATH_TRACER_OIDN_LIBS)
set(PATH_TRACER_OIDN_AVAILABLE OFF)
if(PATH_TRACER_ENABLE_OIDN AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    # Release checkouts are expected to carry the vendored OIDN/TBB dylibs.
    # Keep detection optional so source-only rebuilds remain reproducible.
    if(EXISTS "${PATH_TRACER_OIDN_INCLUDE_DIR}/OpenImageDenoise/oidn.h")
        find_library(PATH_TRACER_OIDN_LIB
            NAMES OpenImageDenoise libOpenImageDenoise
            PATHS "${PATH_TRACER_OIDN_LIB_DIR}"
            NO_DEFAULT_PATH
        )

        find_library(PATH_TRACER_TBB_LIB
            NAMES tbb libtbb
            PATHS "${PATH_TRACER_OIDN_LIB_DIR}"
            NO_DEFAULT_PATH
        )

        if(PATH_TRACER_OIDN_LIB AND PATH_TRACER_TBB_LIB)
            set(PATH_TRACER_OIDN_AVAILABLE ON)
            set(PATH_TRACER_OIDN_LIBS
                "${PATH_TRACER_OIDN_LIB}"
                "${PATH_TRACER_TBB_LIB}"
            )
        else()
            message(WARNING
                "OIDN was requested but vendored OIDN/TBB binaries were not found in "
                "${PATH_TRACER_OIDN_LIB_DIR}. Building with OIDN disabled; --denoise "
                "will report unavailable."
            )
        endif()
    else()
        message(WARNING
            "OIDN was requested but headers were not found at ${PATH_TRACER_OIDN_INCLUDE_DIR}. "
            "Building with OIDN disabled; --denoise will report unavailable."
        )
    endif()
endif()

# Enable testing
enable_testing()

if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY
   AND EXISTS "${CMAKE_SOURCE_DIR}/tests/tools/test_env_sampling_mapping.cpp")
    add_executable(EnvSamplingMappingTest
        tests/tools/test_env_sampling_mapping.cpp
        src/renderer/EnvImportanceSampler.mm
    )
    target_include_directories(EnvSamplingMappingTest PRIVATE include)
    add_test(NAME env_sampling_mapping COMMAND EnvSamplingMappingTest)
endif()

if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(RadianceCacheTrainingTest
        src/headless/RadianceCacheTrainingTest.cpp
    )
    target_include_directories(RadianceCacheTrainingTest PRIVATE include)
    add_test(NAME radiance_cache_training_target COMMAND RadianceCacheTrainingTest)

    add_executable(WavefrontQueueSizesTest src/headless/WavefrontQueueSizesTest.cpp)
    target_include_directories(WavefrontQueueSizesTest PRIVATE include)
    add_test(NAME wavefront_queue_sizes COMMAND WavefrontQueueSizesTest)
endif()

# EP8: the shared Metal/C++ closure headers (shaders/shared) built as C++: each Tungsten source model's sampler
# must agree with its eval and pdf.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(SharedClosuresTest
        src/headless/SharedClosuresTest.cpp
    )
    target_include_directories(SharedClosuresTest PRIVATE include shaders)
    add_test(NAME shared_closures COMMAND SharedClosuresTest)
endif()

# Compiled-pipeline cache prune (include/renderer/PipelineArchivePrune.h): old shader versions go, this build's and
# recently used ones stay, other files stay. Works in a folder of the build tree.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(PipelineArchivePruneTest
        src/headless/PipelineArchivePruneTest.cpp
    )
    target_include_directories(PipelineArchivePruneTest PRIVATE include)
    add_test(NAME pipeline_archive_prune COMMAND PipelineArchivePruneTest "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# Software BVH tree validation (include/renderer/SoftwareBlasPacking.h): a valid TinyBVH tree passes and deliberately
# broken trees (truncated primitive index list, bad index, dropped child, too deep) fail with the node named.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(SoftwareBlasValidationTest
        src/headless/SoftwareBlasValidationTest.cpp
    )
    target_include_directories(SoftwareBlasValidationTest PRIVATE include)
    target_include_directories(SoftwareBlasValidationTest SYSTEM PRIVATE external/tinybvh)
    add_test(NAME software_blas_validation COMMAND SoftwareBlasValidationTest)
endif()

# TinyBVH build pool stack (external/tinybvh/PATCHES.md, patch 1): hq_optimized builds of a synthetic mesh on a host
# thread with a 64 KB stack finish, give one tree, and the pool workers get their sized stack. Unpatched, the host
# steals Bonsai HQ partitions in its waits until the stack overflows (SIGBUS).
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(TinyBvhStackTest
        src/headless/TinyBvhStackTest.cpp
    )
    target_include_directories(TinyBvhStackTest PRIVATE include)
    target_include_directories(TinyBvhStackTest SYSTEM PRIVATE external/tinybvh external/tinyply)
    add_test(NAME tinybvh_pool_stack
        COMMAND TinyBvhStackTest --tris=1048576 --builds=4 --host-stack-kb=64 --expect-hash=0dc12600a5dc5de5)
    # Passes in about 2 s; a hang in a wait that only waits fails the test instead of blocking CTest.
    set_tests_properties(tinybvh_pool_stack PROPERTIES TIMEOUT 120)
endif()

# Embree cell indices (include/headless/EmbreeWorldCell.h) and the texture lookups' float-to-int conversions
# (include/headless/EmbreeFloatToInt.h): in-range values equal the plain casts; far-out values and infinities clamp to
# +-2^29, and a NaN gives 0. Built with the float-cast and signed-overflow sanitizers and no recovery, so an
# overflowing cast, addition or subtraction stops the test.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    foreach(_test EmbreeWorldCellTest EmbreeFloatToIntTest)
        add_executable(${_test} src/headless/${_test}.cpp)
        target_include_directories(${_test} PRIVATE include)
        target_compile_options(${_test} PRIVATE
            -fsanitize=float-cast-overflow,signed-integer-overflow -fno-sanitize-recover=all)
        target_link_options(${_test} PRIVATE -fsanitize=float-cast-overflow,signed-integer-overflow)
    endforeach()
    add_test(NAME embree_world_cell COMMAND EmbreeWorldCellTest)
    add_test(NAME embree_float_to_int COMMAND EmbreeFloatToIntTest)
endif()

# The GPU's 8-bit sRGB decode table (include/shared/GpuSrgb.h), which Embree's CPU texture copy uses, against the
# values read back from the GPU for all 256 codes. Needs no GPU.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(GpuSrgbTableTest src/headless/GpuSrgbTableTest.cpp)
    target_include_directories(GpuSrgbTableTest PRIVATE include)
    add_test(NAME gpu_srgb_table COMMAND GpuSrgbTableTest)
endif()

# The window's path depth on a scene load (O86): a scene's maxDepth token wins; a scene without one gets the viewport
# preset's or the Max Depth slider's depth, never the previous scene's. It also reads the four source lines the rule
# needs (O86b). Needs no GPU.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(ViewportSceneDepthTest src/headless/ViewportSceneDepthTest.cpp)
    target_include_directories(ViewportSceneDepthTest PRIVATE include)
    add_test(NAME viewport_scene_depth COMMAND ViewportSceneDepthTest "${CMAKE_SOURCE_DIR}")
endif()

# The default-features gate lists (CLAUDE.md, "Megakernel performance"): UniformBuilder::usesOnlyDefaultFeatures,
# UniformBuilder::liveFeatureGates and default_feature_gates_off() in shaders/common.metal must name the same gates
# with the same defaults, and every field PT_DEFAULT_OFF or PT_DEFAULT_VALUE wraps in shaders/ must be one of them.
# It reads the sources; it builds no pipeline.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(GateListCheckTest src/headless/GateListCheckTest.cpp)
    add_test(NAME default_feature_gate_lists COMMAND GateListCheckTest "${CMAKE_SOURCE_DIR}")
endif()

# Window [FrameGap] threshold and collapse logic (include/renderer/FrameGapEvents.h): steady GPU-bound frames do not
# log, routine worker denoises do not break collapse, notable events still break collapse, and summaries keep the count
# and longest gap. Needs no GPU or window.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    add_executable(FrameGapLogTest src/headless/FrameGapLogTest.cpp)
    target_include_directories(FrameGapLogTest PRIVATE include)
    add_test(NAME frame_gap_log COMMAND FrameGapLogTest)
endif()

# Host-side checks for hero-wavelength spectral mode: white balance, wavelength rotation, collapse expectation.
if(APPLE AND NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY
   AND EXISTS "${CMAKE_SOURCE_DIR}/tests/tools/test_spectral_hero_wavelength.cpp")
    add_executable(SpectralHeroWavelengthTest
        tests/tools/test_spectral_hero_wavelength.cpp
    )
    target_include_directories(SpectralHeroWavelengthTest PRIVATE include)
    add_test(NAME spectral_hero_wavelength COMMAND SpectralHeroWavelengthTest)
endif()

set(PATH_TRACER_IMPORT_ASSIMP_ENABLED OFF)
if(PATH_TRACER_ENABLE_ASSIMP)
    find_package(assimp CONFIG QUIET)
    if(NOT assimp_FOUND)
        find_package(assimp QUIET)
    endif()

    if(assimp_FOUND)
        set(PATH_TRACER_IMPORT_ASSIMP_ENABLED ON)
    else()
        message(WARNING
            "Assimp was requested but not found. PathTracerImport will build in stub mode. "
            "Install assimp and rerun CMake to enable FBX/OBJ import."
        )
    endif()
endif()

execute_process(
    COMMAND git rev-parse --short=12 HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE PATH_TRACER_GIT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT PATH_TRACER_GIT_HASH)
    set(PATH_TRACER_GIT_HASH "unknown")
endif()

set(PATH_TRACER_IMPORT_VERSION "v3.0.0")

if(PATH_TRACER_ENABLE_EMBREE)
    if(PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
        set(PATH_TRACER_ENABLE_ASSIMP OFF CACHE BOOL "Embree smoke-only build disables Assimp targets" FORCE)
    endif()
    find_package(embree 4.4 REQUIRED CONFIG)
    if(TARGET embree)
        set(PATH_TRACER_EMBREE_TARGET embree)
    elseif(TARGET embree::embree)
        set(PATH_TRACER_EMBREE_TARGET embree::embree)
    else()
        message(FATAL_ERROR
            "Embree was found, but its CMake package did not define a usable embree target."
        )
    endif()
    # The Embree backend (src/headless/EmbreeHeadlessRenderer.mm) calls TBB itself (global_control, parallel_for),
    # so it needs TBB on its link line even when OIDN is off (O96). With OIDN on, the vendored TBB that OIDN brings
    # serves it, and nothing is added: the link line and the run path stay as they were, so the vendored OIDN and TBB
    # load first. Homebrew's TBB package is used only with no OIDN in this build: its soname is @rpath/libtbb.12.dylib,
    # like the vendored one, so linking it next to OIDN would put its folder first in the run path and load
    # Homebrew's OIDN and TBB in place of the vendored ones.
    set(PATH_TRACER_EMBREE_TBB_TARGET)
    if(NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
        if(PATH_TRACER_OIDN_AVAILABLE)
            message(STATUS "Embree backend: uses the vendored TBB that OIDN links (${PATH_TRACER_TBB_LIB})")
        else()
            find_package(TBB CONFIG QUIET)
            if(TARGET TBB::tbb)
                set(PATH_TRACER_EMBREE_TBB_TARGET TBB::tbb)
                message(STATUS "Embree backend: no OIDN in this build; links TBB ${TBB_VERSION} from ${TBB_DIR}")
            else()
                message(FATAL_ERROR
                    "The Embree backend needs TBB (oneTBB) for its own threading, and no TBB was found: no vendored "
                    "TBB (OIDN is off or its libraries are missing), and no TBB CMake package. Install TBB "
                    "(brew install tbb) or set TBB_DIR to the folder that holds TBBConfig.cmake."
                )
            endif()
        endif()
    endif()
elseif(PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    message(FATAL_ERROR "PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY requires PATH_TRACER_ENABLE_EMBREE=ON")
endif()

set(MIKKTSPACE_SOURCE external/MikkTSpace/mikktspace.c)
set_source_files_properties(${MIKKTSPACE_SOURCE} PROPERTIES LANGUAGE CXX)

set(PATH_TRACER_IMGUI_SOURCES
    external/imgui/imgui.cpp
    external/imgui/imgui_draw.cpp
    external/imgui/imgui_tables.cpp
    external/imgui/imgui_widgets.cpp
    external/imgui/imgui_demo.cpp
    external/imgui/backends/imgui_impl_metal.mm
    external/imgui/backends/imgui_impl_osx.mm
)

set(_PATH_TRACER_PREV_REQUIRED_QUIET ${CMAKE_REQUIRED_QUIET})
set(CMAKE_REQUIRED_QUIET ON)
check_cxx_compiler_flag("-Wno-nontrivial-memcall" PATH_TRACER_HAS_WNO_NONTRIVIAL_MEMCALL)
set(CMAKE_REQUIRED_QUIET ${_PATH_TRACER_PREV_REQUIRED_QUIET})
unset(_PATH_TRACER_PREV_REQUIRED_QUIET)
if(PATH_TRACER_HAS_WNO_NONTRIVIAL_MEMCALL)
    set_source_files_properties(${PATH_TRACER_IMGUI_SOURCES}
        PROPERTIES
            COMPILE_OPTIONS "-Wno-nontrivial-memcall"
    )
endif()

if(NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    set(SHADER_ENTRY_SOURCES
        shaders/common.metal
        shaders/pathtrace.metal
        shaders/mnee.metal
        shaders/display.metal
    )
    file(GLOB_RECURSE SHADER_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/shaders/*.metal"
        "${CMAKE_SOURCE_DIR}/shaders/*.h"
    )

    add_executable(PathTracer
        MACOSX_BUNDLE
        src/main.mm
        src/MetalRenderer.mm
        src/renderer/Accumulation.mm
        src/renderer/MetalContext.mm
        src/renderer/Pipelines.mm
        src/renderer/SceneResources.mm
        src/renderer/SceneManager.mm
        src/renderer/StagedSceneLoader.mm
        src/assets/GltfLoader.mm
        src/assets/TangentGen.mm
        src/renderer/BvhBuilder.mm
        src/renderer/EnvImportanceSampler.mm
        src/renderer/RenderLoop.mm
        src/renderer/TransportMemoryAllocator.mm
        src/renderer/RenderPassGraph.cpp
        src/renderer/UIOverlay.mm
        src/renderer/UniformBuilder.mm
        src/renderer/SceneAccel.mm
        src/renderer/DenoiserContext.mm
        # M0: radiometric change detector
        src/renderer/SettingsUtils.mm
        src/renderer/ImageWriter.mm
        include/MetalRenderer.h
        include/MetalRendererTypes.h
        include/MetalShaderTypes.h
        include/IntersectionProvider.h
        include/renderer/Accumulation.h
        include/renderer/MetalHandles.h
        include/renderer/MetalContext.h
        include/renderer/Pipelines.h
        include/renderer/SceneResources.h
        include/renderer/SceneManager.h
        include/renderer/StagedSceneLoader.h
        include/assets/GltfLoader.h
        include/assets/TangentGen.h
        include/renderer/SceneAccel.h
        include/renderer/EnvImportanceSampler.h
        include/renderer/BvhBuilder.h
        include/renderer/PerformanceStats.h
        include/renderer/RenderLoop.h
        include/renderer/TransportMemoryAllocator.h
        include/renderer/RenderSettings.h
        include/renderer/ImageWriter.h
        include/renderer/UIOverlay.h
        include/renderer/UniformBuilder.h
        external/ImGuizmo/ImGuizmo.cpp
        external/imgui/imgui.cpp
        external/imgui/imgui_draw.cpp
        external/imgui/imgui_tables.cpp
        external/imgui/imgui_widgets.cpp
        external/imgui/imgui_demo.cpp
        external/imgui/backends/imgui_impl_metal.mm
        external/imgui/backends/imgui_impl_osx.mm
        ${MIKKTSPACE_SOURCE}
    )

# Disable code signing
    set_target_properties(PathTracer PROPERTIES
        MACOSX_BUNDLE_GUI_IDENTIFIER "com.dariopagliaricci.PathTracerMetal"
        XCODE_ATTRIBUTE_CODE_SIGN_IDENTITY ""
        XCODE_ATTRIBUTE_CODE_SIGNING_REQUIRED "NO"
        XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED "NO"
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "com.dariopagliaricci.PathTracerMetal"
    )

    target_include_directories(PathTracer
        PRIVATE
            include
            shaders  # shaders/shared: the material predicates the scene loader shares with Metal (O97)
    )

    target_include_directories(PathTracer
        SYSTEM PRIVATE
            external/imgui
            external/imgui/backends
            external/ImGuizmo
            external/MikkTSpace
            external/tinyobjloader
            external/tinyply
            external/tinybvh
            external/stb
            "${PATH_TRACER_OIDN_INCLUDE_DIR}"
    )

    target_link_libraries(PathTracer
        PRIVATE
            "-framework Cocoa"
            "-framework QuartzCore"
            "-framework Metal"
            "-framework MetalKit"
            "-framework GameController"
            ${PATH_TRACER_OIDN_LIBS}
    )

    target_compile_definitions(PathTracer PRIVATE
        PATH_TRACER_ENABLE_OIDN=$<BOOL:${PATH_TRACER_OIDN_AVAILABLE}>
        PATH_TRACER_GIT_HASH="${PATH_TRACER_GIT_HASH}"
        PT_DEBUG_TOOLS=$<BOOL:${PT_DEBUG_TOOLS}>
        PT_MNEE_SWRT_RAYS=$<BOOL:${PT_MNEE_SWRT_RAYS}>
        PT_MNEE_OCCLUSION_PARITY=$<BOOL:${PT_MNEE_OCCLUSION_PARITY}>
    )

    set_source_files_properties(${SHADER_ENTRY_SOURCES} PROPERTIES
        MACOSX_PACKAGE_LOCATION "Resources/shaders"
    )

    target_sources(PathTracer PRIVATE ${SHADER_ENTRY_SOURCES})

    add_custom_target(PathTracerShaderTree
        COMMAND ${CMAKE_COMMAND} -E rm -rf "$<TARGET_FILE_DIR:PathTracer>/../Resources/shaders"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:PathTracer>/../Resources"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/shaders" "$<TARGET_FILE_DIR:PathTracer>/../Resources/shaders"
        DEPENDS ${SHADER_SOURCES}
        COMMENT "Copying shader tree into PathTracer.app bundle"
    )
    add_dependencies(PathTracer PathTracerShaderTree)

    add_custom_command(TARGET PathTracer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E rm -rf "$<TARGET_FILE_DIR:PathTracer>/../Resources/shaders"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:PathTracer>/../Resources"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/shaders" "$<TARGET_FILE_DIR:PathTracer>/../Resources/shaders"
        COMMENT "Copying shaders into PathTracer.app bundle"
    )

    set(ASSET_SOURCE_DIR "${CMAKE_SOURCE_DIR}/assets")
    set(PAVILION_REFERENCE_ENVS)
    foreach(PAVILION_VARIANT day sunset night)
        set(PAVILION_HDR "${ASSET_SOURCE_DIR}/barcelona_pavilion/${PAVILION_VARIANT}.hdr")
        if(EXISTS "${PAVILION_HDR}"
           AND EXISTS "${CMAKE_SOURCE_DIR}/scripts/prepare_pavilion_environment.cpp")
            if(NOT TARGET PathTracerPavilionEnvironmentTool)
                add_executable(PathTracerPavilionEnvironmentTool EXCLUDE_FROM_ALL
                    scripts/prepare_pavilion_environment.cpp)
            endif()
            set(PAVILION_REFERENCE_HDR
                "${ASSET_SOURCE_DIR}/barcelona_pavilion/${PAVILION_VARIANT}_reference_ibl.hdr")
            add_custom_command(
                OUTPUT "${PAVILION_REFERENCE_HDR}"
                COMMAND $<TARGET_FILE:PathTracerPavilionEnvironmentTool>
                        "${PAVILION_HDR}" "${PAVILION_REFERENCE_HDR}"
                DEPENDS PathTracerPavilionEnvironmentTool "${PAVILION_HDR}"
                COMMENT "Preparing Barcelona Pavilion ${PAVILION_VARIANT} environment"
                VERBATIM
            )
            list(APPEND PAVILION_REFERENCE_ENVS "${PAVILION_REFERENCE_HDR}")
        endif()
    endforeach()
    if(PAVILION_REFERENCE_ENVS)
        add_custom_target(PathTracerPavilionEnvironments
            DEPENDS ${PAVILION_REFERENCE_ENVS})
    endif()
    # The scene assets (tens of GB, not tracked) are linked, not copied, into the app bundle and next to
    # PathTracerHeadless (cmake/LinkAssets.cmake). A fresh clone has no assets/: nothing is linked and the build goes
    # on without bundled scene assets. The link needs no per-file dependencies, so asset edits rebuild nothing.
    if(NOT EXISTS "${ASSET_SOURCE_DIR}")
        message(STATUS "No assets/ directory: building without bundled scene assets")
    endif()
    set(LINK_ASSETS_SCRIPT "${CMAKE_SOURCE_DIR}/cmake/LinkAssets.cmake")
    set(APP_ASSET_LINK COMMAND ${CMAKE_COMMAND} -DSRC=${ASSET_SOURCE_DIR}
        -DDST=$<TARGET_FILE_DIR:PathTracer>/../Resources/assets -P ${LINK_ASSETS_SCRIPT})
    set(HEADLESS_ASSET_LINK COMMAND ${CMAKE_COMMAND} -DSRC=${ASSET_SOURCE_DIR}
        -DDST=${CMAKE_BINARY_DIR}/assets -P ${LINK_ASSETS_SCRIPT})
    set(HEADLESS_TARGET_ASSET_LINK COMMAND ${CMAKE_COMMAND} -DSRC=${ASSET_SOURCE_DIR}
        -DDST=$<TARGET_FILE_DIR:PathTracerHeadless>/assets -P ${LINK_ASSETS_SCRIPT})

    set(ASSET_COPY_STAMP "${CMAKE_BINARY_DIR}/PathTracerAssets.stamp")
    add_custom_command(
        OUTPUT "${ASSET_COPY_STAMP}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:PathTracer>/../Resources"
        ${APP_ASSET_LINK}
        COMMAND ${CMAKE_COMMAND} -E touch "${ASSET_COPY_STAMP}"
        DEPENDS ${PAVILION_REFERENCE_ENVS} ${LINK_ASSETS_SCRIPT}
        COMMENT "Linking scene assets into PathTracer.app bundle"
    )

    add_custom_target(PathTracerAssets ALL
        DEPENDS "${ASSET_COPY_STAMP}"
    )
    add_dependencies(PathTracerAssets PathTracer)
    if(TARGET PathTracerPavilionEnvironments)
        add_dependencies(PathTracerAssets PathTracerPavilionEnvironments)
    endif()

    set(HEADLESS_ASSET_COPY_STAMP "${CMAKE_BINARY_DIR}/PathTracerHeadlessAssets.stamp")
    add_custom_command(
        OUTPUT "${HEADLESS_ASSET_COPY_STAMP}"
        COMMAND ${CMAKE_COMMAND} -E rm -rf "${CMAKE_BINARY_DIR}/shaders"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/shaders"
        ${HEADLESS_ASSET_LINK}
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/shaders" "${CMAKE_BINARY_DIR}/shaders"
        COMMAND ${CMAKE_COMMAND} -E touch "${HEADLESS_ASSET_COPY_STAMP}"
        DEPENDS ${PAVILION_REFERENCE_ENVS} ${SHADER_SOURCES} ${LINK_ASSETS_SCRIPT}
        COMMENT "Linking scene assets and copying shaders next to PathTracerHeadless"
    )

    add_custom_target(PathTracerHeadlessAssets ALL
        DEPENDS "${HEADLESS_ASSET_COPY_STAMP}"
    )
    add_dependencies(PathTracerHeadlessAssets PathTracerHeadless)
    if(TARGET PathTracerPavilionEnvironments)
        add_dependencies(PathTracerHeadlessAssets PathTracerPavilionEnvironments)
    endif()

    set_source_files_properties(
        src/main.mm
        src/MetalRenderer.mm
        src/renderer/Accumulation.mm
        src/renderer/BvhBuilder.mm
        src/renderer/RenderLoop.mm
        src/renderer/SceneAccel.mm
        src/renderer/DenoiserContext.mm
        src/renderer/SceneResources.mm
        src/renderer/TransportMemoryAllocator.mm
        src/renderer/UIOverlay.mm
        external/imgui/backends/imgui_impl_osx.mm
        src/renderer/SettingsUtils.mm
        external/imgui/backends/imgui_impl_metal.mm
        PROPERTIES
            COMPILE_FLAGS "-fobjc-arc"
    )

    set_source_files_properties(
        external/imgui/backends/imgui_impl_metal.mm
        PROPERTIES
            COMPILE_FLAGS "-fobjc-arc -Wno-unused-variable -Wno-shadow -Wno-implicit-float-conversion"
    )

    # Headless executable for golden image testing
    add_executable(PathTracerHeadless
        src/main_headless.mm
        src/headless/MetalHeadlessRenderer.mm
        src/headless/EmbreeHeadlessRenderer.mm
        src/MetalRenderer.mm
        src/renderer/Accumulation.mm
        src/renderer/MetalContext.mm
        src/renderer/Pipelines.mm
        src/renderer/SceneResources.mm
        src/renderer/SceneManager.mm
        src/renderer/StagedSceneLoader.mm
        src/assets/GltfLoader.mm
        src/assets/TangentGen.mm
        src/renderer/BvhBuilder.mm
        src/renderer/EnvImportanceSampler.mm
        src/renderer/RenderLoop.mm
        src/renderer/TransportMemoryAllocator.mm
        src/renderer/RenderPassGraph.cpp
        src/renderer/UIOverlay.mm
        src/renderer/UniformBuilder.mm
        src/renderer/SceneAccel.mm
        src/renderer/DenoiserContext.mm
        src/renderer/OidnCpuDenoiser.cpp
        # M0: radiometric change detector
        src/renderer/SettingsUtils.mm
        src/renderer/ImageWriter.mm
        include/MetalRenderer.h
        include/MetalRendererTypes.h
        include/MetalShaderTypes.h
        include/IntersectionProvider.h
        include/renderer/Accumulation.h
        include/renderer/MetalHandles.h
        include/renderer/MetalContext.h
        include/renderer/Pipelines.h
        include/renderer/SceneResources.h
        include/renderer/SceneManager.h
        include/renderer/StagedSceneLoader.h
        include/assets/GltfLoader.h
        include/assets/TangentGen.h
        include/renderer/SceneAccel.h
        include/renderer/EnvImportanceSampler.h
        include/renderer/BvhBuilder.h
        include/renderer/PerformanceStats.h
        include/renderer/RenderLoop.h
        include/renderer/TransportMemoryAllocator.h
        include/renderer/RenderSettings.h
        include/renderer/ImageWriter.h
        include/renderer/OidnCpuDenoiser.h
        include/headless/IHeadlessRenderer.h
        include/headless/MetalHeadlessRenderer.h
        include/headless/EmbreeHeadlessRenderer.h
        include/renderer/UIOverlay.h
        include/renderer/UniformBuilder.h
        external/ImGuizmo/ImGuizmo.cpp
        external/imgui/imgui.cpp
        external/imgui/imgui_draw.cpp
        external/imgui/imgui_tables.cpp
        external/imgui/imgui_widgets.cpp
        external/imgui/imgui_demo.cpp
        external/imgui/backends/imgui_impl_metal.mm
        external/imgui/backends/imgui_impl_osx.mm
        ${MIKKTSPACE_SOURCE}
    )
    if(TARGET PathTracerPavilionEnvironments)
        add_dependencies(PathTracerHeadless PathTracerPavilionEnvironments)
    endif()

    target_sources(PathTracerHeadless PRIVATE ${SHADER_SOURCES})

    target_include_directories(PathTracerHeadless
        PRIVATE
            include
            shaders  # shaders/shared: closure headers compiled by Metal and by the Embree backend (EP8)
    )

    target_include_directories(PathTracerHeadless
        SYSTEM PRIVATE
            external/imgui
            external/imgui/backends
            external/ImGuizmo
            external/MikkTSpace
            external/tinyobjloader
            external/tinyply
            external/tinybvh
            external/stb
            "${PATH_TRACER_OIDN_INCLUDE_DIR}"
    )

    target_link_libraries(PathTracerHeadless
        PRIVATE
            "-framework Foundation"
            "-framework Metal"
            "-framework MetalKit"
            "-framework QuartzCore"
            "-framework AppKit"
            "-framework GameController"
            ${PATH_TRACER_OIDN_LIBS}
    )

    target_compile_definitions(PathTracerHeadless PRIVATE
        PATH_TRACER_ENABLE_OIDN=$<BOOL:${PATH_TRACER_OIDN_AVAILABLE}>
        PT_DEBUG_TOOLS=1
        PT_MNEE_SWRT_RAYS=$<BOOL:${PT_MNEE_SWRT_RAYS}>
        PT_MNEE_OCCLUSION_PARITY=$<BOOL:${PT_MNEE_OCCLUSION_PARITY}>
    )
endif()

if(PATH_TRACER_ENABLE_EMBREE)
    add_executable(EmbreeSmokeTest
        src/headless/EmbreeSmokeTest.cpp
    )
    target_include_directories(EmbreeSmokeTest PRIVATE include)
    target_link_libraries(EmbreeSmokeTest PRIVATE ${PATH_TRACER_EMBREE_TARGET})
    target_compile_definitions(EmbreeSmokeTest PRIVATE
        PT_DEBUG_TOOLS=$<BOOL:${PT_DEBUG_TOOLS}>
        PT_MNEE_SWRT_RAYS=$<BOOL:${PT_MNEE_SWRT_RAYS}>
        PT_MNEE_OCCLUSION_PARITY=$<BOOL:${PT_MNEE_OCCLUSION_PARITY}>
    )
    add_test(
        NAME embree_api_smoke
        COMMAND $<TARGET_FILE:EmbreeSmokeTest>
                --width=32
                --height=18
                --output=${CMAKE_BINARY_DIR}/embree_smoke.ppm
    )
    set_tests_properties(embree_api_smoke PROPERTIES
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    )

    if(NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
        target_compile_definitions(PathTracerHeadless PRIVATE PATH_TRACER_ENABLE_EMBREE=1)
        target_link_libraries(PathTracerHeadless PRIVATE ${PATH_TRACER_EMBREE_TARGET} ${PATH_TRACER_EMBREE_TBB_TARGET})
    endif()
endif()

if(NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    set_source_files_properties(
        src/main_headless.mm
        src/headless/MetalHeadlessRenderer.mm
        src/headless/EmbreeHeadlessRenderer.mm
        src/MetalRenderer.mm
        src/renderer/Accumulation.mm
        src/renderer/BvhBuilder.mm
        src/renderer/RenderLoop.mm
        src/renderer/SceneAccel.mm
        src/renderer/DenoiserContext.mm
        src/renderer/SceneResources.mm
        src/renderer/SettingsUtils.mm
        src/renderer/TransportMemoryAllocator.mm
        src/renderer/UIOverlay.mm
        PROPERTIES
            COMPILE_FLAGS "-fobjc-arc"
    )
endif()

if(STRICT)
    set(_STRICT_FLAGS -Wall -Wextra -Werror -Wshadow -Wconversion)
    foreach(_target PathTracer PathTracerHeadless PathTracerImport SharedClosuresTest FrameGapLogTest WavefrontQueueSizesTest)
        if(TARGET ${_target})
            target_compile_options(${_target} PRIVATE ${_STRICT_FLAGS})
        endif()
    endforeach()
    # STRICT checks our own code only. Vendored sources compiled into the targets above get -w, which
    # suppresses every warning in them; vendored headers stay quiet as SYSTEM include directories.
    set_property(SOURCE ${PATH_TRACER_IMGUI_SOURCES} external/ImGuizmo/ImGuizmo.cpp ${MIKKTSPACE_SOURCE}
                 APPEND PROPERTY COMPILE_OPTIONS -w)
endif()

if(NOT PATH_TRACER_BUILD_EMBREE_SMOKE_ONLY)
    # Copy shaders to build directory for headless executable
    add_custom_target(PathTracerHeadlessShaders
        COMMAND ${CMAKE_COMMAND} -E make_directory
            $<TARGET_FILE_DIR:PathTracerHeadless>/shaders
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/shaders
            $<TARGET_FILE_DIR:PathTracerHeadless>/shaders
        DEPENDS ${SHADER_SOURCES}
        COMMENT "Copying shaders next to PathTracerHeadless"
    )
    add_dependencies(PathTracerHeadless PathTracerHeadlessShaders)

    add_custom_command(TARGET PathTracerHeadless POST_BUILD
        ${HEADLESS_TARGET_ASSET_LINK}
        COMMENT "Linking scene assets next to PathTracerHeadless"
    )

    add_test(
        NAME bistro_full_smoke
        COMMAND $<TARGET_FILE:PathTracerHeadless>
                --scene=bistro_full
                --width=320
                --height=180
                --sppTotal=1
                --enableSoftwareRayTracing=1
                --output=${CMAKE_BINARY_DIR}/bistro_full_smoke.png
    )
    set_tests_properties(bistro_full_smoke PROPERTIES
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        SKIP_REGULAR_EXPRESSION "Metal is not supported|Failed to initialize headless Metal context"
    )
    if(NOT EXISTS "${ASSET_SOURCE_DIR}/bistro_full.scene")
        set_tests_properties(bistro_full_smoke PROPERTIES DISABLED TRUE)
    endif()

    add_executable(PathTracerImport
        src/main_import.mm
        src/import/ImportPipeline.mm
        src/import/TextureConverter.cpp
        include/import/ImportPipeline.h
        include/import/TextureConverter.h
        include/shared/DdsTexture.h
        include/shared/Ktx2Texture.h
    )

    target_include_directories(PathTracerImport
        PRIVATE
            include
    )

    target_include_directories(PathTracerImport
        SYSTEM PRIVATE
            external/stb
    )

    target_link_libraries(PathTracerImport
        PRIVATE
            "-framework Foundation"
            "-framework ImageIO"
            "-framework CoreGraphics"
    )

    target_compile_definitions(PathTracerImport PRIVATE
        PATH_TRACER_ENABLE_ASSIMP=$<BOOL:${PATH_TRACER_IMPORT_ASSIMP_ENABLED}>
        PATH_TRACER_IMPORT_VERSION="${PATH_TRACER_IMPORT_VERSION}"
        PATH_TRACER_GIT_HASH="${PATH_TRACER_GIT_HASH}"
    )

    if(PATH_TRACER_IMPORT_ASSIMP_ENABLED)
        if(TARGET assimp::assimp)
            target_link_libraries(PathTracerImport PRIVATE assimp::assimp)
        elseif(TARGET assimp)
            target_link_libraries(PathTracerImport PRIVATE assimp)
        else()
            target_link_libraries(PathTracerImport PRIVATE ${ASSIMP_LIBRARIES})
            target_include_directories(PathTracerImport SYSTEM PRIVATE ${ASSIMP_INCLUDE_DIRS})
        endif()
    endif()

    add_executable(PathTracerBistroAudit
        src/main_bistro_audit.cpp
        src/import/BistroMaterialAudit.cpp
        src/import/TextureConverter.cpp
        include/import/BistroMaterialAudit.h
        include/import/TextureConverter.h
        include/shared/DdsTexture.h
        include/shared/Ktx2Texture.h
    )

    target_include_directories(PathTracerBistroAudit
        PRIVATE
            include
    )

    target_include_directories(PathTracerBistroAudit
        SYSTEM PRIVATE
            external/stb
    )

    target_compile_definitions(PathTracerBistroAudit PRIVATE
        PATH_TRACER_ENABLE_ASSIMP=$<BOOL:${PATH_TRACER_IMPORT_ASSIMP_ENABLED}>
        PATH_TRACER_IMPORT_VERSION="${PATH_TRACER_IMPORT_VERSION}"
    )

    if(PATH_TRACER_IMPORT_ASSIMP_ENABLED)
        if(TARGET assimp::assimp)
            target_link_libraries(PathTracerBistroAudit PRIVATE assimp::assimp)
        elseif(TARGET assimp)
            target_link_libraries(PathTracerBistroAudit PRIVATE assimp)
        else()
            target_link_libraries(PathTracerBistroAudit PRIVATE ${ASSIMP_LIBRARIES})
            target_include_directories(PathTracerBistroAudit SYSTEM PRIVATE ${ASSIMP_INCLUDE_DIRS})
        endif()
    endif()

    set_source_files_properties(
        src/main_import.mm
        src/import/ImportPipeline.mm
        PROPERTIES
            COMPILE_FLAGS "-fobjc-arc"
    )

    # The golden image script is not part of every tree (the public release leaves it out), so M0_TESTS registers
    # the tests only when the script exists and says so when it does not.
    if(M0_TESTS AND NOT EXISTS "${CMAKE_SOURCE_DIR}/tests/tools/golden_test.sh")
        message(WARNING
            "M0_TESTS is ON but tests/tools/golden_test.sh is not in this tree. "
            "The golden image tests are not registered."
        )
    elseif(M0_TESTS)
        # Golden image tests
        add_test(
            NAME golden_image_test_generate_after
            COMMAND ${CMAKE_SOURCE_DIR}/tests/tools/golden_test.sh generate after
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        )

        add_test(
            NAME golden_image_test_compare
            COMMAND ${CMAKE_SOURCE_DIR}/tests/tools/golden_test.sh compare --verbose
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        )

        set_tests_properties(golden_image_test_compare PROPERTIES
            DEPENDS golden_image_test_generate_after
        )
    endif()
endif()
