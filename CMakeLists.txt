
cmake_minimum_required(VERSION 3.19)

project(MatrixLabYellow LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# QT 6 CONFIGURATION
# ============================================================

find_package(Qt6 6.5 REQUIRED COMPONENTS Core Widgets)

qt_standard_project_setup()

# ============================================================
# CREATE QT EXECUTABLE
# ============================================================

qt_add_executable(MatrixLabYellow WIN32
    main.cpp
    matrix_algorithms.h
)

target_link_libraries(MatrixLabYellow PRIVATE
    Qt6::Core
    Qt6::Widgets
)

# ============================================================
# CUDA 13.5 / RTX 5060 CONFIGURATION
# ============================================================

# CUDA is compiled separately into a DLL using NVIDIA nvcc
# and the MSVC compiler. Qt loads the DLL at runtime.

if(WIN32)

    set(CUDA_NVCC_DEFAULT
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5/bin/nvcc.exe"
    )

    set(CUDA_NVCC
        "${CUDA_NVCC_DEFAULT}"
        CACHE FILEPATH "Path to CUDA nvcc.exe"
    )

    set(CUDA_ARCH "sm_120"
        CACHE STRING "CUDA GPU architecture"
    )

    if(NOT EXISTS "${CUDA_NVCC}")
        message(FATAL_ERROR
            "CUDA compiler not found at ${CUDA_NVCC}"
        )
    endif()

    # ========================================================
    # MSVC COMPILER
    # ========================================================

    set(MSVC_ROOT
        "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC"
        CACHE PATH "MSVC toolset root"
    )

    file(GLOB MSVC_VERSIONS
        LIST_DIRECTORIES true
        "${MSVC_ROOT}/*"
    )

    if(NOT MSVC_VERSIONS)
        message(FATAL_ERROR
            "No MSVC compiler versions found in ${MSVC_ROOT}"
        )
    endif()

    list(SORT MSVC_VERSIONS
        COMPARE NATURAL
        ORDER DESCENDING
    )

    list(GET MSVC_VERSIONS 0 MSVC_VERSION_DIR)

    set(MSVC_BIN
        "${MSVC_VERSION_DIR}/bin/Hostx64/x64"
    )

    if(NOT EXISTS "${MSVC_BIN}/cl.exe")
        message(FATAL_ERROR
            "MSVC cl.exe not found in ${MSVC_BIN}"
        )
    endif()

    # ========================================================
    # CUDA SOURCE AND DLL
    # ========================================================

    set(CUDA_SOURCE
        "${CMAKE_CURRENT_SOURCE_DIR}/matrix_cuda.cu"
    )

    set(CUDA_DLL
        "${CMAKE_CURRENT_BINARY_DIR}/matrix_cuda.dll"
    )

    add_custom_command(
        OUTPUT "${CUDA_DLL}"

        COMMAND "${CUDA_NVCC}"
            -std=c++17
            -arch=${CUDA_ARCH}
            -ccbin "${MSVC_BIN}"
            -shared
            "${CUDA_SOURCE}"
            -o "${CUDA_DLL}"

        DEPENDS "${CUDA_SOURCE}"

        COMMENT "Building CUDA DLL for RTX 5060"

        VERBATIM
    )

    # ========================================================
    # CUDA BUILD TARGET
    # ========================================================

    add_custom_target(MatrixLabYellowCUDA
        ALL
        DEPENDS "${CUDA_DLL}"
    )

    add_dependencies(
        MatrixLabYellow
        MatrixLabYellowCUDA
    )

    # ========================================================
    # COPY CUDA DLL TO QT EXECUTABLE FOLDER
    # ========================================================

    add_custom_command(
        TARGET MatrixLabYellow
        POST_BUILD

        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CUDA_DLL}"
            "$<TARGET_FILE_DIR:MatrixLabYellow>/matrix_cuda.dll"

        VERBATIM
    )

endif()

# ============================================================
# COPY SOURCE FILES FOR QT SOURCE VIEWER
# ============================================================

foreach(SOURCE_NAME
    matrix_algorithms.h
    matrix_cuda.cu
)

    add_custom_command(
        TARGET MatrixLabYellow
        POST_BUILD

        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE_NAME}"
            "$<TARGET_FILE_DIR:MatrixLabYellow>/${SOURCE_NAME}"

        VERBATIM
    )

endforeach()

# ============================================================
# OPTIONAL BACKGROUND IMAGE
# ============================================================

if(EXISTS
    "${CMAKE_CURRENT_SOURCE_DIR}/matrix_background.png"
)

    add_custom_command(
        TARGET MatrixLabYellow
        POST_BUILD

        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/matrix_background.png"
            "$<TARGET_FILE_DIR:MatrixLabYellow>/matrix_background.png"

        VERBATIM
    )

endif()

# ============================================================
# INSTALLATION
# ============================================================

include(GNUInstallDirs)

install(
    TARGETS MatrixLabYellow
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

qt_generate_deploy_app_script(
    TARGET MatrixLabYellow
    OUTPUT_SCRIPT deploy_script
    NO_UNSUPPORTED_PLATFORM_ERROR
)

install(SCRIPT ${deploy_script})

# ============================================================
# OPTIONAL CPU AND CUDA TEST PROGRAMS
# ============================================================

option(
    MATRIXLAB_BUILD_TESTS
    "Build CPU and CUDA result verification utilities"
    OFF
)

if(MATRIXLAB_BUILD_TESTS)

    # CPU TEST
    add_executable(MatrixLabTestCPU
        test_cpu.cpp
        matrix_algorithms.h
    )

    # CUDA TEST
    if(WIN32)

        add_executable(MatrixLabTestCUDA
            test_cuda.cpp
        )

        add_dependencies(
            MatrixLabTestCUDA
            MatrixLabYellowCUDA
        )

        add_custom_command(
            TARGET MatrixLabTestCUDA
            POST_BUILD

            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${CUDA_DLL}"
                "$<TARGET_FILE_DIR:MatrixLabTestCUDA>/matrix_cuda.dll"

            VERBATIM
        )

    endif()

endif()
