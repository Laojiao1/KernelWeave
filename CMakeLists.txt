cmake_minimum_required(VERSION 3.20)
project(KernelWeave LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

find_package(MLIR REQUIRED CONFIG)
if(NOT LLVM_PACKAGE_VERSION VERSION_EQUAL "18.1.8")
    message(FATAL_ERROR "KernelWeave expects LLVM/MLIR 18.1.8")
endif()

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

add_definitions(${LLVM_DEFINITIONS})

# V1.1 先构建空壳 kw-opt，后续 V1.2/V1.3 在此接入 KWDialect、KWRTDialect 与 KWTransforms。
add_executable(kw-opt tools/kw-opt/kw-opt.cpp)
target_include_directories(kw-opt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(kw-opt SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
llvm_update_compile_flags(kw-opt)
target_link_libraries(kw-opt PRIVATE
    MLIROptLib
    MLIRArithDialect
    MLIRFuncDialect
    MLIRTensorDialect
    MLIRLLVMDialect
)

# 接入 lit + FileCheck 自动化测试目标 check-kw
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(KW_LLVM_ROOT "/usr/lib/llvm-18")
set(KW_LIT "${KW_LLVM_ROOT}/build/utils/lit/lit.py")
if(NOT EXISTS "${KW_LIT}")
    message(FATAL_ERROR "Missing packaged lit entry: ${KW_LIT}")
endif()

file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/test")
configure_file(test/lit.site.cfg.py.in "${CMAKE_BINARY_DIR}/test/lit.site.cfg.py" @ONLY)

add_custom_target(check-kw
    COMMAND "${Python3_EXECUTABLE}" "${KW_LIT}" -v "${CMAKE_BINARY_DIR}/test"
    DEPENDS kw-opt
    USES_TERMINAL)