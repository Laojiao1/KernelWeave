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

# 1.1 TableGen/ODS 生成 kw 方言 4 份 .inc（输出到构建目录，不污染源码目录）
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include/KernelWeave/Dialect/KW")

set(LLVM_TARGET_DEFINITIONS include/KernelWeave/Dialect/KW/KWDialect.td)
mlir_tablegen(include/KernelWeave/Dialect/KW/KWDialect.h.inc -gen-dialect-decls -dialect=kw
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})
mlir_tablegen(include/KernelWeave/Dialect/KW/KWDialect.cpp.inc -gen-dialect-defs -dialect=kw
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})

set(LLVM_TARGET_DEFINITIONS include/KernelWeave/Dialect/KW/KWOps.td)
mlir_tablegen(include/KernelWeave/Dialect/KW/KWOps.h.inc -gen-op-decls
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})
mlir_tablegen(include/KernelWeave/Dialect/KW/KWOps.cpp.inc -gen-op-defs
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})

add_public_tablegen_target(KWOpsIncGen)

# 1.2 TableGen/ODS 生成 kw_rt 方言 6 份 .inc（Dialect 2 份 + Types 2 份 + Ops 2 份）
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include/KernelWeave/Dialect/KWRT")

set(LLVM_TARGET_DEFINITIONS include/KernelWeave/Dialect/KWRT/KWRTDialect.td)
mlir_tablegen(include/KernelWeave/Dialect/KWRT/KWRTDialect.h.inc -gen-dialect-decls -dialect=kw_rt
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})
mlir_tablegen(include/KernelWeave/Dialect/KWRT/KWRTDialect.cpp.inc -gen-dialect-defs -dialect=kw_rt
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})

set(LLVM_TARGET_DEFINITIONS include/KernelWeave/Dialect/KWRT/KWRTTypes.td)
mlir_tablegen(include/KernelWeave/Dialect/KWRT/KWRTTypes.h.inc -gen-typedef-decls -typedefs-dialect=kw_rt
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})
mlir_tablegen(include/KernelWeave/Dialect/KWRT/KWRTTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=kw_rt
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})

set(LLVM_TARGET_DEFINITIONS include/KernelWeave/Dialect/KWRT/KWRTOps.td)
mlir_tablegen(include/KernelWeave/Dialect/KWRT/KWRTOps.h.inc -gen-op-decls
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})
mlir_tablegen(include/KernelWeave/Dialect/KWRT/KWRTOps.cpp.inc -gen-op-defs
	EXTRA_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" ${MLIR_INCLUDE_DIRS})

add_public_tablegen_target(KWRTOpsIncGen)

# 2.1 KWDialect 静态库
add_library(KWDialect STATIC
	lib/Dialect/KW/KWDialect.cpp
	lib/Dialect/KW/KWOps.cpp
)
add_dependencies(KWDialect KWOpsIncGen)
target_include_directories(KWDialect PUBLIC
	"${CMAKE_CURRENT_SOURCE_DIR}/include"
	"${CMAKE_BINARY_DIR}/include"
)
target_include_directories(KWDialect SYSTEM PRIVATE
	${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS}
)
llvm_update_compile_flags(KWDialect)
target_link_libraries(KWDialect PUBLIC
	MLIRIR
	MLIRBytecodeOpInterface
	MLIRSideEffectInterfaces
)

# 2.2 KWRTDialect 静态库
add_library(KWRTDialect STATIC
	lib/Dialect/KWRT/KWRTDialect.cpp
	lib/Dialect/KWRT/KWRTOps.cpp
)
add_dependencies(KWRTDialect KWRTOpsIncGen)
target_include_directories(KWRTDialect PUBLIC
	"${CMAKE_CURRENT_SOURCE_DIR}/include"
	"${CMAKE_BINARY_DIR}/include"
)
target_include_directories(KWRTDialect SYSTEM PRIVATE
	${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS}
)
llvm_update_compile_flags(KWRTDialect)
target_link_libraries(KWRTDialect PUBLIC
	MLIRIR
	MLIRBytecodeOpInterface
)

# 3. KWTransforms 静态库
add_library(KWTransforms STATIC
	lib/Transforms/VerifyGraphPass.cpp
	lib/Transforms/PrepackWeightsPass.cpp
	lib/Transforms/FuseBiasReluPass.cpp
	lib/Transforms/FuseBiasReluCastPass.cpp
	lib/Transforms/FuseSiluMulPass.cpp
	lib/Transforms/DispatchGemmPass.cpp
	lib/Transforms/LowerKWToKWRTPass.cpp
	lib/Transforms/PlanMemoryPass.cpp
	lib/Transforms/LowerKWRTToLLVMPass.cpp
)
add_dependencies(KWTransforms KWOpsIncGen KWRTOpsIncGen)
target_include_directories(KWTransforms PUBLIC
	"${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(KWTransforms SYSTEM PRIVATE
	${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS}
)
llvm_update_compile_flags(KWTransforms)
target_link_libraries(KWTransforms PUBLIC
	KWDialect
	MLIRPass
	MLIRFuncDialect
	KWRTDialect
	MLIRTransformUtils
	MLIRArithDialect
	MLIRLLVMDialect
)

# 4. kw-opt 驱动工具
add_executable(kw-opt tools/kw-opt/kw-opt.cpp)
add_dependencies(kw-opt KWOpsIncGen KWRTOpsIncGen)
target_include_directories(kw-opt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(kw-opt SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
llvm_update_compile_flags(kw-opt)
target_link_libraries(kw-opt PRIVATE
	KWDialect
	KWTransforms
	MLIROptLib
	MLIRTransforms
	MLIRArithDialect
	MLIRFuncDialect
	MLIRTensorDialect
	MLIRLLVMDialect
	KWRTDialect
)

# 5. lit + FileCheck 自动化测试目标 check-kw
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