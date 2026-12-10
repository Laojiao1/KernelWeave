import os
import shlex
import lit.formats

config.name = "KernelWeave"
config.test_format = lit.formats.ShTest(execute_external=True)
config.suffixes = [".mlir", ".td"]
config.excludes = ["Inputs"]
config.test_source_root = os.path.join(config.kw_source_root, "test")
config.test_exec_root = os.path.join(config.kw_build_root, "test")

llvm_bin = os.path.join(config.kw_llvm_root, "bin")
config.environment["PATH"] = llvm_bin + ":/usr/bin:/bin"
config.environment["TMPDIR"] = os.path.join(config.kw_build_root, "test")

tools = {
    "%kw_opt": os.path.join(config.kw_build_root, "bin", "kw-opt"),
    "%mlir_opt": os.path.join(llvm_bin, "mlir-opt"),
    "%mlir_translate": os.path.join(llvm_bin, "mlir-translate"),
    "%filecheck": os.path.join(llvm_bin, "FileCheck"),
    "%not": os.path.join(llvm_bin, "not"),
}
for token, path in tools.items():
    config.substitutions.append((token, shlex.quote(path)))