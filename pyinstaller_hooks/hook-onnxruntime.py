"""Bundle the CPU ONNX Runtime and leave the CUDA and TensorRT providers out.

Those providers look for a CUDA toolkit that CloneWiper does not use. The
embedding check creates its session with CPUExecutionProvider only.
"""
from PyInstaller.utils.hooks import collect_dynamic_libs

_SKIPPED_PROVIDERS = (
    "onnxruntime_providers_cuda",
    "onnxruntime_providers_tensorrt",
)

binaries = []
for dest_name, src_name in collect_dynamic_libs("onnxruntime"):
    normalized = dest_name.replace("\\", "/").lower()
    if any(provider in normalized for provider in _SKIPPED_PROVIDERS):
        continue
    binaries.append((dest_name, src_name))
