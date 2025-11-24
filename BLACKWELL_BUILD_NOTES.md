# Blackwell / CUDA 12.8 Build Notes

These are the exact steps we used to get the optional CUDA extensions (`cc_torch` and `torch_generic_nms`) compiling on Windows with CUDA 12.8 and PyTorch 2.9/`sm_120`.

## 1. Launch the correct PowerShell

All compilation must run from the Visual Studio x64 developer shell so that MSVC, CMake, Ninja, and CUDA agree on the toolchain.

```powershell
& "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64
# (or, if you installed VS Build Tools, change the root path accordingly)
conda activate sam3-compile
```

Verify the toolchain before building:

```powershell
where cl
where ninja
nvcc --version
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())
PY
```

For Blackwell you should see `torch 2.9.x`, `cuda 12.8`, and `sm_120` in the arch list.

## 2. Apply the `USE_CUDA` build flag (already committed)

Both extension setup scripts now define `USE_CUDA` for MSVC and NVCC:

- `cc_torch/setup.py`
- `torch_generic_nms/setup.py`

This avoids the Windows CPU code path in `torch/csrc/dynamo/compiled_autograd.h` that previously caused the `std` ambiguity and `_addcarry_u64` errors. No additional edits are required; just make sure you are on this branch when building.

## 3. Build from the local clones

We keep the upstream projects nested under `custom_nodes/ComfyUI-SAM3/cc_torch` and `custom_nodes/ComfyUI-SAM3/torch_generic_nms`. To produce wheels (or editable installs), run:

```powershell
# cc_torch
cd custom_nodes/ComfyUI-SAM3/cc_torch
rmdir /s /q build dist 2>$null
python setup.py bdist_wheel
pip install --force-reinstall dist\cc_torch-*.whl

# torch_generic_nms
cd ..\torch_generic_nms
rmdir /s /q build dist 2>$null
python setup.py bdist_wheel
pip install --force-reinstall dist\torch_generic_nms-*.whl
```

The `dist/` folder now contains reusable wheels that can be installed on other machines with the same CUDA / PyTorch stack.

## 4. Sanity checks

After installation, confirm both extensions load under Python:

```powershell
python - <<'PY'
import torch, cc_torch
from torch_generic_nms import nms_gpu
print("cc_torch:", cc_torch.__file__)
print("torch_generic_nms:", nms_gpu.__module__)
print("CUDA available?", torch.cuda.is_available())
PY
```

If this succeeds, `speedup.py` / `speedup_blackwell.py` can skip recompilation and will pick up the installed wheels automatically.

