# CUDA Matrix Multiplication: From First Kernel to Roofline

This project implements and measures four square-matrix multiplication paths:

1. a plain C++ triple-loop CPU baseline;
2. a naive CUDA kernel where one thread computes one output element;
3. a custom 32 × 32 shared-memory tiled CUDA kernel;
4. NVIDIA cuBLAS SGEMM.

It also exports the tiled kernel through a Windows DLL, replaces every forward
and backward matrix multiplication in a copied 784-128-64-10 NumPy MNIST
network, measures real training, and contains an Nsight Compute roofline
pipeline. The original `D:\Documents\nn-from-scratch` project is never modified.

The detailed derivations, measured results, limitations, verification checklist,
and interview preparation are in [ARCHITECTURE.md](ARCHITECTURE.md). The
requirement-by-requirement evidence is in
[COMPLETION_AUDIT.md](COMPLETION_AUDIT.md).

## Measured headline results

All values below were measured on July 23, 2026 on the local RTX 3050 Laptop
GPU. GPU benchmark times are kernel-only CUDA-event averages.

| N | CPU | naive CUDA | tiled CUDA | cuBLAS | tiled / cuBLAS throughput |
|---:|---:|---:|---:|---:|---:|
| 256 | 8.844 ms | 0.092 ms | 0.072 ms | 0.029 ms | 40.21% |
| 1024 | 605.756 ms | 6.065 ms | 4.171 ms | 0.454 ms | 10.88% |
| 4096 | 36,689.226 ms | 324.418 ms | 249.851 ms | 36.089 ms | 14.44% |

The full three-epoch, 60,000-example MNIST comparison measured 0.554 seconds
per epoch with NumPy and 3.342 seconds with the custom CUDA binding. That is a
0.166× "speedup," or a 6.04× slowdown. This is an important honest result:
these layer matrices are small, while the deliberately transparent `ctypes`
bridge performs allocation and PCIe transfers on every call.

## Build and run

Open PowerShell in the project root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\build.ps1
.\scripts\run_benchmarks.ps1
python .\scripts\verify_correctness.py
python -m pytest -q
```

The build script discovers CUDA and Visual Studio automatically. It targets
compute capability 8.6 (`sm_86`) and produces:

- `build\matmul_benchmark.exe`
- `build\cuda_matmul.dll`

Run the real training comparison:

```powershell
python .\nn_integration\benchmark_training.py --epochs 3 --no-download
```

The copied MNIST gzip files are intentionally ignored by Git. If
`nn_integration\data` is absent, omit `--no-download` to fetch them or copy the
four gzip files from the original project's `data` directory.

## Nsight Compute roofline

The measured N=4096 roofline points are:

| Kernel | FP32 throughput | DRAM bandwidth | arithmetic intensity | classification |
|---|---:|---:|---:|---|
| naive | 355.98 GFLOP/s | 25.68 GB/s | 13.863 FLOP/B | memory-bound |
| tiled | 443.24 GFLOP/s | 29.67 GB/s | 14.940 FLOP/B | memory-bound |

The GPU ridge point is 31.995 FLOP/byte. The plot and raw/parsed measurements
are in `results\roofline.png`, `roofline_results.json`, and the two
`ncu_*.ncu-rep` reports.

To reproduce them:

```powershell
.\scripts\profile_roofline.ps1
```

If the local driver reports `ERR_NVGPUCTRPERM`, use the NVIDIA App:

1. Open **System > Advanced > Developer > Manage GPU Performance Counters**.
2. Select **Allow access to the GPU performance counters by all users**.
3. Re-run the command.

Alternatively, run PowerShell as Administrator for the profiling command only.
The script captures both kernels, parses FP32 instruction and DRAM-byte
counters, classifies each point, and writes CSV, JSON, and a PNG plot.

For a session-only UAC prompt without changing the persistent NVIDIA setting:

```powershell
.\scripts\profile_roofline_as_admin.ps1
```

## Repository map

```text
include/                    CUDA launch and DLL APIs
src/matmul_kernels.cu       naive and tiled kernels
src/benchmark.cu            CPU/CUDA/cuBLAS benchmark and correctness checks
src/python_binding.cpp      host-array ctypes bridge
nn_integration/             copied and CUDA-integrated MNIST network
scripts/build.ps1           standalone Windows build
scripts/run_benchmarks.ps1  reproducible core benchmark
scripts/profile_roofline.ps1 Nsight Compute collection
scripts/roofline_analysis.py counter parser and roofline plot
scripts/verify_correctness.py element-by-element NumPy comparison
tests/                      backend, integration, and parser tests
results/                    measured machine-readable results
```
