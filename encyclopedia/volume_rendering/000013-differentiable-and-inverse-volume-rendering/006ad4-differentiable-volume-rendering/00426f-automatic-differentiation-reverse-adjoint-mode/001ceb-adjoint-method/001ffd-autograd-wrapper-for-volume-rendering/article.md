# Autograd Wrapper for Volume Rendering

Also called: Python autograd wrapper for volume rendering, RenderEquation autograd function, Volume Render CuVol Backward (Python API), torch.autograd.Function wrapper, torch.autograd.Function wrapper for volume rendering

## Overview
The Autograd Wrapper for Volume Rendering is a Python module that implements a `torch.autograd.Function` to bridge PyTorch's automatic differentiation engine with low-level C++/CUDA volume rendering kernels [S3, unofficial]. It solves the problem of integrating differentiable volume rendering into a PyTorch training loop by managing the forward pass, saving necessary intermediate state for the backward pass, and dispatching the appropriate CUDA kernels based on gradient requirements [S3, unofficial]. It sets itself apart from raw C++/CUDA implementations by providing a Pythonic API that leverages PyTorch's `torch.autograd` ecosystem [S3, unofficial]. It avoids the overhead of JIT compilation and intermediate memory materialization associated with pure AD frameworks by routing directly to optimized C++/CUDA ops [S3, unofficial][S4].

## How it works
The wrapper is implemented in the Python module `fvdb/_volume_render.py` and exposes a class `_VolumeRenderFn` that inherits from `torch.autograd.Function` [S3, unofficial]. It relies on C++ public API functions `fvdb::volumeRenderForward` and `fvdb::volumeRenderBackward` exposed in `FVDB.h` and bound to Python as `_fvdb_cpp.volume_render_fwd` and `_fvdb_cpp.volume_render_bwd` via `src/python/Bindings.cpp` [S3, unofficial].

### Inputs and Outputs
**Forward Inputs:**
- `base_color`: Tensor of base colors.
- `roughness`: Tensor of roughness values.
- `metallic`: Tensor of metallic values.
- `normals`: Tensor of surface normals.
- `viewdirs`: Tensor of view directions.
- `incidents_shs`: Tensor of incident spherical harmonics.
- `direct_shs`: Tensor of direct spherical harmonics.
- `visibility_shs`: Tensor of visibility spherical harmonics.
- `sample_num`: Integer or tensor specifying the number of samples.
- `is_training`: Boolean flag indicating training mode.
- `debug`: Boolean flag for debug output [S1, unofficial].

**Forward Outputs:**
- `pbr`: Physically Based Rendering result.
- `incident_dirs`: Incident directions.
- `diffuse_light`: Diffuse light component [S1, unofficial].

**Backward Inputs:**
- Gradients of the loss with respect to `pbr`, `incident_dirs`, and `diffuse_light` [S2, unofficial].

**Backward Outputs:**
- Gradients with respect to all forward inputs (`base_color`, `roughness`, `metallic`, `normals`, `viewdirs`, `incidents_shs`, `direct_shs`, `visibility_shs`, `sample_num`, `is_training`, `debug`) [S1, unofficial]. Unused inputs return `None` [S1, unofficial].

### Data Structures
- **Context (`ctx`):** Stores tensors required for the backward pass. Specifically, it saves `sample_num`, `debug`, and all input tensors except `diffuse_light` [S1, unofficial].
- **C++ API:** `fvdb::volumeRenderForward` and `fvdb::volumeRenderBackward` handle the core computation [S3, unofficial]. The backward kernel is launched with `Q * WARP_SIZE` rays, `TRACE_RAY_BKWD_CUDA_THREADS` per block, and `grad_out_is_rgb=false` [S2, unofficial].

### Steps
1. **Forward Pass:** Call `_C.render_equation_forward` with the input tensors (`base_color`, `roughness`, `metallic`, `normals`, `viewdirs`, `incidents_shs`, `direct_shs`, `visibility_shs`, `sample_num`, `is_training`, `debug`) [S1, unofficial]. Return `pbr`, `incident_dirs`, and `diffuse_light` [S1, unofficial]. Save `sample_num`, `debug`, and all input tensors except `diffuse_light` to `ctx` for the backward pass [S1, unofficial].
2. **Gradient Check:** Check if gradients are enabled and if at least one differentiable input has `requires_grad=True` [S3, unofficial]. If gradients are not required, call `_fvdb_cpp.volume_render_fwd(..., needs_backward=False)` directly and return size-0 placeholders for `depth`, `ws`, and `total_samples` [S3, unofficial]. This is the inference fast path.
3. **Backward Pass (if gradients required):** If background rendering is used, allocate `log_transmit` and `accum` tensors [S2, unofficial]. If background is used, launch `render_background_backward_kernel` with `Q` rays, `TRACE_RAY_BG_CUDA_THREADS` per block, and `grad_out_is_rgb=false` [S2, unofficial]. Call `_VolumeRenderFn.apply` which invokes the CUDA forward with `needsBackward=true` and executes the backward kernel [S2, unofficial]. Retrieve saved tensors from `ctx` [S1, unofficial]. Compute gradients via `_C.render_equation_backward` [S1, unofficial]. Handle `None` gradients for outputs by coercing them into zero tensors with matching shape, dtype, and device [S3, unofficial]. Return a tuple of gradients matching the forward inputs, padding with `None` for unused inputs [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
from fvdb import _fvdb_cpp

def _coerce_none(tensor, ref_tensor):
    """Convert None gradients to zero tensors with matching shape, dtype, and device."""
    if tensor is None:
        return torch.zeros_like(ref_tensor, requires_grad=False)
    return tensor

class _VolumeRenderFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base_color, roughness, metallic, normals, viewdirs, 
                incidents_shs, direct_shs, visibility_shs, sample_num, 
                is_training, debug):
        # Call C++ forward pass
        pbr, incident_dirs, diffuse_light = _fvdb_cpp.volume_render_fwd(
            base_color, roughness, metallic, normals, viewdirs,
            incidents_shs, direct_shs, visibility_shs, sample_num,
            is_training, debug, needs_backward=False
        )
        
        # Save tensors for backward pass
        ctx.save_for_backward(
            base_color, roughness, metallic, normals, viewdirs,
            incidents_shs, direct_shs, visibility_shs
        )
        ctx.sample_num = sample_num
        ctx.debug = debug
        ctx.is_training = is_training
        
        return pbr, incident_dirs, diffuse_light

    @staticmethod
    def backward(ctx, grad_pbr, grad_incident_dirs, grad_diffuse_light):
        # Handle None gradients by coercing to zero tensors
        grad_pbr = _coerce_none(grad_pbr, grad_pbr)
        grad_incident_dirs = _coerce_none(grad_incident_dirs, grad_incident_dirs)
        grad_diffuse_light = _coerce_none(grad_diffuse_light, grad_diffuse_light)
        
        # Retrieve saved tensors
        base_color, roughness, metallic, normals, viewdirs, \
        incidents_shs, direct_shs, visibility_shs = ctx.saved_tensors
        
        # Call C++ backward pass
        grad_base_color, grad_roughness, grad_metallic, grad_normals, \
        grad_viewdirs, grad_incidents_shs, grad_direct_shs, grad_visibility_shs = \
            _fvdb_cpp.volume_render_bwd(
                base_color, roughness, metallic, normals, viewdirs,
                incidents_shs, direct_shs, visibility_shs,
                grad_pbr, grad_incident_dirs, grad_diffuse_light,
                ctx.sample_num, ctx.debug, ctx.is_training
            )
        
        # Return gradients for all inputs, None for unused
        return (grad_base_color, grad_roughness, grad_metallic, grad_normals,
                grad_viewdirs, grad_incidents_shs, grad_direct_shs, 
                grad_visibility_shs, None, None, None)

def volume_render(base_color, roughness, metallic, normals, viewdirs, 
                  incidents_shs, direct_shs, visibility_shs, sample_num, 
                  is_training, debug):
    # Check if gradients are required for any differentiable input
    requires_grad = any(x.requires_grad for x in [base_color, roughness, metallic, 
                                                  normals, viewdirs, incidents_shs, 
                                                  direct_shs, visibility_shs])
    
    if not requires_grad:
        # Inference fast path
        pbr, incident_dirs, diffuse_light = _fvdb_cpp.volume_render_fwd(
            base_color, roughness, metallic, normals, viewdirs,
            incidents_shs, direct_shs, visibility_shs, sample_num,
            is_training, debug, needs_backward=False
        )
        # Return size-0 placeholders for depth, ws, total_samples
        empty = torch.tensor([], dtype=base_color.dtype, device=base_color.device)
        return pbr, incident_dirs, diffuse_light, empty, empty, empty
    
    # Training path with autograd
    return _VolumeRenderFn.apply(base_color, roughness, metallic, normals, viewdirs, 
                                 incidents_shs, direct_shs, visibility_shs, sample_num, 
                                 is_training, debug)
```

### Parameters
- `sample_num`: Number of samples per ray [S1, unofficial].
- `is_training`: Boolean flag. `True` for training, `False` for inference [S1, unofficial].
- `debug`: Boolean flag. `True` for debug output, `False` otherwise [S1, unofficial].

### Edge Cases and Pitfalls
- **Inference Fast Path:** The inference fast path returns size-0 placeholders for `depth`, `ws`, and `total_samples` [S3, unofficial]. Callers consuming only `rgb` and `opacity` are observationally equivalent, but tests asserting `ws`/`total_samples` must force the backward-aware path [S3, unofficial].
- **None Gradients:** The backward method must handle `None` gradients for outputs by coercing them into zero tensors with matching shape, dtype, and device [S3, unofficial].

## Subtopics

### [Differentiable Adaptive Stepsize Rendering](2194-differentiable-adaptive-stepsize-rendering.md)
Differentiable Adaptive Stepsize Rendering is a PyTorch `torch.autograd.Function` that computes the forward pass of adaptive stepsize volume rendering and approximates the backward pass using finite differences to enable gradient-based optimization of stepsize maps. It replaces the C++ autograd layer by routing between forward and backward C++ operations while handling gradient requirements.

### [PyTorch Interface](2902-pytorch-interface.md)
The PyTorch Interface is a Python module that wraps Taichi volume rendering kernels, managing fields and buffers to facilitate forward and backward passes for differentiable volume rendering. It serves as the bridge between PyTorch tensors and the underlying Taichi computation graph, enabling automatic differentiation through the volume rendering process. Unlike raw C++/CUDA implementations, this interface leverages PyTorch's `torch.autograd` ecosystem while offloading the heavy numerical computation to Taichi, which is particularly suited for GPU-accelerated scientific computing. It is distinct from the C++/CUDA Implementation of Moment Bounds by providing a higher-level Pythonic API and from the Autograd Wrapper by specifically integrating Taichi's data-oriented parallel programming model.

### [C++/CUDA Implementation of Moment Bounds](8857-c-cuda-implementation-of-moment-bounds.md)
A hand-written C++/CUDA implementation of the primal (forward) and adjoint (backward) algorithms for computing moment bounds, designed to avoid the overhead of automatic differentiation (AD) graph traversal and JIT compilation limitations. Unlike AD-based approaches, it generates highly optimized code by knowing the floating-point type and moment order $n$ at compile time.

### [LiLU (Learned Implicit Local Uniformity) Constraint](23435-lilu-learned-implicit-local-uniformity-constraint.md)
LiLU is a custom PyTorch `torch.autograd.Function` that enforces boundary conditions on input tensors by zeroing out elements less than or equal to zero in the forward pass. It differs from standard thresholding by selectively blocking positive upstream gradients at these boundary locations during backpropagation, assuming a loss minimization context.

### C++ Adjoint Implementation
- **Step:** Implement primal and adjoint algorithms entirely in C++, depending only on a small subset of the standard library [S4].
- **Parameter:** Floating point type and $n$ are known at compile time to generate highly optimized code [S4].
- **Comparison:** Avoids automatic differentiation frameworks like PyTorch which materialize intermediate results in memory and invoke dedicated kernels with launch overhead [S4].

### CorrSampler
- **Definition:** A custom autograd function wrapping a C++ extension `corr_sampler` for forward and backward passes of correlation sampling [S5, unofficial].
- **Step:** Forward pass: Save `volume` and `coords`. Call `corr_sampler.forward(volume, coords, radius)` to get `corr` [S5, unofficial]. Backward pass: Retrieve saved tensors. Call `corr_sampler.backward(volume, coords, grad_output, radius)` to get `grad_volume` [S5, unofficial].

### UnpackData
- **Definition:** Unpacks contiguous data of shape (all_samples, D) back to per-ray data of shape (n_rays, n_samples, D) using packed_info. Custom PyTorch autograd function for unpacking data with a custom backward pass that reconstructs the mask [S6, unofficial].
- **Step:** Validate packed_info shape and data shape (2D) [S6, unofficial]. If n_samples is None, infer it from `packed_info[:, 1].max().item()` [S6, unofficial]. Apply custom autograd function `_UnpackData.apply(packed_info, data, n_samples)` [S6, unofficial]. Forward: Ensure inputs are contiguous. If gradient needed for data, save packed_info and n_samples to context [S6, unofficial]. Forward: Call CUDA kernel `_C.unpack_data(packed_info, data, n_samples)` [S6, unofficial]. Backward: Retrieve saved packed_info and n_samples [S6, unofficial]. Backward: Generate mask from packed_info using CUDA kernel `_C.unpack_info_to_mask` [S6, unofficial]. Backward: Filter gradient tensor using mask and return it as the gradient for data [S6, unofficial].

## Operating characteristics
- **Measured Performance:** The runtime dropped from 60.7% to 27.1% after optimizing the volume render and moving its autograd layer to Python, handing the "top bottleneck" title to sample_trilinear [S3, unofficial].

## Background
The Autograd Wrapper for Volume Rendering was developed as part of the fvdb-core project to optimize volume rendering performance and integrate it with PyTorch's automatic differentiation [S3, unofficial]. It replaces the C++ autograd layer with a Python `torch.autograd.Function` wrapper to reduce overhead and improve performance [S3, unofficial]. The method builds on the Adjoint Method for computing gradients of the rendering loss [Adjoint Method](789-adjoint-method.md).

## Sources
[S1] ldyken53/VEG, https://github.com/ldyken53/VEG, fetched 2026-10-26 (unofficial)
[S2] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S3] Optimizations for `volume_render` and move its autograd layer to Python, https://github.com/openvdb/fvdb-core/pull/640, fetched 2026-10-27 (unofficial)
[S4] Moment Bounds are Differentiable: Efficiently Approximating Measures in Inverse Rendering, https://doi.org/10.1145/3730899, fetched 2026-10-27
[S5] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S6] dehezhang2/RISE-SDF, https://github.com/dehezhang2/RISE-SDF, fetched 2026-10-27 (unofficial)
