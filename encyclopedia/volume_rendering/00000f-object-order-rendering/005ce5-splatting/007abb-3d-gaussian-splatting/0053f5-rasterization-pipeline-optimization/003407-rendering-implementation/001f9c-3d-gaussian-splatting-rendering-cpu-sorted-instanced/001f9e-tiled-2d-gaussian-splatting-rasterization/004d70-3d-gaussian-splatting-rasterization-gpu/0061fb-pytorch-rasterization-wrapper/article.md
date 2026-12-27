# PyTorch Rasterization Wrapper

Also called: GaussianRasterizer Wrapper, PyTorch Autograd Rasterizer Wrapper

## Overview
The PyTorch Rasterization Wrapper is a `torch.autograd.Function` that bridges Python and a C++ rasterization kernel for 3D Gaussian Splatting [S1, unofficial]. It handles the construction of argument tuples for the forward and backward passes, manages buffer persistence, and optionally supports debug mode by copying arguments to the CPU [S1, unofficial]. It serves as the Python-facing interface for the underlying GPU-accelerated rasterizer [S1, unofficial].

## How it works
**Inputs:**
- `means3D`: Tensor of shape $(N, 3)$, 3D Gaussian means [S1, unofficial].
- `opacities`: Tensor of shape $(N, 1)$, Gaussian opacities [S1, unofficial].
- `scales`: Tensor of shape $(N, 3)$, Gaussian scales [S1, unofficial].
- `rotations`: Tensor of shape $(N, 4)$, Gaussian rotations (quaternions) [S1, unofficial].
- `raster_settings`: Object containing `scale_modifier`, `cov3Ds_precomp`, `viewmatrix`, `projmatrix`, `tanfovx`, `tanfovy`, `image_height`, `image_width`, `campos`, `prefiltered`, `mode`, and `debug` flags [S1, unofficial].
- `grad_out_color`: Tensor of shape $(H, W, 3)$, gradient of the output color image (used in backward pass) [G].

**Outputs:**
- `color`: Tensor of shape $(H, W, 3)$, rendered color image [S1, unofficial].
- `radii`: Tensor of shape $(N)$, radii of projected Gaussians (used to identify visible Gaussians) [S1, unofficial].

**Data Structures:**
- `geomBuffer`, `binningBuffer`, `imgBuffer`: Internal buffers managed by the C++ kernel, returned by the forward pass and required by the backward pass [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

# _C: loaded C++ extension module handle
# ctx: torch.autograd.Function context object

class GaussianRasterizerWrapper(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means3D, opacities, scales, rotations, raster_settings, cov3Ds_precomp):
        # Extract raster settings
        scale_modifier = raster_settings.scale_modifier
        viewmatrix = raster_settings.viewmatrix
        projmatrix = raster_settings.projmatrix
        tanfovx = raster_settings.tanfovx
        tanfovy = raster_settings.tanfovy
        image_height = raster_settings.image_height
        image_width = raster_settings.image_width
        campos = raster_settings.campos
        prefiltered = raster_settings.prefiltered
        mode = raster_settings.mode
        debug = raster_settings.debug

        # Construct forward args tuple exactly as in source
        args = (
            means3D, opacities, scales, rotations,
            scale_modifier, cov3Ds_precomp,
            viewmatrix, projmatrix,
            tanfovx, tanfovy,
            image_height, image_width,
            campos, prefiltered,
            mode, debug
        )

        # Debug mode: copy args to CPU for inspection
        if debug:
            cpu_args = tuple(arg.cpu() if isinstance(arg, torch.Tensor) else arg for arg in args)

        # Call C++ forward rasterizer
        num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gaussians(*args)

        # Save tensors for backward pass
        ctx.save_for_backward(means3D, scales, rotations, cov3Ds_precomp, radii, geomBuffer, binningBuffer, imgBuffer)
        ctx.num_rendered = num_rendered
        ctx.raster_settings = raster_settings

        return color, radii

    @staticmethod
    def backward(ctx, grad_out_color):
        # Restore saved tensors
        means3D, scales, rotations, cov3Ds_precomp, radii, geomBuffer, binningBuffer, imgBuffer = ctx.saved_tensors
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings

        # Extract settings
        scale_modifier = raster_settings.scale_modifier
        viewmatrix = raster_settings.viewmatrix
        projmatrix = raster_settings.projmatrix
        tanfovx = raster_settings.tanfovx
        tanfovy = raster_settings.tanfovy
        campos = raster_settings.campos
        mode = raster_settings.mode
        debug = raster_settings.debug

        # Construct backward args tuple exactly as in source
        args_backward = (
            means3D, radii, scales, rotations,
            scale_modifier, cov3Ds_precomp,
            viewmatrix, projmatrix,
            tanfovx, tanfovy,
            grad_out_color, campos,
            geomBuffer, num_rendered, binningBuffer, imgBuffer,
            mode, debug
        )

        # Call C++ backward rasterizer
        (grad_means2D, grad_opacities, _, grad_means3D, grad_cov3Ds_precomp, grad_scales, grad_rotations) = _C.rasterize_gaussians_backward(*args_backward)

        # Return gradients in the same order as forward inputs
        return grad_means3D, grad_opacities, grad_scales, grad_rotations, None, grad_cov3Ds_precomp
```

**Steps:**
1. **Forward Pass Argument Construction:** The wrapper extracts fields from `raster_settings` and packs them into a single tuple `args` alongside the Gaussian parameters, matching the exact order specified by the C++ kernel [S1, unofficial].
2. **Debug Mode Handling:** If `raster_settings.debug` is true, the `args` tuple is deep-copied to CPU tensors for inspection before the kernel call [S1, unofficial].
3. **C++ Forward Rasterization:** The C++ extension function `_C.rasterize_gaussians` is invoked with `args`, returning `num_rendered`, `color`, `radii`, and the three internal buffers [S1, unofficial].
4. **Save for Backward:** The wrapper saves `means3D`, `scales`, `rotations`, `cov3Ds_precomp`, `radii`, and the three buffers in `ctx` via `ctx.save_for_backward`, and stores `num_rendered` and `raster_settings` as context attributes [S1, unofficial].
5. **Backward Pass Argument Construction:** The backward method restores saved tensors, extracts settings, and packs them into `args_backward` in the exact order required by the C++ backward kernel, including `grad_out_color` and the buffers [S1, unofficial].
6. **C++ Backward Rasterization:** The C++ extension function `_C.rasterize_gaussians_backward` is invoked with `args_backward`, returning gradients for 2D means, opacities, 3D means, precomputed covariances, scales, and rotations [S1, unofficial].
7. **Return Gradients:** The wrapper returns the gradients corresponding to the forward inputs in order: `grad_means3D`, `grad_opacities`, `grad_scales`, `grad_rotations`, `None` (for `raster_settings`), and `grad_cov3Ds_precomp` [G].

**Edge Cases and Pitfalls:**
- **Debug Mode:** Copying arguments to CPU adds significant overhead for large $N$ and should only be enabled during development [G].
- **Buffer Management:** The buffers (`geomBuffer`, `binningBuffer`, `imgBuffer`) must be preserved exactly as returned by the forward pass for the backward pass to work correctly [S1, unofficial].
- **Tensor Types:** All input tensors must reside on the same device (typically CUDA) as expected by the C++ extension [G].

## Operating characteristics
- **Time Complexity:** Dominated by the C++ rasterization kernel; the wrapper adds minimal overhead for tuple construction and function dispatch [S1, unofficial].
- **Memory Complexity:** Requires storing intermediate buffers and saved tensors for the backward pass, plus the debug CPU copy when enabled [S1, unofficial].
- **Strengths:** Provides automatic differentiation for the rasterization process, enabling end-to-end training of 3D Gaussian parameters [S1, unofficial].
- **Limitations:** Relies on a compiled C++ extension; debug mode significantly slows execution; requires careful buffer handling across forward/backward calls [S1, unofficial].

## Background
The PyTorch Rasterization Wrapper is part of the `r2_gaussian` project, which implements 3D Gaussian Splatting for medical imaging (CT reconstruction) [S1, unofficial]. It adapts the original 3D Gaussian Splatting rendering pipeline to work within a PyTorch training loop for gradient-based optimization [S1, unofficial].

## Sources
[S1] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
