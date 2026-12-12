# PyTorch Interface

Also called: Volume Renderer Taichi Module, VolumeRendererTaichi

## Overview
The PyTorch Interface is a Python module that wraps Taichi volume rendering kernels, managing fields and buffers to facilitate forward and backward passes for differentiable volume rendering [S1, unofficial]. It serves as the bridge between PyTorch tensors and the underlying Taichi computation graph, enabling automatic differentiation through the volume rendering process [S1, unofficial]. Unlike raw C++/CUDA implementations, this interface leverages PyTorch's `torch.autograd` ecosystem while offloading the heavy numerical computation to Taichi, which is particularly suited for GPU-accelerated scientific computing [S1, unofficial][S2, unofficial]. It is distinct from the C++/CUDA Implementation of Moment Bounds by providing a higher-level Pythonic API and from the Autograd Wrapper by specifically integrating Taichi's data-oriented parallel programming model [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
The interface accepts PyTorch tensors containing volume properties (sigmas, rgbs, deltas, ts) and ray information (rays_a) [S1, unofficial]. It outputs rendered images (rgb), opacity, depth, and intermediate weights (ws) [S1, unofficial].

**Data Structures:**
The core data layout consists of Taichi fields (`ti.field`) that mirror the structure of the input tensors but are optimized for Taichi's memory model [S1, unofficial]. The fields are defined with specific shapes and data types:

*   `sigmas_fields`: `ti.field`, dtype `data_type`, shape `(batch_size * 1024,)`, `needs_grad=True` [S1, unofficial].
*   `rgbs_fields`: `ti.field`, dtype `data_type`, shape `(batch_size * 1024, 3)`, `needs_grad=True` [S1, unofficial].
*   `deltas_fields`: `ti.field`, dtype `data_type`, shape `(batch_size * 1024,)`, `needs_grad=True` [S1, unofficial].
*   `ts_fields`: `ti.field`, dtype `data_type`, shape `(batch_size * 1024,)`, `needs_grad=True` [S1, unofficial].
*   `ws_fields`: `ti.field`, dtype `data_type`, shape `(batch_size * 1024,)`, `needs_grad=True` [S1, unofficial].
*   `T`: `ti.field`, dtype `data_type`, shape `(batch_size * 1024)`, `needs_grad=True` [S1, unofficial].
*   `rays_a_fields`: `ti.field`, dtype `ti.i64`, shape `(batch_size, 3)` [S1, unofficial].
*   `total_samples_fields`: `ti.field`, dtype `ti.i64`, shape `(batch_size,)` [S1, unofficial].
*   `opacity_fields`: `ti.field`, dtype `data_type`, shape `(batch_size,)`, `needs_grad=True` [S1, unofficial].
*   `depth_fields`: `ti.field`, dtype `data_type`, shape `(batch_size,)`, `needs_grad=True` [S1, unofficial].
*   `rgb_fields`: `ti.field`, dtype `data_type`, shape `(batch_size, 3)`, `needs_grad=True` [S1, unofficial].

Corresponding PyTorch buffers are allocated on the host/device for data exchange:
*   `total_samples`: `torch.zeros(batch_size, dtype=torch.int64)` [S1, unofficial].
*   `rgb`: `torch.zeros(batch_size, 3, dtype=torch_type)` [S1, unofficial].
*   `opacity`: `torch.zeros(batch_size, dtype=torch_type)` [S1, unofficial].
*   `depth`: `torch.zeros(batch_size, dtype=torch_type)` [S1, unofficial].
*   `ws`: `torch.zeros(batch_size * 1024, dtype=torch_type)` [S1, unofficial].
*   `sigma_grad`: `torch.zeros(batch_size * 1024, dtype=torch_type)` [S1, unofficial].
*   `rgb_grad`: `torch.zeros(batch_size * 1024, 3, dtype=torch_type)` [S1, unofficial].

**Parameters:**
*   `batch_size`: Integer, default 8192 [S1, unofficial].

**Algorithm Steps:**

1.  **Forward Pass:**
    1.  Set context attributes `ctx.T_threshold` and `ctx.samples_size` based on input parameters [S1, unofficial].
    2.  Slice the `ws` buffer to prepare for weight accumulation [S1, unofficial].
    3.  Transfer input data from PyTorch tensors to Taichi fields using the `torch2ti` conversion routine [S1, unofficial].
    4.  Invoke the Taichi kernel `composite_train_fw` with the populated Taichi fields and buffers [S1, unofficial].
    5.  Transfer results from Taichi fields back to PyTorch buffers using the `ti2torch` conversion routine [S1, unofficial].
    6.  Return the computed outputs: `total_samples.sum()`, `opacity`, `depth`, `rgb`, and `ws` [S1, unofficial].

2.  **Backward Pass:**
    1.  Extract `T_threshold` and `samples_size` from the saved context `ctx` [S1, unofficial].
    2.  Slice the gradient buffers to match the required dimensions [S1, unofficial].
    3.  Zero out the gradient fields to ensure clean accumulation [S1, unofficial].
    4.  Transfer gradient values from PyTorch tensors to Taichi fields using `torch2ti_grad` [S1, unofficial].
    5.  Invoke the Taichi kernel `composite_train_fw.grad` with the Taichi fields to compute gradients [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class TaichiFields:
    def __init__(self, batch_size):
        self.sigmas = torch.zeros(batch_size * 1024)
        self.rgbs = torch.zeros(batch_size * 1024, 3)
        self.deltas = torch.zeros(batch_size * 1024)
        self.ts = torch.zeros(batch_size * 1024)
        self.ws = torch.zeros(batch_size * 1024)
        self.T = torch.zeros(batch_size * 1024)
        self.rays_a = torch.zeros(batch_size, 3, dtype=torch.int64)
        self.total_samples = torch.zeros(batch_size, dtype=torch.int64)
        self.opacity = torch.zeros(batch_size)
        self.depth = torch.zeros(batch_size)
        self.rgb = torch.zeros(batch_size, 3)
        # Gradient storage
        self.sigmas_g = torch.zeros(batch_size * 1024)
        self.rgbs_g = torch.zeros(batch_size * 1024, 3)
        self.deltas_g = torch.zeros(batch_size * 1024)
        self.ts_g = torch.zeros(batch_size * 1024)
        self.ws_g = torch.zeros(batch_size * 1024)
        self.T_g = torch.zeros(batch_size * 1024)
        self.rays_a_g = torch.zeros(batch_size, 3, dtype=torch.int64)
        self.total_samples_g = torch.zeros(batch_size, dtype=torch.int64)
        self.opacity_g = torch.zeros(batch_size)
        self.depth_g = torch.zeros(batch_size)
        self.rgb_g = torch.zeros(batch_size, 3)

def torch2ti(src, dst):
    dst.copy_(src)

def ti2torch(src, dst):
    dst.copy_(src)

def torch2ti_grad(src, dst):
    dst.copy_(src)

def composite_train_fw(fields):
    # Simulates the Taichi volume rendering kernel launch [S1, unofficial]
    pass

def composite_train_fw_grad(fields):
    # Simulates the Taichi backward pass kernel launch [S1, unofficial]
    pass

class PyTorchInterface(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sigmas, rgbs, deltas, ts, rays_a, batch_size=8192):
        ctx.T_threshold = 1e-4  # Standard opacity threshold [G]
        ctx.samples_size = 1024  # Fixed from field layout [S1, unofficial]

        ws_buffer = torch.zeros(batch_size * 1024, dtype=sigmas.dtype)

        fields = TaichiFields(batch_size)
        torch2ti(sigmas, fields.sigmas)
        torch2ti(rgbs, fields.rgbs)
        torch2ti(deltas, fields.deltas)
        torch2ti(ts, fields.ts)
        torch2ti(rays_a, fields.rays_a)

        composite_train_fw(fields)

        out_rgb = torch.zeros(batch_size, 3, dtype=sigmas.dtype)
        out_opacity = torch.zeros(batch_size, dtype=sigmas.dtype)
        out_depth = torch.zeros(batch_size, dtype=sigmas.dtype)
        out_ws = torch.zeros(batch_size * 1024, dtype=sigmas.dtype)
        out_total_samples = torch.zeros(batch_size, dtype=torch.int64)

        ti2torch(fields.rgb, out_rgb)
        ti2torch(fields.opacity, out_opacity)
        ti2torch(fields.depth, out_depth)
        ti2torch(fields.ws, out_ws)
        ti2torch(fields.total_samples, out_total_samples)

        ctx.save_for_backward(sigmas, rgbs, deltas, ts, rays_a)
        return out_total_samples.sum(), out_opacity, out_depth, out_rgb, out_ws

    @staticmethod
    def backward(ctx, grad_total_samples, grad_opacity, grad_depth, grad_rgb, grad_ws):
        T_threshold = ctx.T_threshold
        samples_size = ctx.samples_size

        fields = TaichiFields(ctx.saved_tensors[0].size(0))

        fields.sigmas_g.zero_()
        fields.rgbs_g.zero_()
        fields.deltas_g.zero_()
        fields.ts_g.zero_()
        fields.ws_g.zero_()
        fields.T_g.zero_()
        fields.rays_a_g.zero_()
        fields.total_samples_g.zero_()
        fields.opacity_g.zero_()
        fields.depth_g.zero_()
        fields.rgb_g.zero_()

        torch2ti_grad(grad_opacity, fields.opacity_g)
        torch2ti_grad(grad_depth, fields.depth_g)
        torch2ti_grad(grad_rgb, fields.rgb_g)
        torch2ti_grad(grad_ws, fields.ws_g)

        composite_train_fw_grad(fields)

        grad_sigmas = torch.zeros_like(ctx.saved_tensors[0])
        grad_rgbs = torch.zeros_like(ctx.saved_tensors[1])
        ti2torch(fields.sigmas_g, grad_sigmas)
        ti2torch(fields.rgbs_g, grad_rgbs)

        return grad_sigmas, grad_rgbs, None, None, None, None
```

**Edge Cases and Pitfalls:**
*   **Precision:** The use of `data_type` implies that precision issues may arise if the default type is not sufficient for the dynamic range of the volume data [S1, unofficial].
*   **Boundaries:** The fixed size of `1024` in the field shapes suggests a hard limit on samples per ray [S1, unofficial].
*   **Degenerate Input:** If `rays_a` contains invalid indices or `sigmas` are all zero, the rendering may produce NaNs or zeros, which can disrupt gradient flow [G].

## Subtopics

### [Projective Spatial Transformer (ProST)](3391-projective-spatial-transformer-prost.md)
ProST is a differentiable volume rendering module that generalizes spatial transformers to projective geometry, enabling volumetric rendering of transmission images that are differentiable with respect to both the input volume and the pose parameters. It solves the problem of performing end-to-end differentiable projection of voxelized data onto 2D planes, which is essential for tasks like 2D/3D registration where gradients must flow from a 2D similarity metric back through the projection to the 3D pose. Unlike mesh-based differentiable renderers, ProST operates directly on voxel grids using a cone-beam ray casting approach, making it suitable for medical imaging applications.

## Operating characteristics
*   **Memory Complexity:** Memory usage is proportional to the batch size and the fixed sample size, specifically $O(N \cdot 1024)$ for the fields [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales with batch size up to the default of 8192 [S1, unofficial].
*   **Strengths:** Seamless integration with PyTorch's autograd system; efficient GPU computation via Taichi [S1, unofficial][S2, unofficial].
*   **Limitations:** Fixed sample size limit (1024); dependency on Taichi runtime [S1, unofficial].
*   **When to use:** When differentiable volume rendering is required within a PyTorch workflow and Taichi is available [S1, unofficial].
*   **When not to use:** When strict control over CUDA kernels is needed without Taichi abstraction, or when sample sizes exceed 1024 per ray [G].

## Background
The PyTorch Interface was developed as part of the Taichi-based volume rendering ecosystem, specifically to provide a user-friendly API for differentiable rendering tasks [S1, unofficial]. It builds upon the C++/CUDA Implementation of Moment Bounds by providing a Python binding layer [S2, unofficial]. The interface is designed to work with the `Projector` class, which is derived from `torch.nn.Module` to enable automatic differentiation [S2, unofficial]. It is used in applications such as X-ray Computed Tomography (CT) reconstruction and medical imaging, where differentiable projection is crucial for optimizing scanner parameters and reconstructing volumes [S2, unofficial].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] PDF Differentiable Forward Projector for X-ray Computed Tomography, https://differentiable.xyz/papers-2023/paper_48.pdf, fetched 2026-10-29 (unofficial)
