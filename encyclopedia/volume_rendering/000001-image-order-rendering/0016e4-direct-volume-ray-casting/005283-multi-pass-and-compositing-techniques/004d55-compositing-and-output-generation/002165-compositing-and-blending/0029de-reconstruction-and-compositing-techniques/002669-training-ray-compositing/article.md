# Training Ray Compositing

Also called: Composite Test Forward Pass, Reference View Synthesis via Volumetric Rendering, Taichi Volume Rendering Test (Composite), Volume Rendering Composite Forward

## Overview
Training Ray Compositing performs the forward pass of volume rendering during the training of neural radiance fields and related implicit representations. It composites per-ray samples of density ($\sigma$), color ($\text{RGB}$), and optionally ambient light into final pixel values (RGB, depth, opacity) while explicitly computing the per-sample weights required for the backward pass [S1, S4, S9, unofficial]. Unlike standard inference compositing which only produces the final image, this method is designed to support gradient propagation to density and color parameters, enabling end-to-end differentiable training [S1, S8, unofficial]. It builds on [Reconstruction and Compositing Techniques](4646-reconstruction-and-compositing-techniques.md) by providing the specific implementation for training with sigma and ambient contributions [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes a batch of rays and their associated samples.
*   **Inputs:**
    *   `sigmas`: Volume density, float tensor of shape $[M]$ or $[N, M]$, where $M$ is the total number of samples and $N$ is the number of rays [S1, S4, S5, unofficial].
    *   `rgbs`: View-dependent color, float tensor of shape $[M, 3]$ or $[N, M, 3]$ [S1, S4, S5, unofficial].
    *   `ts`: Sample positions/depths, float tensor of shape $[M]$ or $[N]$ (or $[M, 2]$ in some implementations storing near/far intervals) [S1, S4, unofficial].
    *   `deltas`: Step sizes (distances between samples), float tensor of shape $[M]$ or $[N, M]$ (or $[M, 2]$ in some implementations storing step size and real delta) [S1, S4, S5, S8, unofficial].
    *   `rays`: Ray metadata, int32 tensor of shape $[N, 3]$ containing `[ray_index, start_point_index, num_steps]` for each ray [S1, S4, S8, unofficial].
    *   `T_thresh`: Transparency threshold for early ray termination, default $10^{-4}$ [S1, S4, S9, unofficial].
    *   `background_color`: Optional background color handling. Can be a tensor, 'random', or 'last_sample' [S2, S16, unofficial].
*   **Outputs:**
    *   `rgb`: Final RGB color per ray, float tensor of shape $[N, 3]$ [S1, S4, unofficial].
    *   `depth`: Accumulated depth per ray, float tensor of shape $[N]$ [S1, S4, unofficial].
    *   `opacity`: Accumulated alpha (transparency) per ray, float tensor of shape $[N]$ [S1, S4, unofficial].
    *   `weights`: Per-sample weights, float tensor of shape $[M]$ or $[N, M]$, used for the backward pass and distortion loss [S1, S4, unofficial].

**Data Structures:**
The implementation typically uses contiguous GPU tensors. For packed layouts (variable samples per ray), `rays` maps ray indices to sample ranges. For unpacked layouts, samples are stored in dense tensors indexed by ray and sample position [S2, unofficial].

**Algorithm:**
The core operation is front-to-back volume rendering compositing [S4, unofficial]. For each ray $r$ with $N_r$ samples:

1.  **Initialization:**
    *   Initialize transmittance $T = 1.0$ [S4, S8, unofficial].
    *   Initialize accumulators: $C_{acc} = \mathbf{0}$, $D_{acc} = 0$, $\alpha_{acc} = 0$ [S4, S7, unofficial].
    *   Initialize output weights array $W$ of size $M$ to zeros [S1, unofficial].

2.  **Iteration:**
    For each sample $s$ from $0$ to $N_r - 1$:
    *   **Compute Alpha:** Calculate the absorption coefficient (alpha) for the sample interval:
        $$ \alpha_s = 1 - \exp(-\sigma_s \cdot \delta_s) $$
        where $\sigma_s$ is the density and $\delta_s$ is the step size (distance) [S1, S3, S8, unofficial].
    *   **Compute Weight:** Calculate the weight for the current sample:
        $$ w_s = \alpha_s \cdot T $$
        [S1, S3, S8, unofficial].
    *   **Accumulate Color:** Update the accumulated color:
        $$ C_{acc} \leftarrow C_{acc} + w_s \cdot \mathbf{c}_s $$
        where $\mathbf{c}_s$ is the RGB color of the sample [S1, S4, S8, unofficial].
    *   **Accumulate Depth:** Update the accumulated depth (expected depth):
        $$ D_{acc} \leftarrow D_{acc} + w_s \cdot t_s $$
        where $t_s$ is the depth position of the sample [S1, S4, S7, unofficial].
    *   **Accumulate Opacity:** Update the accumulated opacity:
        $$ \alpha_{acc} \leftarrow \alpha_{acc} + w_s $$
        [S1, S4, S7, unofficial].
    *   **Store Weight:** Save $w_s$ to the weights array [S1, S4, unofficial].
    *   **Update Transmittance:**
        $$ T \leftarrow T \cdot (1 - \alpha_s) $$
        [S1, S4, S8, unofficial].
    *   **Precision Guard:** Clamp transmittance to avoid negative values from floating-point errors: $T \leftarrow \max(0.0, T)$ [G].
    *   **Early Termination:** If $T < T_{\text{thresh}}$, mark the ray as converged/finished and break the loop [S1, S4, S7, unofficial].

3.  **Background Blending:**
    *   Resolve the background color $\mathbf{c}_{bg}$ based on the `background_color` parameter:
        *   If 'random': $\mathbf{c}_{bg} = \text{rand}(\mathbf{C}_{acc})$ [S2, S16, unofficial].
        *   If 'last_sample': $\mathbf{c}_{bg} = \mathbf{c}_{last}$ (color of the last sample) [S2, S16, unofficial]. Note: This is not supported for packed samples [S2, unofficial].
        *   If tensor: Use the provided tensor [S2, unofficial].
    *   Composite over background:
        $$ \mathbf{C}_{final} = C_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c}_{bg} $$
        [S2, S16, unofficial].
    *   If `use_white_background` is True, add $(1 - \alpha_{acc}) \cdot 1.0$ to the RGB output [S3, S6, unofficial].

4.  **Output Assignment:**
    *   Set `rgb[r] = C_{final}` [S1, S4, unofficial].
    *   Set `depth[r] = D_{acc}` [S1, S4, unofficial].
    *   Set `opacity[r] = \alpha_{acc}` [S1, S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def training_ray_compositing_forward(sigmas, rgbs, deltas, ts, rays, T_thresh=1e-4, background_color='random'):
    """
    Forward pass for Training Ray Compositing.
    
    Args:
        sigmas: Density array [M] or [N, M].
        rgbs: Color array [M, 3] or [N, M, 3].
        deltas: Step sizes [M] or [N, M].
        ts: Depth positions [M] or [N].
        rays: Ray metadata [N, 3] -> [ray_idx, start_idx, num_steps].
        T_thresh: Early termination threshold.
        background_color: 'random', 'last_sample', or array.
        
    Returns:
        rgb: [N, 3]
        depth: [N]
        opacity: [N]
        weights: [M] or [N, M]
    """
    N = len(rays)
    M = len(sigmas) if len(sigmas.shape) == 1 else sigmas.shape[1]
    
    # Initialize outputs
    rgb_out = [[0.0, 0.0, 0.0] for _ in range(N)]
    depth_out = [0.0] * N
    opacity_out = [0.0] * N
    weights_out = [0.0] * M
    
    # Handle background color
    if background_color == 'random':
        bg_color = [[math.random() for _ in range(3)] for _ in range(N)]
    elif background_color == 'last_sample':
        # Requires unpacked samples or specific handling for packed
        # Assuming unpacked for simplicity here, or last valid sample per ray
        bg_color = [rgbs[i][-1] if len(rgbs.shape) == 3 else rgbs[-1] for i in range(N)]
    else:
        bg_color = background_color
        
    # Process each ray
    for n in range(N):
        ray_idx = int(rays[n][0])
        start_idx = int(rays[n][1])
        num_steps = int(rays[n][2])
        
        if num_steps == 0:
            continue
            
        # Initialize accumulators
        T = 1.0
        c_acc = [0.0, 0.0, 0.0]
        d_acc = 0.0
        a_acc = 0.0
        
        # Iterate samples
        for s in range(num_steps):
            global_s = start_idx + s
            
            # Get sample data
            sigma = sigmas[global_s]
            rgb_s = rgbs[global_s]
            delta = deltas[global_s]
            t_s = ts[global_s]
            
            # Compute alpha
            alpha = 1.0 - math.exp(-sigma * delta)
            
            # Compute weight
            w = alpha * T
            
            # Accumulate
            c_acc = [c_acc[i] + w * rgb_s[i] for i in range(3)]
            d_acc = d_acc + w * t_s
            a_acc = a_acc + w
            
            # Store weight
            weights_out[global_s] = w
            
            # Update transmittance
            T = T * (1.0 - alpha)
            
            # Precision guard
            T = max(0.0, T)
            
            # Early termination
            if T < T_thresh:
                break
                
        # Composite over background
        bg = bg_color[ray_idx]
        final_rgb = [c_acc[i] + (1.0 - a_acc) * bg[i] for i in range(3)]
        
        # Write outputs
        rgb_out[ray_idx] = final_rgb
        depth_out[ray_idx] = d_acc
        opacity_out[ray_idx] = a_acc
        
    return rgb_out, depth_out, opacity_out, weights_out
```

**Edge Cases and Pitfalls:**
*   **Empty Rays:** If `num_steps` is 0, the ray contributes nothing; outputs remain zero [S1, S4, unofficial].
*   **Packed vs. Unpacked:** The 'last_sample' background color option is not implemented for packed samples and raises `NotImplementedError` [S2, unofficial].
*   **Precision:** Transmittance $T$ can become slightly negative due to floating-point errors; clamping $T$ to $[0, 1]$ is recommended [G].
*   **Gradient Flow:** The gradient for depth is not propagated to `sigmas` in some implementations [S5, S9, unofficial].

## Subtopics

### [Training Ray Compositing (Sigma)](3868-training-ray-compositing-sigma.md)
Training Ray Compositing (Sigma) composites per-ray samples of density ($\sigma$), color ($\text{RGB}$), and ambient light into final pixel values while computing gradients for all inputs during the backward pass. It differs from standard inference compositing by explicitly supporting gradient propagation to density and color parameters, enabling end-to-end training of neural radiance fields. It builds on [Training Ray Compositing](3785-training-ray-compositing.md) by providing the specific implementation for training with sigma and ambient contributions.

### [Multi-View Color Blending](12853-multi-view-color-blending.md)
Multi-View Color Blending fuses RGB colors from $N$ source reference views into a query point $p$ for a target viewing direction $v$ using weights derived from updated multi-view features and view direction differences. It directly blends original pixel colors rather than projecting aggregated latent features to color.

### [Segment Coalescing Compositing](15558-segment-coalescing-compositing.md)
Segment Coalescing Compositing aggregates per-sample ray contributions (RGB, alpha weights, and depth) into final pixel values during direct volume ray casting. It differs from standard sequential accumulation by explicitly grouping scattered samples by `ray_id` and reducing them via indexed summation, which allows flexible handling of variable-length rays and explicit background blending.

### [Volume Rendering (Taichi Forward Array)](20774-volume-rendering-taichi-forward-array.md)
This method performs a forward volume rendering pass using the Taichi programming language to accumulate RGB color, depth, and opacity per ray. It differs from standard implementations by leveraging Taichi's parallel execution model and supports transmittance thresholding to terminate ray marching early.

### [Volume Blending and Segmentation](22167-volume-blending-and-segmentation.md)
Volume Blending and Segmentation combines multiple rendering styles or separate volume datasets to create composite, customizable presentations. It distinguishes itself from sibling methods by focusing on the high-level composition of distinct visual styles or independent data sources, rather than refining the compositing of a single ray's samples (as in [Training Ray Compositing](3785-training-ray-compositing.md)), sigma-based compositing ([Training Ray Compositing (Sigma)](3868-training-ray-compositing-sigma.md)), multi-view merging ([Multi-View Color Blending](12853-multi-view-color-blending.md)), segment coalescing ([Segment Coalescing Compositing](15558-segment-coalescing-compositing.md)), or Taichi-based rendering ([Volume Rendering (Taichi Forward Array)](20774-volume-rendering-taichi-forward-array.md)) [G].

### Multi-Layer Compositing with Gradient Backpropagation
Caps the number of composited layers at $c_{max} = 16$ per pixel to bound memory for backward pass statistics [S11, unofficial]. The forward pass performs depth-interval grouping, MIP-filtered kernel evaluation, Shepard normalization, and front-to-back compositing fused into a single kernel invocation per tile [S11, unofficial]. The backward pass first replays forward gap detection to reconstruct per-layer totals ($C_c, \alpha_c$) for $c=1$ to $c_{max}$, then retraverses primitives to assign each to its layer and decompose per-layer gradients into per-surfel gradients through normalized accumulation using atomic operations [S11, unofficial]. Concurrent writes from different pixels during gradient decomposition are handled by atomic operations [S11, unofficial].

### Partial Image Source Signature Integration
A post-processing step that combines pre-computed ray buffer data (absorption/color) with a source signature vector to compute final emerging intensities, using OpenMP parallelization [S12, unofficial]. It retrieves control portals for the buffer and intensity arrays, determines pixel and channel counts, and iterates over all pixels in parallel [S12, unofficial]. For each pixel and channel, it computes the new intensity as: $\text{intensity} = \text{emission} + \text{buffer} \times \text{source\_sig[channel]}$ [S12, unofficial].

### Shaded Compositing
Modifies the compositing ray function to include shading by computing ambient, diffuse, and specular illumination at each sample using estimated volume gradients [S13, book]. The shaded compositing equation is:
$$ I(t_{near}, \vec{\omega}) = \sum_{t = t_{near}}^{t \leq t_{far}} \alpha(t)(I_a + I_d + I_s) \prod_{t' = t_{near}}^{t' < t_{far}}(1 - a(t')) $$
where $I_a, I_d, I_s$ are ambient, diffuse, specular illumination computed using estimated volume gradient as normal, and $\alpha(t)$ is light reflected per unit length [S13, book]. This requires estimating gradients at many locations within the volume for each pixel, making 3D gradient estimation more suitable than 2D [S13, book].

### Kernel-based Compositing
A compositing method using interpolation kernels where color and opacity are accumulated based on kernel weights [S14, unofficial]. The formulas are:
$$ c = c_s \cdot \alpha_s \cdot (1 - \alpha) $$
$$ \alpha = \alpha_s \cdot (1 - \alpha) + \alpha $$
where $c$ is the resulting color, $c_s$ is sample color, $\alpha_s$ is sample opacity, and $\alpha$ is the accumulated opacity [S14, unofficial].

### Mesh/Volume Depth Compositing
A compositing strategy ensuring meshes and volumes occlude each other correctly, supporting per-segment opacity [S15, unofficial].

### RGB Volume Rendering with Background Blending
If `background_color` is 'random', returns the predicted color `comp_rgb` without blending (treated as if background was black) [S16, unofficial]. If 'last_sample', sets `background_color` to the last sample's RGB value (`rgb[..., -1, :]`), supported only for non-packed samples [S16, unofficial]. The final color is computed as:
$$ comp\_rgb = comp\_rgb + background\_color \times (1.0 - accumulated\_weight) $$
[S16, unofficial].

### Low-Resolution Composite Pass
Samples the camera depth texture at the current UV using a point clamp sampler and converts to linear eye depth [S17, unofficial]. It gathers depth values from the LowResDepth texture at the current UV using a point clamp sampler, resulting in a float4 of neighbors [S17, unofficial]. It initializes `minDist` to the distance between the current depth and the first neighbor's linear eye depth, then loops through indices 1 to 3 to find the minimum distance [S17, unofficial]. If all distances are less than 0.1, it samples the LowResColor texture using a linear clamp sampler; otherwise, it loads the color from LowResColor at the position determined by the UV transformed by `LowResColor_TexelSize.zw` and offset by -0.5, plus the `GatherOffset` corresponding to `minIndex` [S17, unofficial].

### Volume Rendering Blend Modes
When `blendMode` is 3 (Average) or 4 (Additive), scalar UI elements (IP Scalar Min/Max) are displayed; for all other modes, they are hidden [S18, unofficial]. The mapper's blend mode is set via `mapper.setBlendMode(blendMode)` [S18, unofficial]. The mapper's scalar range is initialized to $[0.0, 1.0]$ via `mapper.setIpScalarRange(0.0, 1.0)` when the blend mode is updated [S18, unofficial]. Scalar Min is updated by calling `mapper.setIpScalarRange(newMin, currentMax)` and Scalar Max by `mapper.setIpScalarRange(currentMin, newMax)` [S18, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The time complexity per ray is $O(N_{\text{eff\_samples}})$ in the worst case, but early termination reduces the average cost [S4, unofficial]. The grid configuration typically uses threads=256 and blocks=$\lceil N_{\text{rays}}/256 \rceil$ [S4, unofficial]. Memory usage is proportional to the number of samples $M$ and rays $N$, storing densities, colors, depths, and weights [S1, S4, unofficial].

**Measured Performance:**
Performance depends on the hardware and scene complexity. For example, on an RTX3090 GPU, training with 20K iterations can take ~15 minutes, with reasonable reconstruction results visible after 2K iterations [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Enables end-to-end differentiable training of neural radiance fields [S1, unofficial]. Supports early ray termination for efficiency [S4, unofficial]. Flexible background handling [S2, S16, unofficial].
*   **Limitations:** Gradient for depth is not propagated to sigmas in some implementations [S5, S9, unofficial]. 'Last_sample' background color is not supported for packed samples [S2, unofficial].

**When to Use:**
Use this method when training neural radiance fields or similar implicit representations where gradients need to flow back to density and color parameters [S1, unofficial].

**When Not to Use:**
Use standard inference compositing if only rendering is needed and gradients are not required [G].

## Background
Training Ray Compositing is a core component of differentiable volume rendering pipelines, allowing the optimization of neural networks that predict density and color from 3D coordinates [S1, S4, S9, unofficial]. It is widely integrated into modern neural rendering frameworks and research codebases that require differentiable forward passes for training [S1, S2, S4, S8, S9, unofficial].

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S3] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S4] kwea123/ngp_pl, https://github.com/kwea123/ngp_pl, fetched 2026-10-26 (unofficial)
[S5] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
[S6] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
[S7] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S8] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S9] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S10] RC-MVSNet: Unsupervised Multi-View Stereo with Neural Rendering, https://doi.org/10.1007/978-3-031-19821-2_38, fetched 2026-10-30
[S11] 3DSS: 3D Surface Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2605.05876, fetched 2026-10-26 (unofficial)
[S12] llnl/rover, https://github.com/llnl/rover, fetched 2026-10-26 (unofficial)
[S13] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S14] Volume Rendering Volume Rendering. Lecture 21. Acknowledgements. These slides are collected from many sources. A particularly valuable source is the IEEE Visualization conference tutorials. Sources fr, https://www.slideserve.com/hayes-levine/volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-25 (unofficial)
[S15] Volume rendering: progressive multiscale loading, sorted compositing, lighting and more from a histotomography fork (2.8 TB volume @ 16bits) - what, if anything, would be worth upstreaming?, https://github.com/google/neuroglancer/issues/1134, fetched 2026-10-26 (unofficial)
[S16] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S17] Looooong/Unity-SRP-VXGI, https://github.com/Looooong/Unity-SRP-VXGI, fetched 2026-10-28 (unofficial)
[S18] tarksalah1/Medical-Visualization-Using-VTK, https://github.com/tarksalah1/Medical-Visualization-Using-VTK, fetched 2026-10-27 (unofficial)
