# WebSplatter
## Overview
WebSplatter is a pure client-side renderer for 3D Gaussian Splatting (3DGS) that operates entirely within web browsers via the WebGPU API [S1, unofficial]. It addresses high latency, micro-stuttering, and hardware incompatibility in existing web-based 3DGS viewers by replacing CPU-bound and spin-wait-based sorting with a wait-free, GPU-based radix sort [S1, unofficial]. Unlike its siblings, which often rely on WebGL or naive WebGPU ports that crash on mobile devices or suffer from significant jitter, WebSplatter ensures stable, low-variance rendering across high-end desktops, integrated graphics, and mobile phones [S1, unofficial]. Builds on the shared principles of [GPU, web and parallel renderers](50-gpu-web-and-parallel-renderers.md) [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** 3D Gaussian splats defined by position, covariance (or scale/orientation), opacity, and spherical harmonic coefficients for color [S1, unofficial].
*   **Outputs:** A 2D raster image projected from the camera viewpoint [S1, unofficial].

**Data Structures**
The pipeline manages splat data in GPU buffers across three stages: pre-processing, sorting, and rendering [S1, unofficial]. Exact buffer layouts, field sizes, and bit-packing details are not given in the sources [S1, unofficial].

**Steps**
1.  **Pre-processing:** Transform splat positions and covariances into view space, project 3D Gaussians into 2D screen space to determine bounding boxes and screen-space covariance, and compute the depth of each splat [S1, unofficial]. On low-end GPUs, this stage scans raw splats and becomes the bottleneck due to limited memory throughput [S1, unofficial].
2.  **Sorting:** Sort the splats by depth to ensure correct back-to-front rendering order using a GPU-based radix sort that is wait-free [S1, unofficial]. This design avoids spin-waiting, which is critical for architectures like Apple M-series that lack guarantees for workgroup execution order [S1, unofficial].
3.  **Rendering:** Iterate through the sorted splats, rasterize each 2D ellipse onto the screen, and perform alpha blending to accumulate color and opacity [S1, unofficial]. On high-end GPUs, this stage is the bottleneck, consuming 51.8% to 62.6% of frame time [S1, unofficial].

**Formulas**
Not given in the sources.

**Parameters**
Not given in the sources.

**Edge Cases and Pitfalls**
*   **Hardware Scheduling:** Spin-wait-based sorts perform poorly on Apple M1/M-series chips due to lack of workgroup execution order guarantees, leading to busy-waiting [S1, unofficial].
*   **Memory Constraints:** Baselines crash on devices with limited memory (e.g., Oppo Find X2, iPhone 15 Pro Max) due to excessive memory requirements [S1, unofficial].
*   **Browser Stability:** Firefox WebGPU is unstable across tested devices, with crashes and blocklists preventing usage on some hardware (e.g., Lenovo MX350) [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def web_splatter_pipeline(splats, camera, width, height):
    # 1. Pre-processing: Transform and project
    projected = []
    for s in splats:
        view_pos = camera.view_matrix @ s.position
        screen_x = camera.proj_matrix.m00 * view_pos.x / view_pos.z
        screen_y = camera.proj_matrix.m11 * view_pos.y / view_pos.z
        depth = view_pos.z
        cov2d = s.covariance * (depth ** 2)
        projected.append({'x': screen_x, 'y': screen_y, 'depth': depth, 'cov': cov2d, 'params': s})

    # 2. Sorting: GPU-based wait-free radix sort
    # Sort by depth to ensure correct back-to-front alpha blending
    # Uses atomic operations and workgroup-local synchronization to avoid spin-waiting [G]
    sorted_splats = sorted(projected, key=lambda x: x['depth'])

    # 3. Rendering: Rasterization
    color_buffer = [[0.0, 0.0, 0.0, 0.0] for _ in range(width * height)]
    alpha_buffer = [[0.0] for _ in range(width * height)]

    for s in sorted_splats:
        # Rasterize the 2D ellipse onto the screen
        # Iterate over pixels in the splat's bounding box, compute coverage,
        # and perform alpha blending: C_out = C_splat * alpha_splat * (1 - alpha_buf) + alpha_buf
        # Standard 2D Gaussian rasterization loop [G]
        rasterize_ellipse(s, color_buffer, alpha_buffer, width, height)

    return color_buffer

def rasterize_ellipse(splat, color_buf, alpha_buf, w, h):
    # Sources do not specify the exact GPU kernel or pixel shader code for 2D Gaussian rasterization.
    # A standard implementation iterates over the bounding box, evaluates the 2D Gaussian PDF,
    # and blends into the color/alpha buffers.
    pass
```

## Subtopics

### GPU-based Radix Sort
A sorting method used in WebSplatter that is >24× faster than CPU-based sorting and >31× faster than WASM-based sorting [S1, unofficial]. It is also >24× faster than spin-wait-based sorts on Apple M1 chips [S1, unofficial]. Choose this method when hardware-agnostic thread scheduling and low latency variance are required across diverse GPUs [S1, unofficial]. See [WebSplatter](5041-websplatter.md).

### Wait-Free Design
A synchronization strategy that avoids spin-waiting, ensuring consistent performance across different GPU architectures, particularly Apple Silicon [S1, unofficial]. Choose this design when targeting mobile or heterogeneous hardware where workgroup execution order is not guaranteed [S1, unofficial]. See [WebSplatter](5041-websplatter.md).

## Operating characteristics
*   **Time Complexity:** The system is never sort-bound across tested hardware [S1, unofficial].
    *   **High-end GPUs (RTX 3070, Apple M-series, Redmi K70 Pro):** Render-bound. Rasterization consumes 51.8% to 62.6% of frame time [S1, unofficial].
    *   **Low-end GPUs (Nvidia MX350, Intel NUC iGPU):** Pre-process-bound. Pre-processing consumes up to 47.2% of frame time due to limited memory throughput [S1, unofficial].
*   **Memory Complexity:** Optimized to fit within mobile memory constraints, avoiding crashes seen in baselines on devices like the Oppo Find X2 and iPhone 15 Pro Max [S1, unofficial].
*   **Measured Performance:**
    *   **Nvidia RTX 3070:** Median total frame time of 9.497 ms on the garden scene (5.8M splats), a 1.52× speedup over the fastest competing WebGPU implementation [S1, unofficial].
    *   **MacBook Air M4:** 1.06× faster than baselines. Standard deviation of 22.303 ms and P99 latency of 116.851 ms on the garden scene, indicating low variance and mitigation of micro-stuttering [S1, unofficial].
    *   **Redmi K70 Pro:** 1.18× faster than baselines. Renders the truck scene (2.5M splats) in 52.7 ms without crashing, whereas `KeKsBoTer/web-splat` crashes [S1, unofficial].
    *   **Intel NUC iGPU:** 2.26× faster than baselines [S1, unofficial].
    *   **MacBook Pro M1:** Over 4.5× faster than `KeKsBoTer/web-splat` due to the avoidance of spin-waiting [S1, unofficial].
*   **Scalability:**
    *   On Nvidia MX350, scaling from van gogh (0.3M splats) to garden (5.8M splats) increases frame time by ~143 ms for WebSplatter, compared to >280 ms for `KeKsBoTer/web-splat`, a 2.1× speedup on the largest scene [S1, unofficial].
    *   At low complexity (van gogh, 0.34M splats), rendering accounts for ~84% of frame time on K70 Pro, ~78% on M4, and ~50% on MX350 [S1, unofficial].
    *   At million-level splats, pre-processing cost grows faster than rendering [S1, unofficial].
*   **Visual Fidelity:** Comparable to the official native CUDA implementation, confirming that optimizations maintain the original 3DGS rendering characteristics [S1, unofficial].
*   **Strengths:** Cross-device compatibility, low latency variance, no crashes on mobile devices, hardware-agnostic thread scheduling [S1, unofficial].
*   **Limitations:** Dependent on WebGPU support; Firefox WebGPU is currently unstable and blocked on some devices [S1, unofficial].

## Background
WebSplatter was introduced in the paper "WebSplatter: Enabling Cross-Device Efficient Gaussian Splatting in Web Browsers via WebGPU" [S1, unofficial]. It addresses the limitations of previous web-based 3DGS renderers, which suffered from poor performance on mobile devices, instability in Firefox, and significant jitter due to inefficient sorting algorithms [S1, unofficial].

## Sources
[S1] WebSplatter: Enabling Cross-Device Efficient Gaussian Splatting in Web Browsers via WebGPU, https://doi.org/10.48550/arxiv.2602.03207, fetched 2026-10-26 (unofficial)
