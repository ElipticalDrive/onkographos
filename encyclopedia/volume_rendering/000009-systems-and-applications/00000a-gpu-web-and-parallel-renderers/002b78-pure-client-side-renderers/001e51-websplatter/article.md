# WebSplatter
## Overview
WebSplatter is a pure client-side volume rendering system that renders 3D Gaussian Splatting (3DGS) scenes directly in web browsers using the WebGPU API [S1, unofficial]. It solves the memory constraints and sorting bottlenecks that prevent existing web-based 3DGS renderers from functioning reliably across diverse devices, from high-end desktops to low-end mobile phones [S1, unofficial]. Unlike its siblings, [ClearView (Unified) Renderer](2460-clearview-unified-renderer.md) and [Web-Based Volume Rendering](5039-web-based-volume-rendering.md), WebSplatter replaces spin-wait-based sorting with a wait-free GPU-based radix sort and optimizes memory throughput for pre-processing, ensuring the system never becomes sort-bound and successfully renders on devices where competitors crash due to excessive memory requirements [S1, unofficial].

## How it works
WebSplatter implements a three-stage pipeline: pre-processing, sorting, and rendering [S1, unofficial]. The method relies on the standard 3DGS representation where each Gaussian is defined by a mean position $\mu \in \mathbb{R}^3$, a covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (parameterized by a rotation quaternion $q \in \mathbb{R}^4$ and a scale vector $s \in \mathbb{R}^3$), opacity $\alpha \in \mathbb{R}$, and spherical harmonics coefficients $c$ [G].

### Inputs and Outputs
*   **Input:** A set of $N$ 3D Gaussians and camera parameters including view matrix $V$, projection matrix $P$, and intrinsics [G].
*   **Output:** A 2D color image [G].

### Data Structures
The system uses GPU buffers to store Gaussian attributes and sorting keys [G]. Gaussian attributes include position, rotation, scale, opacity, and SH coefficients [G]. Sorting keys are derived from the depth of the projected Gaussian centers [G]. Exact byte layouts and buffer sizes are not given in the sources.

### Numbered Steps
1.  **Pre-processing:** Transform Gaussian centers from world space to camera space using $V$, then project to screen space using $P$ [G]. Compute the 2D covariance matrix for rasterization [G]. Calculate sorting keys based on depth [G].
2.  **Sorting:** Perform a GPU-based radix sort on the keys to order Gaussians back-to-front [S1, unofficial]. The implementation must be wait-free to avoid hardware-specific busy-waiting stalls [S1, unofficial].
3.  **Rendering:** Iterate through the sorted Gaussians and rasterize them as screen-aligned quads or pixel sets [G]. Perform alpha blending in screen space using the standard 3DGS compositing formula [G].

### Formulas
Screen-space alpha compositing follows the standard 3DGS order:
$$ C = \sum_{i=1}^{N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $c_i$ is the color and $\alpha_i$ is the opacity of the $i$-th Gaussian in sorted order [G].

### Parameters and Typical Values
*   **Radix Sort Bits:** Not given in the sources.
*   **Scene Complexity:** Tested scenes range from 0.34M splats (van gogh) to 6.13M splats (bicycle) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Apple M1/M-Series Architecture:** Spin-wait-based sorting fails on Apple M1 chips due to lack of guarantees for workgroup execution order, leading to significant busy-waiting [S1, unofficial]. WebSplatter's wait-free design avoids this [S1, unofficial].
*   **Memory Constraints:** Low-end devices (e.g., Oppo Find X2, iPhone 15 Pro Max) may crash if pre-processing or sorting memory requirements exceed hardware limits [S1, unofficial].
*   **Firefox WebGPU Instability:** Firefox may block WebGPU at startup with a blocklist error or report unreliable timestamp queries due to browser bugs [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_2d_covariance(cov_3d, view_jacobian):
    # Standard 3DGS 2D covariance projection [G]
    J = view_jacobian[:, :2]
    W = cov_3d[:2, :2]
    return J @ W @ J.T

def inv_2x2(M):
    # Inverse of a 2x2 matrix [G]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [[M[1][1] / det, -M[0][1] / det], [-M[1][0] / det, M[0][0] / det]]

def web_splatter_pipeline(gaussians, camera):
    # Step 1: Pre-processing
    projected = []
    for g in gaussians:
        mu_cam = camera.V @ g.mu
        mu_screen = camera.P @ mu_cam
        sigma_2d = compute_2d_covariance(g.cov_3d, camera.J)
        sort_key = int(mu_cam.z * 1000)
        projected.append({'g': g, 'mu_screen': mu_screen, 'sigma_2d': sigma_2d, 'sort_key': sort_key})

    # Step 2: Sorting
    # Wait-free GPU radix sort on depth keys; exact bit-pass configuration not given [G]
    projected.sort(key=lambda x: x['sort_key'])

    # Step 3: Rendering
    width, height = camera.width, camera.height
    color_buffer = [0.0] * (width * height)
    alpha_buffer = [0.0] * (width * height)
    for item in projected:
        g = item['g']
        mu = item['mu_screen']
        sigma = item['sigma_2d']
        y_min = max(0, int(mu.y - 2 * sigma[0][0]**0.5))
        y_max = min(height, int(mu.y + 2 * sigma[0][0]**0.5) + 1)
        x_min = max(0, int(mu.x - 2 * sigma[1][1]**0.5))
        x_max = min(width, int(mu.x + 2 * sigma[1][1]**0.5) + 1)
        sigma_inv = inv_2x2(sigma)
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                pixel_idx = y * width + x
                dx = x - mu.x
                dy = y - mu.y
                dist_sq = dx * sigma_inv[0][0] * dx + 2 * dx * sigma_inv[0][1] * dy + dy * sigma_inv[1][1] * dy
                alpha = g.opacity * exp(-0.5 * dist_sq)
                if alpha > 0:
                    color_buffer[pixel_idx] = color_buffer[pixel_idx] * (1 - alpha) + g.color * alpha
                    alpha_buffer[pixel_idx] = min(1.0, alpha_buffer[pixel_idx] + alpha)
    return color_buffer
```

## Operating characteristics
*   **Time Complexity:** The system is never sort-bound [S1, unofficial]. On high-end GPUs (RTX 3070, Apple M-series, Redmi K70 Pro), it is render-bound, with rasterization consuming 51.8% to 62.6% of frame time [S1, unofficial]. On low-end GPUs (MX350, Intel NUC iGPU), it is pre-process-bound, consuming up to 47.2% due to limited memory throughput [S1, unofficial].
*   **Memory Complexity:** Optimized to fit within the memory constraints of mobile devices, successfully rendering on devices with limited VRAM where other WebGPU implementations crash [S1, unofficial].
*   **Measured Performance:**
    *   **RTX 3070:** Median frame time of 9.497 ms on the garden scene (5.8M splats), a 1.52× speedup over the fastest competing WebGPU implementation [S1, unofficial].
    *   **MacBook Air M4:** 1.06× faster than baseline [S1, unofficial]. P99 latency of 116.851 ms with a standard deviation of 22.303 ms on the garden scene [S1, unofficial].
    *   **Redmi K70 Pro:** 1.18× faster than baseline [S1, unofficial]. Renders truck scene (2.5M splats) in 52.7 ms without crashing [S1, unofficial].
    *   **Intel NUC iGPU:** 2.26× faster than baseline [S1, unofficial].
    *   **Scalability:** On MX350, scaling from 0.3M to 5.8M splats increases frame time by ~143 ms, compared to >280 ms for KeKsBoTer/web-splat (2.1× speedup on largest scene) [S1, unofficial].
*   **Strengths:**
    *   Cross-device compatibility (renders on all tested devices, including low-end mobile) [S1, unofficial].
    *   Wait-free sorting avoids hardware-specific bottlenecks (e.g., Apple M1) [S1, unofficial].
    *   Low variance in frame time, mitigating micro-stuttering [S1, unofficial].
    *   Visual fidelity comparable to native CUDA implementation [S1, unofficial].
*   **Limitations:**
    *   Relies on WebGPU, which has browser compatibility issues (e.g., Firefox blocklists, unstable timestamp queries) [S1, unofficial].
    *   Pre-processing cost grows faster than rendering cost as scene complexity increases on low-end devices [S1, unofficial].

## Background
WebSplatter was introduced in the paper "WebSplatter: Enabling Cross-Device Efficient Gaussian Splatting in Web Browsers via WebGPU" [S1, unofficial]. It addresses the limitations of previous web-based 3DGS renderers, which suffered from poor performance on certain hardware (due to spin-wait sorting) and memory crashes on mobile devices [S1, unofficial]. The method builds on the 3DGS algorithm [S1, unofficial] and leverages the WebGPU API for efficient GPU computation. It is a pure client-side renderer, requiring only a file server as a backend, as defined by its parent architecture [5040-pure-client-side-renderers.md].

## Sources
[S1] WebSplatter: Enabling Cross-Device Efficient Gaussian Splatting in Web Browsers via WebGPU, https://doi.org/10.48550/arxiv.2602.03207, fetched 2026-10-26 (unofficial)
