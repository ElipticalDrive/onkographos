# Half-Precision Rasterization with Cholesky Covariance and Local Coordinates

Also called: FP16 Rasterization with Cholesky and Local Coordinates

## Overview
This method optimizes the rasterization stage of 3D Gaussian Splatting by executing the entire pipeline in half-precision (fp16) to maximize memory bandwidth and load/store throughput [S1, unofficial]. It specifically addresses numerical instability in fp16 by replacing conic covariance representations with Cholesky factors and using local coordinates to prevent overflow [S1, unofficial]. It builds on [Cholesky Parameterisation for Gaussian Splats](3120-cholesky-parameterisation-for-gaussian-splats.md) to guarantee positive-definiteness and prioritizes memory efficiency over arithmetic speedup, which is negligible on commodity GPUs where packed half and single precision share math throughput [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\mathcal{S}$, each defined by a mean $\mathbf{t}$, a $3 \times 3$ covariance matrix $\Sigma_{3D}$ (parameterized via Cholesky), and spherical harmonic (SH) coefficients [S1, unofficial]. Camera parameters (view and projection matrices) are required for transformation [G].
*   **Output:** A rendered image produced via front-to-back alpha compositing [S1, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** All attributes are stored in fp16 to halve the DRAM and on-chip local storage footprint [S1, unofficial]. The inverse covariance $\Sigma^{-1}$ is stored as its lower triangular Cholesky factor $L$ such that $\Sigma^{-1} = LL^\top$ [S1, unofficial]. For 2D screen-space, this requires exactly three elements ($l_0, l_1, l_2$) [S1, unofficial].
*   **SH Compression:** Coefficients are packed into a 32-byte representation using YCoCg-R color-space conversion, square-root gamma quantization (6 bits luma, 4 bits chroma), and per-basis percentile scaling [S1, unofficial]. This reduces bandwidth from 192 bytes (fp32) to 32 bytes [S1, unofficial].
*   **Coordinates:** Positions are stored relative to the macro-tile center instead of absolute screen-space coordinates to keep intermediate products within fp16 range [S1, unofficial].

**Steps:**
1.  **Global Projection and SH Evaluation:** A single kernel replaces three separate DRAM-bound passes [S1, unofficial]. Each thread processes one Gaussian end-to-end: camera-space transformation, 2D covariance computation via Jacobian projection, Cholesky decomposition of the inverse covariance, inline view-direction computation, and degree-3 spherical harmonics evaluation [S1, unofficial].
2.  **Tile Rasterization:** Gaussians are assigned to macro-tiles [S1, unofficial]. Within a tile, positions are treated as relative to the macro-tile center to prevent overflow in the products $l_k \cdot dx$ and $l_k \cdot dy$ [S1, unofficial]. For each pixel $(x, y)$, the offset $(dx, dy) = \mathbf{p} - \boldsymbol{\mu}$ is computed using local coordinates [S1, unofficial].
3.  **Mahalanobis Distance Calculation:** The distance $q$ is computed using the Cholesky factors to avoid cancellation [S1, unofficial]:
    $$ q = (l_0 \cdot dx + l_1 \cdot dy)^2 + (l_2 \cdot dy)^2 $$
    Here, $l_0, l_1, l_2$ are elements of $L$, and $(dx, dy)$ are the local pixel offsets [S1, unofficial].
4.  **Alpha Compositing:** Front-to-back blending is applied [S1, unofficial]. A scheduling buffer $\mathcal{R}$ decouples variable-rate mask compaction from fixed-rate blending, with a drain batch size of $B_d = 64$ [S1, unofficial].
5.  **SH Decoding:** Coefficients are decoded using a pure fp16 SIMD pipeline with byte-permute instructions for bitfield extraction, avoiding integer-to-float conversions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rasterize_tile(tile_center, tile_w, tile_h, gaussians, camera):
    """
    Rasterize a single tile using half-precision arithmetic.
    tile_center: (x, y) macro-tile center in screen space.
    tile_w, tile_h: Tile dimensions in pixels.
    gaussians: List of Gaussian objects with fp16 attributes.
    camera: Camera parameters for projection.
    """
    # Initialize accumulators
    image = [[0.0] * tile_w for _ in range(tile_h)]
    alpha = [[0.0] * tile_w for _ in range(tile_h)]

    # Filter and sort gaussians for this tile
    tile_gaussians = [g for g in gaussians if in_tile(g, tile_center)]
    tile_gaussians.sort(key=lambda g: g.depth)

    for g in tile_gaussians:
        # 1. Global projection and SH evaluation (per-thread end-to-end)
        mu_cam = camera.transform_to_camera(g.mean_3d)
        mu_screen = camera.project(mu_cam)
        J = camera.jacobian_at(mu_cam)
        Sigma_2d = J @ g.Sigma_3d @ J.T
        # Cholesky decomposition of inverse covariance (2x2)
        a, b, c = Sigma_2d[0][0], Sigma_2d[0][1], Sigma_2d[1][1]
        l0 = math.sqrt(a)
        l1 = b / l0
        l2 = math.sqrt(c - l1**2)
        # Inline view direction and degree-3 SH evaluation
        view_dir = camera.view_direction(g.mean_3d)
        color = evaluate_sh_degree3(g.sh_coeffs, view_dir)

        # 2. Tile rasterization with local coordinates
        for dy in range(tile_h):
            for dx in range(tile_w):
                # Pixel position relative to tile center
                pixel_local = (dx, dy)
                # Gaussian center relative to tile center
                mu_local = (mu_screen.x - tile_center.x, mu_screen.y - tile_center.y)
                # Offset from Gaussian center
                off_x = pixel_local[0] - mu_local[0]
                off_y = pixel_local[1] - mu_local[1]

                # 3. Mahalanobis distance calculation
                inner = l0 * off_x + l1 * off_y
                q = inner * inner + (l2 * off_y) ** 2

                # 4. Alpha compositing (front-to-back)
                alpha_g = g.opacity * math.exp(-0.5 * q)
                alpha_in = alpha[dy][dx]
                new_alpha = alpha_in + alpha_g * (1.0 - alpha_in)
                if new_alpha > 0.0:
                    blended_color = (image[dy][dx] * alpha_in + color * alpha_g) / new_alpha
                    image[dy][dx] = blended_color
                    alpha[dy][dx] = new_alpha

    return image

def in_tile(g, tile_center):
    """Check if Gaussian bounding box overlaps tile. Standard frustum/culling logic [G]."""
    return True  # Placeholder for spatial culling logic [G]

def evaluate_sh_degree3(coeffs, view_dir):
    """Evaluate degree-3 spherical harmonics. Standard SH math [G]."""
    return coeffs  # Simplified for brevity; actual implementation uses SH basis functions [G]
```
*Note: The scheduling buffer $\mathcal{R}$ and early-out saturation checks are omitted from the pseudocode as the sources defer the exact CUDA mapping to Section 4.5 [S1, unofficial].*

**Parameters:**
*   **SH Compression:** 32-byte packed representation [S1, unofficial].
*   **Tile Size:** Not given in the sources. [S1, unofficial]
*   **Batch Size:** Drain batch $B_d = 64$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Cancellation Hazard:** Storing $\Sigma^{-1}$ as conic coefficients $(A, B, C)$ leads to catastrophic cancellation in fp16 due to mixed-sign cross terms [S1, unofficial]. Using Cholesky factors eliminates this by ensuring each term is a non-negative square [S1, unofficial].
*   **Overflow Hazard:** Absolute screen-space coordinates can cause $l_k \cdot dx$ to overflow fp16 range [S1, unofficial]. Using local coordinates relative to the macro-tile center prevents this [S1, unofficial].

## Subtopics

### Spatial-Orthogonal Cholesky Parameterization
A sibling method for parameterizing covariance. It differs in the specific constraints applied to the Cholesky factor to enforce spatial orthogonality. Choose when strict orthogonality is required. See [Spatial-Orthogonal Cholesky Parameterization](9292-spatial-orthogonal-cholesky-parameterization.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Halves the footprint in DRAM and on-chip local storage compared to fp32, doubling effective load/store throughput at each level [S1, unofficial].
*   **Performance:** On commodity GPUs, packed half and single precision share math throughput, so the benefit is memory-bound rather than compute-bound [S1, unofficial].
*   **Quality:** HiGS reaches 67.0 dB PSNR without SH compression and 55.6 dB with the 32-byte SH-compression front end enabled, producing no observable image-quality loss compared to the gsplat baseline [S1, unofficial].
*   **Strengths:** Reduced memory bandwidth, increased resident Gaussian count per processing unit, and an exact compositing algorithm [S1, unofficial].
*   **Limitations:** Requires careful handling of fp16 precision hazards, which are addressed by the Cholesky and local coordinate representations [S1, unofficial].

## Background
This method is part of the HiGS (Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting) pipeline, targeting NVIDIA Blackwell GPUs [S1, unofficial]. It addresses the memory bandwidth bottleneck in real-time 3D Gaussian Splatting by optimizing the numerical representation and rasterization pipeline for half-precision hardware [S1, unofficial].

## Sources
[S1] HiGS: A Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2606.00352, fetched 2026-10-29 (unofficial)
