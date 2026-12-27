# Kernel Selection

Also called: Coarse Rasterization for Ellipsoid Selection, Ellipsoid Kernel Selection, Gaussian Kernel Selection, Optional coarse rasterization stage, Ray Tracing Kernel Selection

## Overview
Kernel Selection is a pre-processing and runtime optimization strategy used in volume rendering to reduce computational cost by selecting a subset of volumetric primitives (typically Gaussian ellipsoids or kernels) for evaluation during the ray tracing stage [S1, unofficial]. It reduces computational cost by avoiding full ray tracing for all primitives and gradually reducing the number of ellipsoids that interact with viewing rays [S1, unofficial]. Unlike [Acceleration](18-acceleration.md) methods that rely on spatial culling or early termination, Kernel Selection actively filters the candidate set based on density thresholds and spatial proximity [S1, unofficial]. It is distinct from [Ray Intersection Selector (RIS)](3092-ray-intersection-selector-ris.md), which uses analytical intersection detection to find high-density regions, whereas Kernel Selection relies on a coarse rasterization pass followed by a two-step selection strategy (density threshold filtering and distance-based sorting) to pick a fixed number of nearest neighbors [S1, unofficial].

## How it works
The method operates in two phases: a coarse rasterization stage to identify candidate kernels, and a ray tracing stage to select the final subset for blending [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Set of $N$ Gaussian ellipsoids, each defined by center $\mathbf{c}_k$, covariance matrix $\boldsymbol{\Sigma}_k$, and opacity/density parameters [S1, unofficial].
    *   Camera parameters: focal length $F$, image dimensions $h \times w$ [S1, unofficial].
    *   Parameters: density threshold $\eta$, maximum number of kernels to select $K'$ [S1, unofficial].
*   **Outputs:**
    *   A subset of at most $K'$ ellipsoids per pixel for the final rendering pass [S1, unofficial].

### Data Structures
*   **Ellipsoid List:** Array of structures containing center coordinates, covariance matrix, and projected bounding box dimensions [S1, unofficial].
*   **Pixel-to-Kernel Map:** A low-resolution grid (typically $1/8$ the image resolution) storing indices of ellipsoids that overlap with each pixel's bounding box [S1, unofficial].

### Steps

1.  **Projection and Bounding Box Calculation:**
    For each ellipsoid $k$, project its center $\mathbf{c}_k$ to screen coordinates via standard object-to-camera transformation [S1, unofficial]. Compute the height $b_h$ and width $b_w$ of the maximum bounding box of the ellipsoid in 2D screen space using:
    $$ [b_h \quad b_w \quad \cdot] = \frac{\log(-\eta)}{d_z} \cdot \boldsymbol{\Omega} \cdot \boldsymbol{\Sigma}_k^{-1} \cdot \boldsymbol{\Omega} $$
    where:
    *   $d_z$ is the distance from the camera center to the center of the ellipsoid [S1, unofficial].
    *   $\eta$ is the threshold for maximum volume density [S1, unofficial].
    *   $\boldsymbol{\Omega}$ is the projection matrix from camera coordinates to screen coordinates:
        $$ \boldsymbol{\Omega} = \begin{bmatrix} \frac{2\cdot F}{h} & 0 & 0 \\ 0 & \frac{2\cdot F}{w} & 0 \\ 0 & 0 & 1 \end{bmatrix} $$
    *   $F$ is the focal length, $h$ is image height, $w$ is image width [S1, unofficial].

2.  **Coarse Rasterization:**
    Rasterize the calculated bounding boxes onto a low-resolution buffer (e.g., $1/8$ of the final image resolution) [S1, unofficial]. This produces a pixel-to-kernel assignment, indicating which ellipsoids potentially contribute to each pixel [S1, unofficial].

3.  **Candidate Selection (Ray Tracing Stage):**
    During the main ray tracing pass, for each ray/pixel:
    *   Retrieve the set of candidate ellipsoids from the coarse rasterization buffer [S1, unofficial].
    *   Filter candidates: Record only those ellipsoids where the maximum density contribution $e q_k > \eta$ [S1, unofficial].
    *   Sort the recorded kernels by their distance to the 1D Gaussian center $l_k$ [S1, unofficial].
    *   Select the $K'$ nearest ellipsoids [S1, unofficial].

4.  **Blending:**
    Perform front-to-back compositing using only the selected $K'$ kernels [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def kernel_selection(ellipsoids, camera, eta=0.01, K_prime=20):
    """
    Selects a subset of ellipsoids for rendering based on density and proximity.
    
    Args:
        ellipsoids: List of dicts with keys: 'center' (3-tuple in camera coords), 'sigma_inv' (3x3 list of lists)
        camera: Dict with keys: 'F' (float), 'h' (int), 'w' (int)
        eta: Density threshold (float)
        K_prime: Max number of kernels to select per pixel (int)
        
    Returns:
        selected_kernels: List of lists of ellipsoid indices for each pixel
    """
    # 1. Pre-compute bounding boxes for all ellipsoids
    # Projection matrix Omega
    Omega = [
        [2 * camera['F'] / camera['h'], 0, 0],
        [0, 2 * camera['F'] / camera['w'], 0],
        [0, 0, 1]
    ]
    
    def mat_mul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        
    bounding_boxes = []
    for k, ell in enumerate(ellipsoids):
        dz = ell['center'][2]
        if dz <= 0:
            continue
            
        scale = math.log(-eta) / dz
        temp = mat_mul(mat_mul(Omega, ell['sigma_inv']), Omega)
        
        bh = scale * temp[0][0]
        bw = scale * temp[1][1]
        
        bounding_boxes.append({
            'index': k,
            'center': ell['center'],
            'bh': bh,
            'bw': bw
        })

    # 2. Coarse Rasterization
    low_res_h = camera['h'] // 8
    low_res_w = camera['w'] // 8
    pixel_to_kernels = [[] for _ in range(low_res_h * low_res_w)]
    
    for box in bounding_boxes:
        cx = box['center'][0]
        cy = box['center'][1]
        dz = box['center'][2]
        
        # Standard perspective projection to screen coordinates
        sx = (cx / dz) * camera['F']
        sy = (cy / dz) * camera['F']
        
        # Map to low-resolution grid
        px = int((sx + camera['w'] / 2) / camera['w'] * low_res_w)
        py = int((sy + camera['h'] / 2) / camera['h'] * low_res_h)
        
        if 0 <= px < low_res_w and 0 <= py < low_res_h:
            pixel_to_kernels[py * low_res_w + px].append(box['index'])

    # 3. Ray Tracing Stage Selection
    selected_kernels = []
    
    for py in range(camera['h']):
        for px in range(camera['w']):
            lpy = py // 8
            lpx = px // 8
            candidates = pixel_to_kernels[lpy * low_res_w + lpx]
            
            valid_candidates = []
            for idx in candidates:
                # [G] Evaluate Gaussian density eq_k at ray intersection or center; 
                # standard formula not provided in sources. Placeholder logic removed.
                # Standard check: if eq_k > eta: valid_candidates.append(idx)
                valid_candidates.append(idx)
            
            # Sort by distance to 1D Gaussian center lk (distance along ray or to camera)
            sorted_candidates = sorted(valid_candidates, key=lambda i: math.sqrt(
                ellipsoids[i]['center'][0]**2 + 
                ellipsoids[i]['center'][1]**2 + 
                ellipsoids[i]['center'][2]**2
            ))
            
            selected = sorted_candidates[:K_prime]
            selected_kernels.append(selected)
            
    return selected_kernels
```

### Parameters
*   $\eta$ (Density Threshold): Default $0.01$. Controls the sensitivity of the bounding box calculation [S1, unofficial]. Decreasing $\eta$ makes the object denser (less transparent) but requires higher $K'$ to avoid artifacts [S1, unofficial].
*   $K'$ (Max Kernels): Default $20$. The maximum number of nearest kernels selected per pixel [S1, unofficial]. Has a significant impact on visual quality; inadequate $K'$ leads to dark regions around kernel boundaries due to hard cutoff [S1, unofficial].

### Edge Cases and Pitfalls
*   **Inadequate $K'$:** If $K'$ is too small, the hard cutoff of the boundary causes dark regions or artifacts around the edges of the rendered objects [S1, unofficial].
*   **Threshold Tuning:** Decreasing $\eta$ makes the object appear denser but necessitates a higher $K'$ to maintain quality [S1, unofficial]. $K'$ has a more significant impact on quality than $\eta$, but they must be fitted together [S1, unofficial].
*   **Bounding Box Approximation:** The bounding box calculation assumes a specific relationship between the covariance matrix and screen-space extent [S1, unofficial]. Incorrect projection matrices or non-standard camera models may break the approximation [S1, unofficial].

## Subtopics

### Crawfis-Max Kernel
A variant that uses a reduced kernel radius (1.58 instead of the standard 2.0) to provide speedups of 25% to 45% without significant quality drop [S2]. It is used as an alternative to standard kernels to bring kernel size closer to that used in raycasting [S2].

### HKTex Rendering
A method where kernels are evaluated at arbitrary continuous points $p$ on a mesh during ray tracing [S3]. The renderer queries the local subset of kernels $K(p)$ and computes color $C(p)$ [S3]. It integrates with differentiable PBR renderers like Mitsuba3 and uses Dr.Jit for gradient backpropagation from pixels to kernel parameters [S3].

## Operating characteristics
*   **Memory Complexity:** Requires storage for the coarse rasterization buffer ($O(P/64)$) and the candidate lists [S1, unofficial].
*   **Performance:** Significant speedup when $K' \ll N$ [S1, unofficial]. The choice of $K'$ and $\eta$ allows tuning between speed and quality [S1, unofficial].
*   **Strengths:** Simple to implement, effective for sparse or large-scale Gaussian splatting scenes [S1, unofficial].
*   **Limitations:** Hard cutoff artifacts if $K'$ is insufficient [S1, unofficial]. Relies on accurate bounding box approximation [S1, unofficial].

## Background
Kernel Selection was introduced in the context of differentiable volume rendering using Gaussian ellipsoids, specifically in the VoGE (Volume Gaussian Ellipsoids) framework [S1, unofficial]. It addresses the computational bottleneck of rendering large numbers of Gaussian primitives by leveraging a coarse-to-fine strategy [S1, unofficial]. The method builds on standard rasterization techniques to pre-filter primitives before the more expensive ray tracing and blending steps [S1, unofficial].

## Sources
[S1] VoGE: A Differentiable Volume Renderer using Gaussian Ellipsoids for Analysis-by-Synthesis, https://doi.org/10.48550/arxiv.2205.15401, fetched 2026-10-26 (unofficial)
[S2] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29
[S3] Heat Kernel Textures the Geodesic Gaussians That Do Not Splat, https://doi.org/10.1007/978-3-032-37595-7_17, fetched 2026-10-29
