# Standard Ray Casting

Also called: Direct Volume Rendering (Raycasting), Ray shooting

## Overview
Standard Ray Casting is a foundational image-order direct volume rendering method that projects rays from the camera through each pixel into a 3D scalar field to compute final pixel colors by integrating optical properties along the ray path [S1, unofficial][S2, unofficial]. It solves the problem of visualizing semi-transparent volumetric data by sampling the density field, mapping values to color and opacity via a transfer function, and compositing these contributions from the near intersection point ($t_{near}$) to the far intersection point ($t_{far}$) using front-to-back accumulation [S2, unofficial][S6, unofficial][S7]. It sets itself apart from [Maximum Intensity Projection (MIP)](10702-maximum-intensity-projection-mip.md) by preserving depth cues and transparency rather than discarding occluded structures, and from [Splatch](9863-splatch.md) by accumulating interpolated samples along the ray rather than projecting voxel contributions onto the screen [S2, unofficial].

## How it works
**Inputs**: A 3D scalar volume grid $V$ with dimensions $D_x \times D_y \times D_z$, a camera definition (origin $\mathbf{o}$, direction $\mathbf{d}$, field of view $\theta$), a transfer function $T(V) \rightarrow (\mathbf{c}, \alpha)$, and a sampling step size $\Delta t$ (or number of samples $N$) [G].
**Outputs**: A 2D image where each pixel $(x, y)$ has a final color $\mathbf{C}_{out}$ and accumulated opacity $\alpha_{out}$ [G].

**Data Structures**:
*   **Volume Grid**: A 3D array of scalar values [G]. Access is typically via trilinear interpolation of the 8 surrounding voxels [G].
*   **Transfer Function**: A mapping from scalar density to RGBA. Often implemented as a piecewise linear function defined by control points $(v_i, \mathbf{c}_i, \alpha_i)$ [S5].

**Algorithm Steps**:

1.  **Ray Definition**: For each pixel $(x, y)$ in the image plane, define a ray $r(t) = \mathbf{o} + t\mathbf{d}$ [G]. The ray direction $\mathbf{d}$ is computed from the camera's field of view and pixel coordinates using $D = \text{normalize}(u \cdot \tan(\theta/2), v \cdot \tan(\theta/2), -1)$, where $(u,v)$ are normalized pixel coordinates in $[-1, 1]$ [S3]. The ray is intersected with the volume's axis-aligned bounding box (AABB) to find the entry parameter $t_{near}$ and exit parameter $t_{far}$ [G].
2.  **Sampling Loop**: Iterate along the ray from $t_{near}$ to $t_{far}$ with step size $\Delta t = (t_{far} - t_{near}) / N$ [G]. For each sample index $i$:
    *   Compute sample position: $\mathbf{p}_i = r(t_{near} + i \cdot \Delta t)$ [G].
    *   Retrieve scalar value: $v_i = V(\mathbf{p}_i)$ using trilinear interpolation [S2, unofficial].
    *   **Classification**: Map $v_i$ to color $\mathbf{c}_i$ and opacity $\alpha_i$ using the transfer function $T(v_i)$ [S5].
    *   **Opacity Correction**: If $\alpha_i$ represents a discrete probability, correct it for the continuous step size using Beer-Lambert law: $\alpha_i = 1 - e^{-\sigma_i \Delta t}$, where $\sigma_i$ is the extinction coefficient derived from $v_i$ [G].
    *   **Shading**: (Optional) Compute the gradient $\nabla V(\mathbf{p}_i)$ to estimate a surface normal, then apply a shading model (e.g., Phong) to modify $\mathbf{c}_i$ [S5].
    *   **Compositing**: Update the accumulated color $\mathbf{C}_{acc}$ and opacity $\alpha_{acc}$ using the front-to-back equation:
        $$
        \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c}_i \cdot \alpha_i
        $$
        $$
        \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_i
        $$
        Initialize $\mathbf{C}_{acc} = (0,0,0)$ and $\alpha_{acc} = 0$ before the loop [G].
3.  **Final Output**: Set the pixel color $\mathbf{C}_{out} = \mathbf{C}_{acc}$ and opacity $\alpha_{out} = \alpha_{acc}$ [G].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def standard_ray_casting(volume, camera, transfer_function, step_size, background_color=(0.0, 0.0, 0.0)):
    o = camera.origin
    d = camera.direction
    
    # Intersect ray with volume AABB to find t_near and t_far [G]
    t_near, t_far = intersect_aabb(o, d, volume.min_corner, volume.max_corner)
    
    if t_near > t_far:
        return background_color

    c_acc = (0.0, 0.0, 0.0)
    alpha_acc = 0.0
    
    t = t_near
    while t < t_far:
        p = o + d * t
        v = volume.trilinear_interpolate(p)
        c, alpha = transfer_function(v)
        
        # Opacity correction for continuous step size [G]
        alpha_corrected = 1.0 - math.exp(-alpha * step_size)
        
        # Front-to-back compositing [S2, unofficial]
        weight = (1.0 - alpha_acc) * alpha_corrected
        c_acc = (c_acc[0] + weight * c[0], c_acc[1] + weight * c[1], c_acc[2] + weight * c[2])
        alpha_acc = alpha_acc + weight
        
        t += step_size
        
    return c_acc, alpha_acc

def intersect_aabb(origin, direction, min_corner, max_corner):
    t_min = (min_corner[0] - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    t_max = (max_corner[0] - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    if t_min > t_max: t_min, t_max = t_max, t_min
    
    for i in range(1, 3):
        t1 = (min_corner[i] - origin[i]) / direction[i] if direction[i] != 0 else float('inf')
        t2 = (max_corner[i] - origin[i]) / direction[i] if direction[i] != 0 else float('-inf')
        if t1 > t2: t1, t2 = t2, t1
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
        
    if t_max < t_min:
        return float('inf'), float('-inf')
    return t_min, t_max
```

**Parameters**:
*   **Sampling Step ($\Delta t$)**: Controls the distance between samples. Smaller steps increase accuracy but reduce performance [S5].
*   **Transfer Function**: Defines the mapping from density to optical properties. Typically piecewise linear [S5].
*   **Field of View ($\theta$)**: Determines the camera's viewing angle [S3].
*   **Clipping Range**: Optional sub-volume bounds to limit rendering to specific regions [S5].

**Edge Cases and Pitfalls**:
*   **Aliasing**: Standard ray casting is prone to aliasing artifacts if the sampling rate is insufficient relative to the Nyquist frequency of the volume data [S5].
*   **Parallel Projection Ambiguity**: In parallel projections, rotation animations can be ambiguous because views from opposite directions may appear identical except for a reflection [S4, book].
*   **Performance**: Straightforward implementations are relatively slow, especially for larger volumes and small sampling steps [S5].
*   **Memory Access**: Full image order implementations suffer from incoherent memory accesses [S8].

## Subtopics

### [Volume Ray Casting](2350-volume-ray-casting.md)
A variant that emphasizes early ray termination to skip opaque regions, significantly reducing computation compared to back-to-front methods.

### [VCP Ray-Casting Algorithm](10664-vcp-ray-casting-algorithm.md)
Uses a Vector-to-Closest-Point grid to render smooth surfaces with varying step sizes, differing from standard scalar field rendering.

### [Volume Raycasting (Ray Driven)](17478-volume-raycasting-ray-driven.md)
A simple implementation that may omit interpolation for direct voxel access and supports limited depth raycasting.

### [Front-to-Back Ray Casting with Iso-value Thresholding](19677-front-to-back-ray-casting-with-iso-value-thresholding.md)
Filters samples by an iso-value threshold before compositing, acting as a density cutoff.

### [Forward Raymarching Volume Rendering](20859-forward-raymarching-volume-rendering.md)
Optimized for WebGL 1, using fixed iteration counts for MIP or ISO rendering without accumulated opacity.

### [V-Buffer image order ray casting](21775-v-buffer-image-order-ray-casting.md)
Traverses volume cells explicitly to generate interpretable scientific representations rather than photorealistic images.

### Distance-based Projection
A variation that projects the distance to reach an accumulated value, where the output $C(R)$ is determined by the distance $C$ along the ray: $C(R) = C$ [S6, unofficial].

### Ray Casting for Normal Maps
A technique using NVIDIA OptiX to query normal maps on reconstructed meshes by casting hundreds of thousands of rays per map (e.g., 640x480) on hardware like the RTX 3090 GPU [S7]. It is resource-intensive due to the high ray count [S7].

### Full Image Order
A method where rays are cast through pixel centers and samples are organized into planes parallel to the image plane. It eliminates the warp step of shear-warp but suffers from increased complexity in data handling and loss of coherent memory accesses, with trilinear interpolation costing 7 multiplications per sample [S8].

## Operating characteristics
*   **Time Complexity**: The brute-force effort scales linearly with the number of samples per ray and the number of pixels, effectively $O(N_{pixels} \cdot N_{samples})$. Without acceleration structures, it can approach $O(n^3)$ for an $n^3$ volume if all voxels are visited [S1, unofficial].
*   **Memory Complexity**: Requires storage for the volume data and intermediate buffers for accumulation [G].
*   **Performance**: Straightforward software implementations are relatively slow, especially for large volumes and small sampling steps [S5]. Performance is heavily dependent on the efficiency of interpolation and memory access patterns [S8].
*   **Strengths**: Provides high-quality images without over-sampling if implemented correctly [S8].
*   **Limitations**: Prone to aliasing without additional sampling, computationally expensive for dense primary visibility compared to rasterization, and suffers from incoherent memory accesses in full image order implementations [S3][S8].

## Background
Ray casting was pioneered by Arthur Appel in 1968 as a method to address the hidden surface problem in solid modeling and to incorporate shading and shadows for realistic machine-generated images [S3]. It gained prominence in real-time applications in the early 1990s, notably in id Software's *Wolfenstein 3D* (1992), where it efficiently rendered pseudo-3D labyrinths from 2D grid maps [S3]. In volume rendering, it emerged in the early 1980s as one of the four major groups of techniques, alongside splatting, shear/warp projection, and hardware-assisted texture mapping [S1, unofficial]. It is widely used in medical imaging (CT/MRI) to composite semitransparent volumes and reveal internal structures [S3].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
[S2] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
[S3] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S4] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S5] Direct Volume Rendering, https://www.cg.tuwien.ac.at/courses/Visualisierung/2007-2008/Beispiel1/alsallakh_banova/index.htm, fetched 2026-11-03
[S6] Direct Volume Rendering Direct Volume Rendering. What is volume rendering?. Accumulate information along 1 dimension line through volume. Volume rendering vs. isosurfaces. No intermediate geometry No, https://www.slideserve.com/lenci/direct-volume-rendering, fetched 2026-10-25 (unofficial)
[S7] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
[S8] Shear-image order ray casting volume rendering, https://doi.org/10.1145/641480.641510, fetched 2026-10-31
