# FastFDK

Also called: Cone-Beam FDK, FDK algorithm, FDK Backprojection, FDK Reconstruction, Feldkamp-Davis-Kress, Filter Backprojection (FDK), Feldkamp-Davis-Kress backprojection

## Overview
FastFDK is a closed-form analytical reconstruction algorithm for cone-beam computed tomography (CT) that transforms 2D projection data into a 3D volume by filtering the sinogram and performing weighted backprojection [S1][S6, unofficial]. It solves the problem of reconstructing a 3D density field from a series of 2D X-ray projections acquired during a rotational scan, specifically addressing the geometric divergence of cone beams which simple 2D Filtered Backprojection (FBP) cannot handle [S13, unofficial]. What sets it apart from its siblings, such as [Back-projection](2450-back-projection.md) (which lacks filtering) and [Coupled Optimization](20753-coupled-optimization.md) (which is iterative), is that FastFDK provides a direct, non-iterative solution with the shortest inference times among reconstruction methods, though it is susceptible to streaking artifacts in hard tissues and noise in soft tissues [S7]. It builds on [Filtered Backprojection and Adjoint Methods](19895-filtered-backprojection-and-adjoint-methods.md) by implementing the specific cone-beam weighting and ramp filtering required for accurate 3D reconstruction [S13, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A stack of $N$ 2D projection images (sinogram), where each image has dimensions $W \times H$ (width $\times$ height in pixels) [S12, unofficial]. The projections are ordered by angle $\theta_i$ for $i=0 \dots N-1$ [S5, unofficial].
*   **Input Geometry:** Source-to-Origin Distance (SOD, $d_{sd}$), Origin-to-Detector Distance (ODD, $d_{yd}$), pixel size ($p_s$), voxel size ($v_s$), volume dimensions ($V_x, V_y, V_z$), and angular span ($\alpha$ in degrees) [S6, unofficial].
*   **Output:** A 3D volume array of type `float` with dimensions $V_x \times V_y \times V_z$ [S6, unofficial].

**Data Structures:**
*   `m_vol`: Output volume, type `ims_float` (array of floats), size $V_x \times V_y \times V_z$ [S6, unofficial].
*   `m_img`: Temporary storage for filtered images, size $N \times W \times H$ [S6, unofficial].
*   `m_flt`: Convolution filter kernel, array of `float` size $W/2$ [S6, unofficial].
*   `m_w0`: Initial image weighting array, size $W \times H$ [S6, unofficial].
*   `m_cyl`: Cylinder mask, array of `bool` size $V_x \times V_y$ [S6, unofficial].

**Parameters:**
*   **Filter:** Ram-Lak (ramp) filter is the standard, defined as $|k|$ in Fourier space [S1]. Other windowed filters (Shepp-Logan, Hann) can be used to reduce noise [S2, unofficial].
*   **Parker Weighting:** Applied if the scan covers a full $360^\circ$ orbit to handle data redundancy; not applied for shorter arcs [S9, unofficial].

**Steps:**

1.  **Precomputation:**
    *   Adjust pixel size to be consistent with the source-to-detector distance: $p_s' = p_s \cdot \frac{d_{sd}}{d_{sd} + d_{yd}}$ [S6, unofficial].
    *   Compute initial image weighting $w_0(u, v)$ for each pixel $(u, v)$ in the detector plane:
        $$ w_0(u, v) = \frac{d_{sd}}{\sqrt{u^2 + v^2 + d_{sd}^2}} $$
        where $u = (i + 0.5 - W/2) \cdot p_s'$ and $v = (H/2 - 0.5 - j) \cdot p_s'$ for pixel indices $i, j$ [S6, unofficial].
    *   Compute the convolution filter kernel [S6, unofficial]. For a Ram-Lak filter, the odd-indexed values are:
        $$ f_k = \frac{-1}{(\pi \cdot p_s' \cdot (2k+1))^2}, \quad k=0 \dots W/2-1 $$
        The center value is $f_0 = \frac{1}{4 (p_s')^2}$ [S6, unofficial].
    *   Compute the cylinder mask: mark voxels $(x, y)$ as valid if $(2x - V_x)^2 + (2y - V_y)^2 < V_x^2$ [S6, unofficial].

2.  **Filtering:**
    *   For each projection image $I_i$ at angle $\theta_i$:
        *   Apply the initial weighting: $I_i'(u, v) = I_i(u, v) \cdot w_0(u, v)$ [S6, unofficial].
        *   Apply the ramp filter via spatial convolution using the precomputed kernel $f$ [S6, unofficial]. For each pixel $i$ from $0$ to $W-1$:
            $$ v_0 = I_i'(i) \cdot f_0 $$
            $$ \text{for } k = 0 \dots W/2-1, l = 2k+1: $$
            $$ \text{if } i-l \ge 0 \text{ and } i+l < W: v_0 += (I_i'(i-l) + I_i'(i+l)) \cdot f_k $$
            $$ \text{else if } i-l \ge 0: v_0 += I_i'(i-l) \cdot f_k $$
            $$ \text{else if } i+l < W: v_0 += I_i'(i+l) \cdot f_k $$
            $$ \text{else: break} $$
            $$ I_i''(i) = v_0 $$
        *   Store the filtered image $I_i''$ in `m_img` [S6, unofficial].

3.  **Backprojection:**
    *   Initialize `m_vol` to zero [S6, unofficial].
    *   Compute the angular step: $\Delta \theta = -\frac{\alpha \cdot \pi}{N \cdot 180}$ (negative for reverse rotation) [S6, unofficial].
    *   For each filtered projection $i$ from $0$ to $N-1$:
        *   Let $\theta_i = i \cdot \Delta \theta$ [S6, unofficial].
        *   For each voxel $(x, y, z)$ in the volume:
            *   Skip if `m_cyl[x, y]` is false [S6, unofficial].
            *   Rotate voxel coordinates to the projection frame:
                $$ x' = x \cos(\theta_i) - y \sin(\theta_i) $$
                $$ y' = y \cos(\theta_i) + x \sin(\theta_i) $$
            *   Compute the detector coordinates $(u, v)$:
                $$ u = \frac{d_{sd}}{p_s'} \frac{x'}{y' + d_{sd}} + \frac{W}{2} - 0.5 $$
                $$ v = \frac{H}{2} - \frac{d_{sd}}{p_s'} \frac{z}{y' + d_{sd}} - 0.5 $$
            *   Perform bilinear interpolation of the filtered projection $I_i''$ at $(u, v)$ to get value $val$ [S6, unofficial].
            *   Compute the cone-beam weighting factor:
                $$ w_{proj} = \left( \frac{d_{sd}}{y' + d_{sd}} \right)^2 $$
            *   Accumulate into the volume:
                $$ \text{m\_vol}[x, y, z] \leftarrow \text{m\_vol}[x, y, z] + val \cdot w_{proj} $$
            *   *Note:* Some implementations normalize by $N$ during accumulation or at the end [S6, unofficial].

4.  **Normalization:**
    *   Divide the volume values by a normalization factor. The FastFDK implementation divides by 2 [S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fastfdk(projections: np.ndarray, geometry: dict) -> np.ndarray:
    """
    Reconstructs a 3D volume from 2D projections using FastFDK.
    
    Args:
        projections: Array of shape (N, H, W) containing N projection images.
        geometry: Dict with keys:
            'sod': Source-to-Origin Distance (float)
            'odd': Origin-to-Detector Distance (float)
            'ps': Pixel size (float)
            'vs': Voxel size (float)
            'vw': Volume Width (int)
            'vh': Volume Height (int)
            'vd': Volume Depth (int)
            'na': Angular span in degrees (float)
            
    Returns:
        Volume array of shape (vd, vh, vw)
    """
    N, H, W = projections.shape
    sod = geometry['sod']
    odd = geometry['odd']
    ps = geometry['ps']
    vs = geometry['vs']
    vw, vh, vd = geometry['vw'], geometry['vh'], geometry['vd']
    na = geometry['na']
    
    # 1. Precomputation
    # Adjust pixel size
    ps_adj = ps * sod / (sod + odd)
    
    # Precompute initial image weighting w0
    u_coords = (np.arange(W) + 0.5 - W/2) * ps_adj
    v_coords = (H/2 - 0.5 - np.arange(H)) * ps_adj
    U, V = np.meshgrid(u_coords, v_coords)
    w0 = sod / np.sqrt(U**2 + V**2 + sod**2)
    
    # Precompute filter kernel (Ram-Lak) via spatial convolution coefficients
    nf = W // 2
    flt = np.zeros(nf)
    for k in range(nf):
        flt[k] = -1.0 / ((np.pi * ps_adj * (2*k + 1))**2)
    f0 = 1.0 / (4.0 * ps_adj**2)
    
    # Cylinder mask
    x_vox = np.arange(vw)
    y_vox = np.arange(vh)
    X_vox, Y_vox = np.meshgrid(x_vox, y_vox)
    cyl_mask = ((2*X_vox - vw)**2 + (2*Y_vox - vh)**2) < (vw**2)
    
    # 2. Filtering
    filtered_projections = np.zeros_like(projections)
    for i in range(N):
        # Apply weighting
        img_weighted = projections[i] * w0
        
        # Apply Ramp Filter via spatial convolution along rows (axis 1)
        filtered_row = np.zeros(W)
        for row in range(H):
            buf = img_weighted[row].copy()
            out_row = np.zeros(W)
            for col in range(W):
                v0 = buf[col] * f0
                for k in range(nf):
                    l = 2*k + 1
                    if col - l >= 0 and col + l < W:
                        v0 += (buf[col - l] + buf[col + l]) * flt[k]
                    elif col - l >= 0:
                        v0 += buf[col - l] * flt[k]
                    elif col + l < W:
                        v0 += buf[col + l] * flt[k]
                    else:
                        break
                out_row[col] = v0
            filtered_row[row] = out_row
        filtered_projections[i] = filtered_row
        
    # 3. Backprojection
    volume = np.zeros((vd, vh, vw))
    ang_step = -na * np.pi / (N * 180)
    
    for i in range(N):
        theta = i * ang_step
        cos_a = np.cos(theta)
        sin_a = np.sin(theta)
        
        # Voxel coordinates centered at origin
        x_v = (np.arange(vw) + 0.5 - vw/2) * vs
        y_v = (np.arange(vh) + 0.5 - vh/2) * vs
        z_v = (np.arange(vd) + 0.5 - vd/2) * vs
        
        X, Y, Z = np.meshgrid(x_v, y_v, z_v, indexing='ij')
        
        # Rotate voxel coordinates
        X_rot = X * cos_a - Y * sin_a
        Y_rot = Y * cos_a + X * sin_a
        
        # Compute detector coordinates
        denom = Y_rot + sod
        valid_denom = np.abs(denom) > 1e-6
        
        u = (sod / ps_adj) * X_rot / denom + W/2 - 0.5
        v = H/2 - (sod / ps_adj) * Z / denom - 0.5
        
        # Bilinear Interpolation
        u_floor = np.floor(u).astype(int)
        v_floor = np.floor(v).astype(int)
        
        u0 = np.clip(u_floor, 0, W-2)
        u1 = u0 + 1
        v0 = np.clip(v_floor, 0, H-2)
        v1 = v0 + 1
        
        du = u - u_floor
        dv = v - v_floor
        
        p00 = filtered_projections[i, v0, u0]
        p10 = filtered_projections[i, v0, u1]
        p01 = filtered_projections[i, v1, u0]
        p11 = filtered_projections[i, v1, u1]
        
        val = (1-du)*(1-dv)*p00 + du*(1-dv)*p10 + (1-du)*dv*p01 + du*dv*p11
        
        # Cone-beam weighting
        w_proj = (sod / denom)**2
        
        # Accumulate
        mask = valid_denom & cyl_mask
        volume[mask] += val[mask] * w_proj[mask]
        
    # 4. Normalization
    volume /= 2.0
    
    return volume
```

## Subtopics

### [Filtered Back-Projection for Volume Rendering](3399-filtered-back-projection-for-volume-rendering.md)
A variant (D2VR) that reconstructs density and gradients directly from 2D projections without a 3D grid, avoiding interpolation errors of grid-based DVR. Choose this for thin structures and high visual quality where a voxel grid is not required.

### [FDK Backprojection Transpose (Adjoint)](8265-fdk-backprojection-transpose-adjoint.md)
Computes the adjoint of the FDK backprojection, scattering voxel values from the 3D volume back to 2D projection panels. It is used in differentiable rendering pipelines to compute gradients with respect to the volume. Choose this when implementing gradient-based optimization loops.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot W \cdot H \cdot W)$ for filtering (spatial convolution) and $O(N \cdot V_x \cdot V_y \cdot V_z)$ for backprojection, where $N$ is the number of views, $W, H$ are detector dimensions, and $V_x, V_y, V_z$ are volume dimensions [S6, unofficial][S13, unofficial].
*   **Memory Complexity:** $O(N \cdot W \cdot H)$ for storing filtered projections and $O(V_x \cdot V_y \cdot V_z)$ for the output volume [S6, unofficial].
*   **Performance:** On a 256³ phantom with 360 views and 384x384 detectors, GPU-accelerated FDK kernels can run in ~58 ms, comparable to ASTRA's 44 ms implementation [S9, unofficial]. It consistently shows the shortest inference times compared to iterative NeRF-based methods [S7].
*   **Strengths:** Fast, stable, and widely used in clinical environments due to low computational cost [S11, unofficial]. It provides high-precision reconstructions for static objects [S1].
*   **Limitations:** Produces streaking artifacts in hard tissues and noise in soft tissues [S7]. It assumes straight-line propagation and neglects diffraction, making it valid primarily for X-rays [S15, unofficial]. It struggles with sparse views (e.g., <20 projections) [S3, unofficial].
*   **When to use:** When speed is critical and the number of projections is sufficient (typically 20-100+) [S3, unofficial]. When a direct analytical solution is preferred over iterative optimization [S11, unofficial].
*   **When not to use:** For very sparse view tomography, or when high-fidelity soft-tissue contrast is required without post-processing [S7].

## Background
The Feldkamp-Davis-Kress (FDK) algorithm is a closed-form analytical reconstruction method for cone-beam CT [S1]. It extends the 2D Filtered Backprojection (FBP) algorithm to 3D by applying a weighting factor to account for the cone angle of the X-ray beam [S13, unofficial]. It is based on the Fourier Slice Theorem, assuming that the X-ray beam travels in straight lines [S15, unofficial]. It remains one of the most fundamental and widely used algorithms in clinical CT due to its speed and simplicity [S11, unofficial].

## Sources
[S1] Dynamic Tomographic Reconstruction of Deforming Volumes, https://doi.org/10.3390/ma11081395, fetched 2026-10-26
[S2] TorchRadon: Fast Differentiable Routines for Computed Tomography, https://doi.org/10.48550/arxiv.2009.14788, fetched 2026-10-26 (unofficial)
[S3] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
[S4] cicwi/tomosipo, https://github.com/cicwi/tomosipo, fetched 2026-10-26 (unofficial)
[S5] guibo-tech/Tomographic-Reconstruction, https://github.com/guibo-tech/Tomographic-Reconstruction, fetched 2026-10-26 (unofficial)
[S6] chmike/FastFDK, https://github.com/chmike/FastFDK, fetched 2026-10-26 (unofficial)
[S7] The Adaption of Recent New Concepts in Neural Radiance Fields and Their Role for High-Fidelity Volume Reconstruction in Medical Images., https://doi.org/10.3390/s24185923, fetched 2026-10-26
[S8] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
[S9] itu-biai/torchtomo, https://github.com/itu-biai/torchtomo, fetched 2026-10-27 (unofficial)
[S10] adler-j/learned_gradient_tomography, https://github.com/adler-j/learned_gradient_tomography, fetched 2026-10-27 (unofficial)
[S11] Differential Rendering for Computed Tomography ..., https://www.cg.tuwien.ac.at/research/publications/2022/Vucenovic_2022/Vucenovic_2022-Bachelor%20thesis.pdf, fetched 2026-10-27 (unofficial)
[S12] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
[S13] hardik0001/ct-reconstruction-gpu, https://github.com/hardik0001/ct-reconstruction-gpu, fetched 2026-10-27 (unofficial)
[S14] ayush-chauhan-1202/physics-aware-ct-reconstruction, https://github.com/ayush-chauhan-1202/physics-aware-ct-reconstruction, fetched 2026-10-27 (unofficial)
[S15] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)
