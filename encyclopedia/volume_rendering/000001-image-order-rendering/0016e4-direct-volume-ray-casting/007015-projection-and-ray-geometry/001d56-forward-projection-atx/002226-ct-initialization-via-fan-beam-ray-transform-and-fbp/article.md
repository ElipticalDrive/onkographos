# CT Initialization via Fan Beam Ray Transform and FBP

Also called: MFG, Multiplicative First Guess

## Overview
This method initializes the intensity distribution of a 3D volume from pre-processed projection images to reduce calculation time and accelerate the convergence of iterative reconstruction algorithms [S1, unofficial]. It relies on identifying geometrically visible regions and applying a multiplicative update rule across all camera views [S1, unofficial]. Unlike [Cylindrical Symmetry Projector](3005-cylindrical-symmetry-projector.md) which assumes symmetry, or [Analytic 3D Gaussian Ray Tracing for Tomography](3017-analytic-3d-gaussian-ray-tracing-for-tomography.md) which models point spread functions, this method uses direct visibility masking and multiplicative weighting [S1, unofficial].

## How it works
**Inputs:** Pre-processed projection images (one per camera/view) [S1, unofficial].
**Outputs:** Initialized 3D volume intensity distribution [S1, unofficial].

**Data Structures:**
*   `sinogram`: Array of shape `[batch, 720, 720]`, dtype `float32` [S2, unofficial].
*   `sparse_sinogram`: Array of shape `[batch, 720, 720]`, dtype `float32` [S2, unofficial].
*   `ori_img`: Array of shape `[batch, 720, 720]`, dtype `float32` [S2, unofficial].
*   `sinogram_max`: Array of shape `[batch, 1]`, dtype `float32` [S2, unofficial].

**Parameters:**
*   `r`: Subsampling stride for the sinogram along the first axis (angular/detector axis) [S2, unofficial].
*   `N`: Number of cameras/views [S1, unofficial].

**Steps:**
1.  **Identify Visible Regions:** Determine regions inside the volume such that their intensity values are non-zero for all cameras [S1, unofficial].
2.  **Zero Out Non-Visible Voxels:** Set the intensity value of any voxel outside these identified regions to zero [S1, unofficial].
3.  **Compute Reference Image:** Convert input images to CPU numpy arrays, initialize the output arrays, compute the sinogram via a Fan beam ray transform, compute the reference image `ori_img` via Filtered Back Projection (FBP) of the sinogram, store the sinogram maximum value, subsample the sinogram along the first axis with stride `r`, and resize the subsampled result to `[720, 720]` [S2, unofficial].
4.  **Multiplicative Update:** For each voxel in the visible regions, multiply its weight $R_{ij}$ by the corresponding projection pixel intensity $P_i$ for each camera, multiply this product by the voxel's current intensity, and normalize by raising the result to the power of $1/N$ to ensure continuity of the relative field amplitude [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import cv2

def initialize_volume_mfg(projection_images, num_cameras, subsampling_stride, volume_shape):
    batch_size = len(projection_images)
    sinogram = np.zeros((batch_size, 720, 720), dtype=np.float32)
    sparse_sinogram = np.zeros((batch_size, 720, 720), dtype=np.float32)
    ori_img = np.zeros((batch_size, 720, 720), dtype=np.float32)
    sinogram_max = np.zeros((batch_size, 1), dtype=np.float32)

    for i in range(batch_size):
        img_i = np.array(projection_images[i], dtype=np.float32)
        # [S2, unofficial] Fan beam ray transform implementation not provided in sources.
        sinogram[i] = np.zeros_like(img_i)
        # [S2, unofficial] Filtered Back Projection implementation not provided in sources.
        ori_img[i] = np.zeros_like(img_i)
        sinogram_max[i] = np.max(sinogram[i])
        t = np.copy(sinogram[i, ::subsampling_stride, :])
        sparse_sinogram[i] = cv2.resize(t, (720, 720), interpolation=cv2.INTER_LINEAR)

    # [S1, unofficial] Visibility mask computation depends on camera geometry; not provided in sources.
    visible_mask = np.ones(volume_shape, dtype=bool)
    volume = np.zeros(volume_shape, dtype=np.float32)

    for voxel_idx in np.argwhere(visible_mask):
        voxel_intensity = volume[tuple(voxel_idx)]
        product = 1.0
        for cam_idx in range(num_cameras):
            # [S1, unofficial] Pixel coordinate mapping and weight R_ij calculation not provided in sources.
            # [G] Standard ray-tracing would compute pixel intensity and voxel weight here.
            pixel_intensity = 1.0
            weight = 1.0
            product *= (weight * pixel_intensity)

        new_value = voxel_intensity * product
        final_value = new_value ** (1.0 / num_cameras)
        volume[tuple(voxel_idx)] = final_value

    return volume
```

**Edge Cases and Pitfalls:**
*   **Precision:** The multiplicative update can lead to numerical underflow or overflow if intensities are very small or large [G].
*   **Boundaries:** Voxels near the boundary of the volume may not be visible to all cameras, leading to zero intensity if not handled by the visibility mask [S1, unofficial].

### Subtopics
**MFG-MART** combines MFG initialization with MART (Multiplicative Algebraic Reconstruction Technique) for iterative refinement [S1, unofficial]. It sets itself apart by using MFG as a fast starting point rather than random or zero initialization [S1, unofficial]. Choose it when computational speed is prioritized over maximum precision [S1, unofficial].

**MinLOS/MLOS** are Lines of Sight methods based on sparse volumes and initial particle location estimation [S1, unofficial]. They set themselves apart by explicitly masking voxels outside the intersection of camera lines of sight [S1, unofficial]. Choose them when background noise elimination is critical [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The number of operations $F_{MFG}$ for the MFG step is given by $F_{MFG} = N_{vox} (8N + 1)$, where $N_{vox}$ is the total number of voxels and $N$ is the number of cameras [S1, unofficial].
*   **Memory Complexity:** Requires storage for arrays of shape `[batch, 720, 720]` and `[batch, 1]` [S2, unofficial].
*   **Measured Performance:** For a particle density of 0.05 ppp, MFG alone provides a displacement field with an average error of 0.18 pixels, compared to 0.15 pixels with five standard iterations of MART [S1, unofficial].
*   **Strengths:** Reduces calculation time and accelerates convergence of iterative reconstruction algorithms [S1, unofficial].
*   **Limitations:** Slight decrease in reconstruction precision compared to standard iterative methods like MART [S1, unofficial].
*   **When to Use:** When fast initialization is needed for iterative reconstruction, and a slight loss in precision is acceptable [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
The MFG (Multiplicative First Guess) method was introduced by Worth and Nickels in 2008 [S1, unofficial]. It is used in tomographic reconstruction, particularly in particle image velocimetry (PIV) and 3D particle tracking, to estimate the initial intensity distribution of a volume from pre-processed projection images [S1, unofficial]. The method leverages the concept of visible regions and multiplicative updates to provide a good starting point for iterative algorithms like MART [S1, unofficial].

## Sources
[S1] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S2] wskingdom/DGR, https://github.com/wskingdom/DGR, fetched 2026-10-26 (unofficial)
