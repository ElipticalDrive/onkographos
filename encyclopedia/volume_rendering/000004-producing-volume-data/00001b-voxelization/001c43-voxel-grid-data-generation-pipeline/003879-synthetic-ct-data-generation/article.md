# Synthetic CT Data Generation

Also called: Elliptical Phantom, Phantom Generation

## Overview
Synthetic CT Data Generation creates idealized 3D volume data, specifically consisting of ellipses, to serve as ground truth for testing and validating CT reconstruction algorithms [S1, unofficial]. It generates input-target pairs by computing sinograms from random elliptical phantoms, adding Poisson-like noise, and reconstructing via Filtered Back Projection (FBP) [S1, unofficial].

## How it works
**Inputs:**
- Image dimension $n$ (square grid size), typical values `64` or `128` [S1, unofficial].
- Number of ellipses $N$, typically between 5 and 20 [S1, unofficial].
- Noise parameter $\theta$, typically in the range $[100, 10000]$ [S1, unofficial].
- Opacity/intensity factor for ellipses, default `0.1` [S1, unofficial].
- Reconstruction flag `grad` determining the target output [S1, unofficial].

**Outputs:**
- A tuple $(f_{BP}, f_{true})$ if `grad` is false, where $f_{BP}$ is the reconstructed image and $f_{true}$ is the ground truth phantom [S1, unofficial].
- A tuple $(f_{BP}, g_{Noisy})$ if `grad` is true, where $g_{Noisy}$ is the noisy sinogram [S1, unofficial].

**Data Structures:**
- **Phantom Image:** A 2D array of shape $(n, n)$ initialized to zeros [S1, unofficial].
- **Sinogram:** A 2D array representing projection data, created via `create_sinogram` [S1, unofficial].
- **ASTRA Data IDs:** Integer identifiers for GPU/CPU memory management via the ASTRA toolbox [S1, unofficial].

**Steps:**
1. **Initialize Phantom:** Create a zero-filled image $f_{true}$ of size $(n, n)$ [S1, unofficial].
2. **Generate Ellipses:** Randomly select $N$ ellipses. For each ellipse, sample center coordinates $(x, y)$, semi-axes lengths $a$ and $b$, and orientation angle $\theta_{ell}$ [S1, unofficial].
3. **Fill Phantom:** Use `skimage.draw.ellipse` to draw each ellipse onto $f_{true}$ [S1, unofficial]. Normalize the image by its maximum value [S1, unofficial].
4. **Create Sinogram:** Compute the sinogram $g$ from $f_{true}$ using `create_sinogram` [S1, unofficial].
5. **Add Noise:** Apply Poisson-like noise to the sinogram $g$ using `astra.functions.add_noise_to_sino(g, theta)` to produce $g_{Noisy}$ [S1, unofficial].
6. **Create Noisy Sinogram ID:** Create an ASTRA data ID for the noisy sinogram: `gNoisy_id = astra.data2d.create('-sino', proj_geom, gNoisy)` [S1, unofficial].
7. **Reconstruct:** Perform Filtered Back Projection (FBP) reconstruction using `BP_recon(vol_geom, projector_id, gNoisy_id, 'FBP')` to obtain $f_{BP}$ [S1, unofficial].
8. **Return:** Return the pair based on the `grad` flag [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from skimage import draw
import astra

def generate_synthetic_ct(n, num_ellipses=10, theta=1000, opacity=0.1, grad=False):
    # Step 1: Initialize zero image of size (n, n) [S1, unofficial]
    f_true = np.zeros((n, n), dtype=np.float32)
    
    # Step 2 & 3: Generate and fill ellipses [S1, unofficial]
    for _ in range(num_ellipses):
        # Sample parameters: center (x, y), axes (a, b), orientation theta_ell [S1, unofficial]
        # Exact sampling ranges are not specified in the sources [G]
        x, y = np.random.uniform(0, n, 2)
        a, b = np.random.uniform(1, n / 4, 2)
        theta_ell = np.random.uniform(0, np.pi)
        
        rr, cc = draw.ellipse(x, y, a, b, orientation=theta_ell, shape=f_true.shape)
        f_true[rr, cc] += opacity
        
    # Normalize by max value [S1, unofficial]
    max_val = np.max(f_true)
    if max_val > 0:
        f_true /= max_val
        
    # Step 4: Create sinogram [S1, unofficial]
    # create_sinogram returns vol_geom, proj_geom, projector_id, g_id, g [S1, unofficial]
    vol_geom, proj_geom, projector_id, g_id, g = create_sinogram(f_true)
    
    # Step 5: Add noise [S1, unofficial]
    g_noisy = astra.functions.add_noise_to_sino(g, theta)
    
    # Step 6: Create noisy sinogram ID [S1, unofficial]
    g_noisy_id = astra.data2d.create('-sino', proj_geom, g_noisy)
    
    # Step 7: Reconstruct via FBP [S1, unofficial]
    f_bp = BP_recon(vol_geom, projector_id, g_noisy_id, 'FBP')
    
    # Step 8: Return results based on grad flag [S1, unofficial]
    if grad:
        return f_bp, g_noisy
    else:
        return f_bp, f_true

# Helper functions create_sinogram and BP_recon are environment-specific wrappers.
# Their implementation is not given in the sources [G].
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating point precision in sinogram addition and reconstruction may affect noise characteristics [G].
- **Boundaries:** Ellipses near image boundaries may be clipped if `skimage.draw.ellipse` does not handle bounds correctly [G].
- **Degenerate Input:** If `num_ellipses` is 0, the phantom is all zeros, leading to a zero sinogram and trivial reconstruction [G].

## Subtopics

### [Synthetic Phantom Generation](12316-synthetic-phantom-generation.md)
Creates idealized 3D volume data consisting of spheres for ground truth testing. Chosen when spherical symmetry is required rather than elliptical.

## Operating characteristics
- **Performance:** Efficient for small to medium resolutions ($64 \times 64$ to $128 \times 128$) [S1, unofficial]. Scaling to larger resolutions may require GPU acceleration via the ASTRA toolbox [G].
- **Strengths:** Provides exact ground truth for validation. Fast generation of training data [S1, unofficial].
- **Limitations:** Limited realism compared to real CT scans. Noise model is simplified (Poisson-like) [S1, unofficial].
- **When to Use:** Algorithm development, testing reconstruction pipelines, validating inverse problem solvers [S1, unofficial].
- **When Not to Use:** When realistic tissue textures or complex anatomical structures are required [G].
- **Time and Memory Complexity:** Not given in the sources.

## Background
It is used in the context of inverse problems and CT scan reconstruction research, particularly for testing sparse angle and limited angle reconstruction techniques [S1, unofficial].

## Sources
[S1] imanfs/inverse-problems-CT-scans, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)
