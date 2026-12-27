# On-the-fly Reconstruction
## Overview
On-the-fly Reconstruction is a family of techniques for rendering volume data by computing voxel values directly from wavelet coefficients during the rendering process, rather than storing a pre-computed voxel grid in memory [G]. It solves the memory bottleneck of storing large high-resolution volumes by reconstructing only the specific voxels required for the current view ray, setting itself apart from siblings like [Point-wise Inverse Discrete Wavelet Transform (PW-IDWT) via Generalized Projection](3394-point-wise-inverse-discrete-wavelet-transform-pw-idwt-via-ge.md) by explicitly iterating through decomposition levels to gather necessary coefficients rather than using projection-based calculations [G].
## Shared principles
The family shares the principle of avoiding the storage of the full-resolution voxel grid by performing the Inverse Discrete Wavelet Transform (IDWT) dynamically [G]. The core mechanism involves mapping a target coordinate in the finest resolution space (level 0) to the coarsest decomposition level ($k$), and then iteratively reconstructing the value by traversing down the wavelet hierarchy to level 0 [G]. At each level $l$, a specific set of coefficients from the approximation and detail sub-bands is fetched and combined to produce the value for the next finer level [G]. This process ensures that only the coefficients contributing to the specific sample or voxel of interest are accessed and processed, minimizing memory bandwidth and storage requirements [G].
## Subtopics

### [On-the-fly Voxel Reconstruction](2265-on-the-fly-voxel-reconstruction.md)
On-the-fly Voxel Reconstruction computes voxel values by iterating through decomposition levels $k$ to $0$ to gather the necessary 8 coefficients per level [G]. It sets itself apart from siblings by explicitly handling the 3D sub-cube structure of the wavelet transform, fetching coefficients from all 8 sub-bands ($f_{LLL}$ to $f_{HHH}$) at each step to reconstruct the specific voxel [G]. Choose this method when rendering specific voxels in a 3D volume where the wavelet decomposition is stored in standard sub-band arrays.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reconstruct_voxel_on_the_fly(wavelet_coeffs, x0, y0, z0):
    """
    Reconstructs a single voxel value from wavelet coefficients.
    wavelet_coeffs: dict mapping level -> sub_band_name -> 3D array
    x0, y0, z0: Target voxel coordinates in the finest grid (level 0).
    """
    k = max(wavelet_coeffs.keys())
    xk, yk, zk = x0 // (2**k), y0 // (2**k), z0 // (2**k)
    current_x, current_y, current_z = xk, yk, zk
    value = 0.0
    
    for l in range(k, 0, -1):
        stride = 2**(l - 1)
        coefficients = []
        for i in range(2):
            for j in range(2):
                for m in range(2):
                    sb_name = f'f{"L" if i==0 else "H"}{"L" if j==0 else "H"}{"L" if m==0 else "H"}'
                    fx, fy, fz = current_x + i * stride, current_y + j * stride, current_z + m * stride
                    coefficients.append(wavelet_coeffs[l][sb_name][fx][fy][fz])
        
        # Haar 3D IDWT: average of 8 coefficients [G]
        value = sum(coefficients) / 8.0
        
        # For non-Haar wavelets, apply the specific inverse transform matrix here.
        # The target voxel index within the 2x2x2 block is determined by the bits of x0, y0, z0.
        # bit_x = (x0 >> (l - 1)) & 1, bit_y = (y0 >> (l - 1)) & 1, bit_z = (z0 >> (l - 1)) & 1
        # value = reconstructed_block[4*bit_x + 2*bit_y + bit_z]
        
    return value
```

### [Point-wise Inverse Discrete Wavelet Transform (PW-IDWT) via Generalized Projection](3394-point-wise-inverse-discrete-wavelet-transform-pw-idwt-via-ge.md)
PW-IDWT via Generalized Projection (GP) reconstructs a single signal sample by determining the minimal set of subband coefficients required, exploiting the recursive nature of the lifting scheme. It sets itself apart by calculating the exact Generalized Projection of a sample into the transformed domain, minimizing the number of subband images to decode based on filter lengths and parity. Choose this method when using lifting-based wavelets (e.g., 5-3 filter) and needing to minimize the number of decoded subbands for a specific sample.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gp_boundaries(sample_k, decomposition_level_L, filter_params):
    """
    Computes the boundaries of the Generalized Projection (GP) for a single sample.
    """
    k_coarse = sample_k >> decomposition_level_L
    current_a_minus = k_coarse
    current_a_plus = k_coarse
    current_d_minus = k_coarse
    current_d_plus = k_coarse
    
    gp_boundaries = {}
    gp_boundaries[decomposition_level_L] = {
        'a_minus': current_a_minus, 'a_plus': current_a_plus,
        'd_minus': current_d_minus, 'd_plus': current_d_plus
    }
    
    steps = filter_params['steps']
    m = filter_params['m']
    l_s = filter_params['l_s']
    l_s_plus = filter_params['l_s_plus']
    t_l = filter_params['t_l']
    t_l_plus = filter_params['t_l_plus']
    
    for l in range(decomposition_level_L - 1, -1, -1):
        step_a_minus = current_a_minus
        step_a_plus = current_a_plus
        step_d_minus = current_d_minus
        step_d_plus = current_d_plus
        
        for i in range(m):
            step_type = steps[i]
            
            if step_type == 's': # Update step
                new_a_minus = step_a_minus
                new_a_plus = step_a_plus
                new_d_minus = min(step_d_minus, step_a_minus + l_s)
                new_d_plus = max(step_d_plus, step_d_plus + l_s_plus)
                step_a_minus, step_a_plus = new_a_minus, new_a_plus
                step_d_minus, step_d_plus = new_d_minus, new_d_plus
                
            elif step_type == 't': # Prediction step
                new_d_minus = step_d_minus
                new_d_plus = step_d_plus
                new_a_minus = min(step_a_minus, step_d_minus + t_l)
                new_a_plus = max(step_a_plus, step_d_plus + t_l_plus)
                step_a_minus, step_a_plus = new_a_minus, new_a_plus
                step_d_minus, step_d_plus = new_d_minus, new_d_plus
        
        gp_boundaries[l] = {
            'a_minus': step_a_minus, 'a_plus': step_a_plus,
            'd_minus': step_d_minus, 'd_plus': step_d_plus
        }
        
        current_a_minus, current_a_plus = step_a_minus, step_a_plus
        current_d_minus, current_d_plus = step_d_minus, step_d_plus
        
    return gp_boundaries
```

### Block-wise Wavelet Reconstruction
#### definition
- [S1, unofficial] A reconstruction method that processes wavelet coefficients in blocks rather than point-wise to reduce redundant computation during volume rendering.
#### step
- [S1, unofficial] Reconstruct a block of voxels along the z dimension by convolving the input with a wavelet kernel of size $m$ row by row.
- [S1, unofficial] Perform three passes (one for each dimension) to complete the reconstruction.
#### formula
- [S1, unofficial] The computational cost for one pass is $mn^3$, where $m$ is the kernel size and $n$ is the dimension size. Total cost for three passes is $3mn^3$. Point-wise cost is $m^3n^3$. The efficiency factor is $k = m^2/3$.
#### parameter
- [S1, unofficial] Kernel size $m$: For Haar wavelet, $m=2$; for Daubechies W6, $m=6$.
#### pitfall
- [S1, unofficial] Adjacent blocks have redundant computation because the wavelet kernel extends outside the target block boundary. The extended region width is approximately half the kernel length [S1, unofficial].

## Background
On-the-fly reconstruction techniques emerged as a solution to the memory limitations of hardware-based volume rendering when dealing with large datasets [G]. The approach leverages the hierarchical nature of wavelet decompositions to allow for efficient, on-demand access to data [G]. The block-wise variant was analyzed to show significant efficiency gains over point-wise reconstruction for larger kernel sizes, such as the Daubechies W6 wavelet, where the efficiency factor $k$ increases rapidly [S1, unofficial]. The Generalized Projection method provides a theoretical framework for determining the minimal coefficient set for lifting-based wavelets, addressing the specific needs of integer wavelet transforms [Point-wise Inverse Discrete Wavelet Transform (PW-IDWT) via Generalized Projection](3394-point-wise-inverse-discrete-wavelet-transform-pw-idwt-via-ge.md).
## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
