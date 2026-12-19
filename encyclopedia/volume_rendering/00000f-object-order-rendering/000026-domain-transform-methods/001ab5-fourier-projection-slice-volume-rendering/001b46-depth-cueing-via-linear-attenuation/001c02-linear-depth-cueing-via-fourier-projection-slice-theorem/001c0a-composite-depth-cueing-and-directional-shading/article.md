# Composite Depth Cueing and Directional Shading

Also called: Combined Shading, Composite Shading Model, Hemispherical Illumination Shading

## Overview
Composite Depth Cueing and Directional Shading is a frequency-domain volume rendering technique that integrates linear attenuation (depth cueing) and hemispherical directional shading into a single rendering pass [S1, unofficial]. It replaces $O(n^3)$ spatial domain computations for these effects with $O(n^2)$ frequency domain methods [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Volume of albedo $\Omega(x,y,z)$, orientation field $\mathbf{N}(x,y,z)$, depth vector field $\mathbf{D}(x,y,z)$, viewing direction $\mathbf{V}$, lighting direction $\mathbf{L}$, light intensity $I_s$, and attenuation constant $\tau$ [S1, unofficial].
*   **Output:** Rendered image intensity $I$ [S1, unofficial].

**Data Structures**
The method relies on 16 precomputed 3D spectra [S1, unofficial]. Each spectrum is the 3D Fourier transform of the volume $I_s \Omega(x,y,z)$ multiplied by specific components of the combined orientation and depth vectors [S1, unofficial].

**Numbered Steps**

1.  **Precomputation:**
    1.  Create 16 copies of the term $I_s \Omega(x,y,z)$ [S1, unofficial].
    2.  Multiply each copy by one of the 16 terms from the expansion of the shading and cueing factors: the 15 components of the vector $\mathbf{D}_N$ and the constant term $c_3$ [S1, unofficial].
    3.  Compute the 3D Fourier Transform of each of the 16 modified volumes to yield 16 3D spectra [S1, unofficial].

2.  **Per-View Rendering:**
    1.  For the current viewing direction $\mathbf{V}$ and lighting direction $\mathbf{L}$, construct the 15-element vector $\mathbf{V}_L$ containing the coefficients for the linear combination [S1, unofficial].
    2.  Extract 2D slices from each of the 16 precomputed spectra corresponding to the current viewing direction [S1, unofficial].
    3.  Perform an inverse 2D Fourier Transform on each extracted slice [S1, unofficial].
    4.  Weight each inverse-transformed slice by the corresponding component from $\mathbf{V}_L$ (or the constant term for the 16th slice) [S1, unofficial].
    5.  Sum the weighted slices to produce the final image [S1, unofficial].

**Formulas**
The energy $I_P$ arriving at point $P(b)$ along a viewing ray $P(t)$ is defined as [S1, unofficial]:

$$I_P = \int_0^b I_s \Omega(\mathbf{P}(t)) \left[\frac{\pi}{2} + \frac{\pi}{2} (\mathbf{N}(\mathbf{P}(t)) \cdot \mathbf{L})\right] \left[\frac{\tau}{2} + \frac{\tau}{2} (\mathbf{D}(\mathbf{P}(t)) \cdot \mathbf{V})\right] dt$$

After factoring and applying the Fourier projection operator $\Pi_V$, the output image $I$ is [S1, unofficial]:

$$I = \frac{\tau \pi}{2} \mathbf{V}_L \cdot \Pi_V\left[\left(\frac{1}{2} + \frac{1}{2} \mathbf{D}_N(\mathbf{x}, \mathbf{y}, z)\right) I_s \Omega(\mathbf{x}, \mathbf{y}, z)\right] + \frac{\tau \pi}{2} c_3 \Pi_V[I_s \Omega(\mathbf{x}, \mathbf{y}, z)]$$

Where:
*   $c_3 = \frac{1}{2} - \frac{1}{2} \sum_i \mathbf{V}_{L_i}$ [S1, unofficial].
*   $\mathbf{V}_L$ is a vector of 15 components [S1, unofficial]:
    $$\mathbf{V}_L = (V_x L_x, V_x L_y, V_x L_z, V_y L_x, V_y L_y, V_y L_z, V_z L_x, V_z L_y, V_z L_z, V_x, V_y, V_z, L_x, L_y, L_z)$$
*   $\mathbf{D}_N$ is a vector of 15 components [S1, unofficial]:
    $$\mathbf{D}_N = (D_x N_x, D_x N_y, D_x N_z, D_y N_x, D_y N_y, D_y N_z, D_z N_x, D_z N_y, D_z N_z, D_x, D_y, D_z, N_x, N_y, N_z)$$

**Parameters**
*   $\Omega(x,y,z)$: Volume of albedo [S1, unofficial].
*   $c_3$: Constant term derived from $\mathbf{V}_L$ [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def composite_depth_cueing_shading(volume_albedo, orientation_field, depth_field, 
                                   viewing_direction, lighting_direction, 
                                   light_intensity, attenuation_constant):
    """
    Renders volume using composite depth cueing and directional shading.
    """
    Vx, Vy, Vz = viewing_direction
    Lx, Ly, Lz = lighting_direction
    
    # Precomputation (typically done once per volume)
    # Extract components from depth and orientation fields (assumed shape X,Y,Z,3)
    Dx, Dy, Dz = depth_field[:,:,0], depth_field[:,:,1], depth_field[:,:,2]
    Nx, Ny, Nz = orientation_field[:,:,0], orientation_field[:,:,1], orientation_field[:,:,2]
    
    # 15 components of D_N vector
    D_N_comps = [
        Dx*Nx, Dx*Ny, Dx*Nz, Dy*Nx, Dy*Ny, Dy*Nz,
        Dz*Nx, Dz*Ny, Dz*Nz, Dx, Dy, Dz, Nx, Ny, Nz
    ]
    
    # Precompute 16 spectra
    spectra = []
    for k in range(15):
        base_vol = light_intensity * volume_albedo * (0.5 + 0.5 * D_N_comps[k])
        spectra.append(compute_3d_fft(base_vol))
        
    # Calculate c_3
    V_L_comps = [
        Vx*Lx, Vx*Ly, Vx*Lz, Vy*Lx, Vy*Ly, Vy*Lz,
        Vz*Lx, Vz*Ly, Vz*Lz, Vx, Vy, Vz, Lx, Ly, Lz
    ]
    c_3 = 0.5 - 0.5 * sum(V_L_comps)
    spectra.append(compute_3d_fft(light_intensity * volume_albedo * c_3))
    
    # Per-view rendering
    # 1. Extract slices from each spectrum
    slices = []
    for k in range(16):
        slice_2d = extract_2d_slice_from_3d_spectrum(spectra[k], viewing_direction)
        slices.append(compute_2d_ifft(slice_2d))
        
    # 2. Weight and sum
    image = np.zeros_like(slices[0])
    for k in range(15):
        image += V_L_comps[k] * slices[k]
    image += slices[15] # The constant term slice
    
    return image

# Helper definitions (standard operations)
def compute_3d_fft(volume):
    # Compute the 3D Fast Fourier Transform of the input volume
    return np.fft.fftn(volume)

def extract_2d_slice_from_3d_spectrum(spectrum_3d, direction):
    # Extract a 2D slice from the 3D frequency spectrum along the viewing direction
    # This corresponds to the projection-slice theorem operation
    return np.fft.fftshift(spectrum_3d)[..., direction_index]

def compute_2d_ifft(slice_2d):
    # Compute the 2D Inverse Fast Fourier Transform
    return np.fft.ifft2(slice_2d)
```

**Edge Cases and Pitfalls**
*   **Emission:** The model ignores emission $\rho C$ from the depth cueing equation [S1, unofficial]. In this context, emission can be interpreted as ambient illumination [S1, unofficial]. Including it adds 3 more terms and 3 more slices [S1, unofficial].
*   **Performance:** The high constant factor (16 spectra) makes this algorithm slower than conventional volume rendering except for very large volumes [S1, unofficial].
*   **Orientation:** The model uses $\pi/2 + \pi/2(\mathbf{N} \cdot \mathbf{L})$ instead of $|\mathbf{N} \cdot \mathbf{L}|$. This is less sensitive to surface orientation, similar to perception on a cloudy day, but avoids negative light artifacts from backward-facing normals [S1, unofficial].

## Subtopics

### [Combined Depth Cueing and Shading](1170-combined-depth-cueing-and-shading.md)
Combined Depth Cueing and Shading is a frequency-domain volume rendering technique that integrates linear attenuation (depth cueing) and hemispherical directional shading into a single rendering pass. It replaces $O(n^3)$ spatial domain computations for these effects with $O(n^2)$ frequency domain methods. It is distinct from its sibling [Composite Depth Cueing and Directional Shading](1143-composite-depth-cueing-and-directional-shading.md) by specifically addressing the order of operations to optimize performance, often using a "reversed order" approximation to avoid multiple convolutions.

## Operating characteristics
*   **Time Complexity:** Asymptotically less expensive than conventional volume rendering ($O(n^2)$ vs $O(n^3)$), but has a high constant factor due to the 16 spectra [S1, unofficial].
*   **Memory Complexity:** Requires 256 megabytes for a $128^3$ voxel cube implementation [S1, unofficial].
*   **Measured Performance:** On a 36 MHz Silicon Graphics 4D/320 VGX, rendering time was over a minute per view for a $128^2$ image, mostly due to paging [S1, unofficial].
*   **Strengths:** Efficient for very large volumes; avoids nonlinear operators; physically plausible for diffuse objects outdoors on a cloudy day [S1, unofficial].
*   **Limitations:** Slow for small volumes due to high constant factor; ignores emission/ambient light unless extended [S1, unofficial].
*   **When to Use:** Large volumes where the asymptotic advantage outweighs the constant factor overhead [S1, unofficial].
*   **When Not to Use:** Small volumes or real-time applications where the overhead of 16 FFTs is prohibitive [S1, unofficial].

## Background
The method was developed by Marc Levoy as part of his work on volume rendering using the Fourier Projection-Slice Theorem [S1, unofficial]. It builds on the observation that linear attenuation and hemispherical shading can each be expressed as linear combinations of Fourier projections, allowing them to be combined [S1, unofficial]. The technique was presented in the paper "Volume Rendering using the Fourier Projection-Slice Theorem" [S1, unofficial].

## Sources
[S1] PDF Volume Rendering using the Fourier Projection-Slice Theorem, https://graphics.stanford.edu/papers/fourier/fourier.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Rendering using the Fourier Projection-Slice Theorem, https://www.graphicsinterface.org/wp-content/uploads/gi1992-8.pdf, fetched 2026-10-27 (unofficial)
[S3] Fourier Projection-Slice Theorem in Volume Rendering, https://www.scribd.com/document/796298963/Marc-Levoy-Volume-rendering-using-the-Fourier-projection-slice-theorem, fetched 2026-10-27 (unofficial)
