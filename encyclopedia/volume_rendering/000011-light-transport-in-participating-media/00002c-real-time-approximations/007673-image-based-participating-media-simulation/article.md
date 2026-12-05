# Image-based Participating Media Simulation

Also called: Image-based fog simulation, Image-based participating media

## Overview
This method simulates perceptually plausible participating media effects (such as fog or smoke) in a single, clean high dynamic range (HDR) image without requiring 3D scene geometry or physical light transport simulation [S1, unofficial]. It addresses the underconstrained nature of the problem—where depth and reflectance are unknown—by leveraging human visual system assumptions and minimal user input for depth estimation [S1, unofficial]. Unlike Nayar's haze removal methods which require multiple images or polarization filters, this approach operates on a single image using image processing techniques, making it suitable for interactive image editing tools [S1, unofficial].

## How it works
The method transforms the input image into a perceptual representation, applies depth-dependent radiance transfer, and simulates scattering blur [S1, unofficial].

### Inputs and Outputs
- **Input:** A single HDR image $I_0$ in RGB space [S1, unofficial].
- **User Inputs:**
  - Per-pixel depth $\Delta t$ (estimated via segmentation, perspective gradients, or Shape from Shading) [S1, unofficial].
  - In-scattering constant $InScat$ (user-defined) [S1, unofficial].
  - Extinction coefficient $k$ (assumed constant) [S1, unofficial].
  - In-scattering coefficient $\sigma$ (assumed constant) [S1, unofficial].
  - Optional: Perlin noise parameters for non-homogeneous media [S1, unofficial].
- **Output:** An HDR image $L$ with participating media effects applied [S1, unofficial].

### Data Structures
- **Image Buffer:** Stores pixel values in HLS (Hue, Luminance, Saturation) space [S1, unofficial].
- **Depth Map:** A 2D array of floating-point values $\Delta t(x, y)$ representing the estimated distance along the viewing ray for each pixel [S1, unofficial].
- **Histogram:** Used for highlight detection and shadow definition [S1, unofficial].

### Steps

1.  **Color Space Conversion:**
    Transform the input image $I_0$ from RGB to HLS color space [S1, unofficial]. Let $L_0(x,y)$, $H(x,y)$, and $S(x,y)$ be the Luminance, Hue, and Saturation channels respectively [S1, unofficial].

2.  **Highlight Detection and Attenuation:**
    - Compute the histogram of the Luminance channel $L_0$ [S1, unofficial].
    - Find the minimum in the derivative of the histogram to identify the start of highlights [S1, unofficial].
    - For pixels identified as highlights, attenuate the luminance $L_0$ to recover original colors in high dynamic range scenarios [S1, unofficial].

3.  **Relighting Simulation (Perceptual Filters):**
    Simulate the effect of the medium on the original image using histogram manipulation [S1, unofficial]:
    - **Desaturation:** Reduce saturation $S$ in proportion to $\sigma$ and $k$ [S1, unofficial].
    - **Contrast Reduction:** Reduce contrast globally [S1, unofficial].
    - **Shadow Brightening:** Increase luminance in shadowed areas (defined as pixels below five f-stops in the histogram) [S1, unofficial].
    - **Highlight Attenuation:** Apply further attenuation to highlights if not fully processed in Step 2 [S1, unofficial].

4.  **Extinction and Airlight Application:**
    Apply the simplified Radiance Transfer Equation integration for each pixel using the estimated depth $\Delta t$ [S1, unofficial]:
    $$ L(x_s, y_s) = \sigma \cdot InScat \cdot \Delta t + L_{processed}(x_s, y_s) \cdot e^{-k \cdot \Delta t} $$
    Where:
    - $L(x_s, y_s)$ is the final radiance [S1, unofficial].
    - $L_{processed}(x_s, y_s)$ is the luminance after Step 3 [S1, unofficial].
    - $\Delta t$ is the per-pixel depth [S1, unofficial].
    - $InScat$ is the user-defined constant in-scattering value [S1, unofficial].
    - $\sigma$ is the in-scattering coefficient [S1, unofficial].
    - $k$ is the extinction coefficient [S1, unofficial].

5.  **Blur and Detail Loss:**
    Simulate multiple scattering blur and detail loss by applying a Point Spread Function (PSF) to the resulting image [S1, unofficial].

### Depth Estimation Methods
The method requires per-pixel depth $\Delta t$ [S1, unofficial]. Three approaches are supported [S1, unofficial]:
1.  **Depth Simplification (Discrete):** User segments the image into up to three planes (close-up, middle, background) [S1, unofficial].
2.  **Depth Simplification (Smooth):** User drags the mouse to define a perspective plane for receding surfaces (e.g., ground), generating a smooth depth gradient [S1, unofficial].
3.  **Shape from Shading (SFS):** If manual segmentation is impractical, use the assumption that brighter pixels are closer to the camera and darker pixels are farther [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def simulate_participating_media(input_image, depth_map, params):
    """
    Simulates participating media in a single HDR image.
    input_image: list of lists of [R, G, B] floats in [0, 1]
    depth_map: list of lists of floats
    params: dict with 'InScat', 'sigma', 'k'
    """
    H = len(input_image)
    W = len(input_image[0])
    
    # Step 1: RGB to HLS conversion
    hls_image = [[rgb_to_hls(pixel) for pixel in row] for row in input_image]
    L = [[hls_image[i][j][1] for j in range(W)] for i in range(H)]
    H_ch = [[hls_image[i][j][0] for j in range(W)] for i in range(H)]
    S_ch = [[hls_image[i][j][2] for j in range(W)] for i in range(H)]
    
    # Step 2: Highlight detection and attenuation
    hist, bins = compute_histogram(L)
    hist_deriv = [hist[i+1] - hist[i] for i in range(len(hist)-1)]
    highlight_bin_idx = hist_deriv.index(min(hist_deriv))
    highlight_threshold = bins[highlight_bin_idx]
    
    for i in range(H):
        for j in range(W):
            if L[i][j] > highlight_threshold:
                L[i][j] = L[i][j] / 2.0
                
    # Step 3: Relighting simulation
    mean_L = sum(val for row in L for val in row) / (H * W)
    shadow_threshold = mean_L / 32.0
    for i in range(H):
        for j in range(W):
            if L[i][j] < shadow_threshold:
                L[i][j] = L[i][j] * 1.5
            S_ch[i][j] = S_ch[i][j] * 0.8
    L = reduce_contrast(L, mean_L)
    
    # Step 4: Extinction and airlight
    InScat = params['InScat']
    sigma = params['sigma']
    k = params['k']
    for i in range(H):
        for j in range(W):
            airlight = sigma * InScat * depth_map[i][j]
            extinction = L[i][j] * math.exp(-k * depth_map[i][j])
            L[i][j] = airlight + extinction
            
    # Step 5: Blur and detail loss
    psf = create_gaussian_psf(15, 2.0)
    L = convolve_2d(L, psf)
    
    # Reconstruct RGB
    output_image = [[hls_to_rgb([H_ch[i][j], L[i][j], S_ch[i][j]]) for j in range(W)] for i in range(H)]
    return output_image

def rgb_to_hls(rgb):
    r, g, b = rgb
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    l = (max_c + min_c) / 2.0
    if max_c == min_c:
        return [0.0, l, 0.0]
    d = max_c - min_c
    s = d / (2.0 - max_c - min_c) if l > 0.5 else d / (max_c + min_c)
    if max_c == r:
        h = (g - b) / d + (6.0 if g < b else 0.0)
    elif max_c == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    h /= 6.0
    return [h, l, s]

def hls_to_rgb(hls):
    h, l, s = hls
    if s == 0:
        return [l, l, l]
    if l <= 0.5:
        m2 = l * (1.0 + s)
    else:
        m2 = l + s - l * s
    m1 = 2.0 * l - m2
    return [v_to_rgb(m1, m2, h + 1.0/3.0), v_to_rgb(m1, m2, h), v_to_rgb(m1, m2, h - 1.0/3.0)]

def v_to_rgb(m1, m2, m3):
    if m3 < 0.0: m3 += 1.0
    if m3 > 1.0: m3 -= 1.0
    if m3 * 6.0 < 1.0: return m1 + (m2 - m1) * 6.0 * m3
    if m3 * 2.0 < 1.0: return m2
    if m3 * 3.0 < 2.0: return m1 + (m2 - m1) * (2.0/3.0 - m3) * 6.0
    return m1

def compute_histogram(L):
    bins = [0.0] * 256
    for row in L:
        for val in row:
            idx = int(min(max(val * 255, 0), 255))
            bins[idx] += 1.0
    return bins, list(range(256))

def reduce_contrast(L, mean_L):
    H = len(L)
    W = len(L[0])
    for i in range(H):
        for j in range(W):
            L[i][j] = mean_L + 0.8 * (L[i][j] - mean_L)
    return L

def create_gaussian_psf(kernel_size, sigma):
    center = kernel_size // 2
    psf = [[0.0] * kernel_size for _ in range(kernel_size)]
    total = 0.0
    for i in range(kernel_size):
        for j in range(kernel_size):
            dist = math.sqrt((i - center)**2 + (j - center)**2)
            val = math.exp(-(dist**2) / (2.0 * sigma**2))
            psf[i][j] = val
            total += val
    for i in range(kernel_size):
        for j in range(kernel_size):
            psf[i][j] /= total
    return psf

def convolve_2d(image, psf):
    H = len(image)
    W = len(image[0])
    K = len(psf)
    center = K // 2
    result = [[0.0] * W for _ in range(H)]
    for i in range(H):
        for j in range(W):
            acc = 0.0
            for ki in range(K):
                for kj in range(K):
                    ni = min(max(i + ki - center, 0), H - 1)
                    nj = min(max(j + kj - center, 0), W - 1)
                    acc += image[ni][nj] * psf[ki][kj]
            result[i][j] = acc
    return result
```

### Parameters and Typical Values
- **$InScat$**: User-defined constant representing integrated in-scattering. No specific typical value given; depends on desired fog density [S1, unofficial].
- **$\sigma$**: In-scattering coefficient. Assumed constant for homogeneous media [S1, unofficial].
- **$k$**: Extinction coefficient. Assumed constant [S1, unofficial].
- **$\Delta t$**: Per-pixel depth. Provided by the user via segmentation, gradients, or SFS [S1, unofficial].
- **Perlin Noise Parameters**: Used to shape noise for non-homogeneous media [S1, unofficial].

### Edge Cases and Pitfalls
- **Underconstrained Problem:** Physical accuracy is impossible due to lack of depth and reflectance data. The method targets perceptual plausibility, relying on the fact that human visual systems do not detect all physical inaccuracies [S1, unofficial].
- **Non-homogeneous Media:** The base method assumes homogeneity. Non-homogeneous media are simulated by adding Perlin noise to the algorithm [S1, unofficial].
- **Shape from Shading Assumptions:** The SFS fallback assumes brighter pixels are closer. This is not universally true but leverages common human visual assumptions [S1, unofficial].

## Subtopics

### [Multiple Scattering Approximation via Light Volume Lookup](1188-multiple-scattering-approximation-via-light-volume-lookup.md)
Uses light volumes to approximate multiple scattering, requiring 3D scene data. Choose when physical accuracy is needed and geometry is available.

### [Spherical Harmonic Volumetric Visibility](1225-spherical-harmonic-volumetric-visibility.md)
Compresses directional visibility using Spherical Harmonics. Choose for real-time global illumination in complex scenes.

### [Froxel-based Volumetric Rendering](1919-froxel-based-volumetric-rendering.md)
Discretizes volume into froxels for efficient ray marching. Choose for high-quality real-time volumetric rendering with geometry.

### [Hardware Ray Tracing Global Illumination](3648-hardware-ray-tracing-global-illumination.md)
Uses hardware ray tracing for accurate GI. Choose for offline or high-end real-time rendering with ray-tracing hardware.

### [Volumetric Light Scattering via Froxel Clustering](4460-volumetric-light-scattering-via-froxel-clustering.md)
Clusters froxels for efficient light scattering. Choose for large-scale volumetric effects.

### [Voxel Cone Tracing](4558-voxel-cone-tracing.md)
Traces cones through voxelized scene for GI. Choose for real-time GI in voxelized environments.

### [Deferred Voxel Shading](4685-deferred-voxel-shading.md)
Combines deferred shading with voxelization for GI. Choose for deferred rendering pipelines.

### [Light Beam Tracing](10717-light-beam-tracing.md)
Traces light beams for accurate scattering. Choose for offline rendering with high accuracy.

### [Precomputed Radiance Transfer](13182-precomputed-radiance-transfer.md)
Precomputes light transport for static scenes. Choose for static scenes with complex lighting.

### [Flax Volumetric Fog](13880-flax-volumetric-fog.md)
Engine-specific volumetric fog solution. Choose when using the Flax engine.

### [Voxel Number Map with LUT for Translucent Rendering](14179-voxel-number-map-with-lut-for-translucent-rendering.md)
Uses voxel number maps and LUTs for translucency. Choose for translucent materials.

### [Cinematic Quality Volumetric Clouds](14321-cinematic-quality-volumetric-clouds.md)
Specialized for cinematic clouds. Choose for cloud rendering.

### [Voxelisation based model for global illumination](19817-voxelisation-based-model-for-global-illumination.md)
General voxel-based GI approach. Choose for voxel-based GI.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of pixels $O(N)$ for the main radiance transfer step, plus overhead for histogram manipulation and convolution [S1, unofficial].
- **Memory Complexity:** $O(N)$ for storing the image and depth map [S1, unofficial].
- **Measured Performance:** Designed for short computational times and easy interactivity, suitable for image editing tools like Photoshop [S1, unofficial].
- **Strengths:** No 3D scene knowledge required; works on single HDR images; perceptually plausible results; fast [S1, unofficial].
- **Limitations:** Physically inaccurate; relies on user input for depth; assumes homogeneous media (unless noise is added); limited to isotropic scattering [S1, unofficial].
- **When to Use:** Image editing, post-processing, or when 3D data is unavailable [S1, unofficial].
- **When Not to Use:** When physical accuracy is required, or when dynamic lighting and geometry are present [S1, unofficial].

## Background
The method was proposed by researchers in Spain, presented at the Computer Graphics International Conference (CEIG) in 2008 [S1, unofficial]. It builds on the work of Debevec et al. for image-based lighting and Ramanarayanan et al. on perceptual plausibility [S1, unofficial]. It differs from Nayar's haze removal methods which require multiple images or polarization filters [S1, unofficial]. The method is designed to extend image editing tools, providing easy interactivity and short computational times [S1, unofficial].

## Sources
[S1] Image-based Participating Media, https://doi.org/10.2312/localchapterevents/ceig/ceig08/179-187, fetched 2026-10-26 (unofficial)
