# Analytic Multiple Scattering Glow Rendering

Also called: Convolutional multiple scattering, PSF-based glow simulation

## Overview
Analytic Multiple Scattering Glow Rendering simulates the visual effect of light scattering within a participating medium by convolving a source image with a 2D Point Spread Function (PSF) derived from an analytic model of radiative transfer [S1, unofficial]. It solves the problem of rendering realistic glows around light sources in foggy, hazy, or underwater scenes without the computational cost of full volumetric path tracing [S1, unofficial]. Unlike Monte Carlo simulations which require precise depth information and expensive sampling, this method relies on coarse depth segmentation, making it efficient and suitable for both synthetic scenes and post-processing of real photographs [S1, unofficial].

## How it works
The method approximates the multiple scattering contribution as a spatially varying convolution [S1, unofficial]. The core assumption is that the light transport is linear and incoherent, allowing contributions from subdivided source elements to be summed [S1, unofficial].

### Inputs and Outputs
- **Inputs**:
  - Source image $I(x, y)$ representing the direct illumination or unscattered radiance [S1, unofficial].
  - Depth map $D(x, y)$ providing the distance $R$ from the observer to each pixel [S1, unofficial].
  - Medium parameters: scattering albedo $W_0$, phase function parameter $q$, and extinction coefficient $\sigma$ [S1, unofficial].
- **Outputs**:
  - Rendered image with multiple scattering glow effects added [S1, unofficial].

### Data Structures
- **Depth Map**: A 2D array where each element $(x, y)$ stores the depth $R$ [S1, unofficial].
- **PSF Kernel**: A 2D array representing the Point Spread Function, computed based on the depth $R$ and medium parameters [S1, unofficial].

### Parameters
- **Scattering Albedo ($W_0$)**: The ratio of the scattering coefficient to the extinction coefficient [S1, unofficial]. A typical value for milk is $0.8$ [S1, unofficial].
- **Phase Function Parameter ($q$)**: A parameter characterizing the scattering phase function [S1, unofficial]. A typical value is $0.85$ [S1, unofficial].
- **Optical Thickness ($T$)**: Defined as $T = \sigma R$, where $\sigma$ is the scattering coefficient and $R$ is the depth [S1, unofficial]. The validation search range was $T \in (1, 10)$ in steps of $0.05$ [S1, unofficial].
- **Note**: Parameters are fitted independently for each color channel (R, G, B) as relative ratios are not constrained by the model [S1, unofficial].

### The Analytic PSF Model
The 3D PSF is derived from an analytic model of participating media [S1, unofficial]. Let $PSF_{3D}(\mathbf{r})$ be the 3D PSF at position $\mathbf{r}$ [S1, unofficial]. The specific functional form is defined in Equation 27 of the source [S1, unofficial]. The source does not provide the explicit mathematical expansion of Equation 27 in the provided text [G].

### Conversion to 2D PSF
The 3D PSF must be projected into the 2D image domain to perform convolution [S1, unofficial].
1. **Pinhole or Orthographic Cameras**: The 3D PSF is projected onto the image plane using projection angles $(\cos^{-1} \mu)$ [S1, unofficial].
2. **Sensor Outside the Medium**: The inverse of the mapping function from Equation 28 in the source is used to compute the 2D PSF geometry [S1, unofficial].

### Algorithm Steps
1. **Segmentation**: Segment the image into regions of equal depth $R$ [S1, unofficial]. For synthetic scenes, use model depths [S1, unofficial]. For real scenes, estimate via computer vision or manual assignment [S1, unofficial].
2. **Iterate over Depth Regions**: For each unique depth value $R$ present in the image:
   a. **Compute 3D PSF**: Calculate the 3D PSF using the analytic model (Equation 27) with parameters $T = \sigma R$ and $q$ [S1, unofficial].
   b. **Project to 2D**: Convert the 3D PSF to a 2D PSF kernel $K_R(x, y)$ using the appropriate camera projection model (pinhole/orthographic or outside-medium mapping) [S1, unofficial].
   c. **Convolve**: Convolve the image pixels belonging to depth region $R$ with the 2D PSF kernel $K_R$ [S1, unofficial].
3. **Composite**: Sum the convolved results for all depth regions to produce the final image [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def analytic_multiple_scattering_glow(source_image, depth_map, sigma, W0, q):
    """
    Simulates multiple scattering glow by convolving source image with depth-dependent PSF.
    
    Args:
        source_image: 2D list of lists (H, W, 3) representing the input image.
        depth_map: 2D list of lists (H, W) representing depth R for each pixel.
        sigma: float, scattering coefficient of the medium.
        W0: float, scattering albedo.
        q: float, phase function parameter.
        
    Returns:
        2D list of lists (H, W, 3) with glow effects applied.
    """
    H = len(source_image)
    W = len(source_image[0])
    output_image = [[(0.0, 0.0, 0.0) for _ in range(W)] for _ in range(H)]
    
    # Get unique depth values for segmentation
    unique_depths = sorted(set(depth_map[r][c] for r in range(H) for c in range(W)))
    
    for R in unique_depths:
        # Create mask for pixels at this depth
        mask = [[depth_map[r][c] == R for c in range(W)] for r in range(H)]
        
        # Calculate optical thickness for this depth
        T = sigma * R
        
        # Compute 3D PSF using analytic model (Eq. 27 from [S1, unofficial])
        # Source does not provide explicit formula for Eq. 27; implement per reference [G]
        psf_3d = compute_analytic_psf_3d(T, W0, q)
        
        # Project 3D PSF to 2D PSF based on camera model
        psf_2d = project_psf_to_2d(psf_3d, camera_model="pinhole")
        
        # Convolve the source image region with the 2D PSF
        convolved_region = convolve_2d(source_image, psf_2d, mask)
        
        # Add contribution to output image
        for r in range(H):
            for c in range(W):
                if mask[r][c]:
                    output_image[r][c] = convolved_region[r][c]
                    
    return output_image

def compute_analytic_psf_3d(T, W0, q):
    """
    Computes the 3D PSF using the analytic model from [S1, unofficial] Eq. 27.
    Source does not provide explicit formula for Eq. 27 in the provided text [G].
    Returns a 3D array representing the PSF.
    """
    # Placeholder for Eq. 27 implementation per [S1, unofficial]
    pass

def project_psf_to_2d(psf_3d, camera_model):
    """
    Projects the 3D PSF to the 2D image domain.
    """
    if camera_model == "pinhole":
        # Use projection angles (cos^-1 mu) as per Fig. 10 in [S1, unofficial]
        pass
    elif camera_model == "outside_medium":
        # Use inverse of mapping function from Eq. 28 in [S1, unofficial]
        pass

def convolve_2d(image, kernel, mask):
    """
    Applies 2D convolution to the image, restricted to masked regions.
    image: 2D list of lists (H, W, 3)
    kernel: 2D list of lists (K, K)
    mask: 2D list of lists (H, W) boolean
    Returns: 2D list of lists (H, W, 3)
    """
    H = len(image)
    W = len(image[0])
    K = len(kernel)
    half_k = K // 2
    result = [[(0.0, 0.0, 0.0) for _ in range(W)] for _ in range(H)]
    
    for r in range(H):
        for c in range(W):
            if not mask[r][c]:
                continue
            acc = [0.0, 0.0, 0.0]
            for kr in range(K):
                for kc in range(K):
                    ir = r - half_k + kr
                    ic = c - half_k + kc
                    if 0 <= ir < H and 0 <= ic < W:
                        weight = kernel[kr][kc]
                        for ch in range(3):
                            acc[ch] += image[ir][ic][ch] * weight
            result[r][c] = tuple(acc)
    return result
```

### Edge Cases and Pitfalls
- **Complex Visibility**: The model does not handle complex occlusions (e.g., objects close to the source blocking light) [S1, unofficial]. It assumes the source is in open space or occluders are far away [S1, unofficial].
- **Incoherent Light**: The method assumes incoherent light, allowing linear summation of source elements [S1, unofficial].
- **Depth Precision**: Unlike Monte Carlo methods, precise depth is not required [S1, unofficial]. Coarse depth segmentation is sufficient [S1, unofficial].

## Operating characteristics
- **Time Complexity**: The complexity is dominated by the convolution operations [S1, unofficial]. Since the PSF is spatially varying (depth-dependent), the cost depends on the number of unique depth regions and the size of the PSF kernel [S1, unofficial]. Fast spatially varying filtering tools can be used [S1, unofficial].
- **Memory Complexity**: Requires storage for the depth map, the source image, and the PSF kernels [G]. The PSF size depends on the optical thickness $T$ [S1, unofficial].
- **Performance**: The implementation is described as straightforward and efficient, with a current implementation being approximately 25 lines of Matlab code [S1, unofficial].
- **Strengths**:
  - Efficient compared to Monte Carlo simulations [S1, unofficial].
  - Works with coarse depth information, enabling manual segmentation for real photos [S1, unofficial].
  - Produces visually compelling results for foggy/hazy scenes [S1, unofficial].
- **Limitations**:
  - Cannot handle complex visibility/occlusion near the source [S1, unofficial].
  - Assumes incoherent light [S1, unofficial].
  - Parameters are fitted independently per color channel, which may not preserve color balance physically [S1, unofficial].

## Background
The technique is described in a technical report from Carnegie Mellon University [S1, unofficial]. It is based on an analytic model of multiple scattering in participating media [S1, unofficial]. The work was validated against measurements of milk and other media, with parameters $W_0 \approx 0.8$ and $q \approx 0.85$ found to be consistent for red channel observations [S1, unofficial]. The technique is applicable to rendering foggy/hazy appearances in synthetic 3D scenes, medical endoscopy, and underwater imaging [S1, unofficial]. It builds on the linearity of light transport and differs from earlier glare/diffraction models (e.g., Nakamae et al. 1990) by focusing on volume scattering rather than corneal effects [S1, unofficial].

## Sources
[S1] Analytic Rendering of Multiple Scattering in Participating ..., https://www.cs.cmu.edu/~ILIM/publications/PDFs/NRN-TR04.pdf, fetched 2026-10-29 (unofficial)
