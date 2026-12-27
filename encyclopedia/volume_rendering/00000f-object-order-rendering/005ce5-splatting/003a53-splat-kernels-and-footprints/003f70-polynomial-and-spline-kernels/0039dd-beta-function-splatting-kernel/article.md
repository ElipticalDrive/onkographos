# Beta Function Splatting Kernel

Also called: Beta distribution splatting, Beta footprint

## Overview
The Beta Function Splatting Kernel is a 2D volume rendering method that replaces the standard Normal (Gaussian) distribution with a Beta function to define the splat footprint [S1, unofficial]. It solves the problem of large footprint sizes and rigid tuning parameters inherent in Gaussian splatting, offering smaller footprints for equivalent visual quality and faster execution [S1, unofficial]. Unlike Gaussian kernels, the Beta function allows independent control over the openness, height, and width of the curve, facilitating easier tuning for visual parameters like opacity and zoom [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel or feature with opacity $\alpha$, position, and visual parameters (zoom, shading) [S1, unofficial].
*   **Output:** A 2D weight distribution (footprint) applied during image-aligned splatting [S1, unofficial].

**Data Structures:**
The kernel is defined by a scalar function $W(x)$ where $x$ is the normalized distance within the support $[0, 1]$ [S1, unofficial]. The parameters are:
*   $a, b$: Shape parameters (real numbers, typically $>0$) [S1, unofficial].
*   $k_{\text{scale}}$: Scaling factor for amplitude/range [S1, unofficial].

**Formula:**
The weight $W$ at normalized distance $x \in [0, 1]$ is given by [S1, unofficial]:

$$
W(x) = k_{\text{scale}} \cdot x^a \cdot (1 - x)^b
$$

Where:
*   $x$ is the normalized radial distance from the center of the splat, mapped to $[0, 1]$ [S1, unofficial].
*   $a$ and $b$ control the shape. Identical values ($a=b$) produce symmetric curves [S1, unofficial].
*   $k_{\text{scale}}$ adjusts the range/height [S1, unofficial].

**Steps:**
1.  **Determine Footprint Size:** Calculate the required footprint radius based on the voxel's opacity, zoom level, and shading function to maintain continuity between neighbor voxels [S1, unofficial].
2.  **Map Distance:** For each pixel within the bounding box of the footprint, calculate the normalized distance $x$ from the splat center [S1, unofficial].
3.  **Compute Weight:** Evaluate $W(x)$ using the formula above [S1, unofficial].
4.  **Splat:** Accumulate the weighted color and opacity into the image buffer using an alpha-blend operator [S1, unofficial].

**Parameters:**
*   $a, b$: Lower values produce more "opened" (wider/flatter) curves [S1, unofficial].
*   $k_{\text{scale}}$: Scales the output amplitude [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Holes:** Holes may appear when voxel opacity decreases, requiring dynamic changes in footprint size to maintain continuity between neighbor voxels [S1, unofficial]. This is especially noticeable at feature boundaries in tagged volumes [S1, unofficial].
*   **Boundary Continuity:** The ratio of pixel-to-voxel size in zooming views, the shading function, and optical properties define the final footprint size needed to prevent gaps [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def beta_kernel_weight(x, a, b, k_scale):
    """
    Calculate the weight of the Beta function splat kernel.
    
    Args:
        x (float): Normalized distance from center, in range [0, 1].
        a (float): Shape parameter 1.
        b (float): Shape parameter 2.
        k_scale (float): Scaling factor for amplitude.
        
    Returns:
        float: The weight value.
    """
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return k_scale * (x ** a) * ((1.0 - x) ** b)

def splat_beta_kernel(pixel_x, pixel_y, splat_center_x, splat_center_y, 
                      footprint_radius, a, b, k_scale, color, opacity):
    """
    Splat a single voxel using the Beta function kernel.
    
    Args:
        pixel_x, pixel_y: Coordinates of the pixel being shaded.
        splat_center_x, splat_center_y: Center of the voxel/splat.
        footprint_radius: Radius of the footprint in pixel units.
        a, b: Shape parameters.
        k_scale: Scaling factor.
        color: RGB color of the voxel.
        opacity: Opacity of the voxel.
        
    Returns:
        tuple: (accumulated_color, accumulated_opacity) contribution.
    """
    dist = math.sqrt((pixel_x - splat_center_x)**2 + (pixel_y - splat_center_y)**2)
    if dist > footprint_radius:
        return (0.0, 0.0)
    x = dist / footprint_radius
    w = beta_kernel_weight(x, a, b, k_scale)
    effective_opacity = opacity * w
    return (color * effective_opacity, effective_opacity)
```

## Subtopics

### [Deformable Beta Splatting](9228-deformable-beta-splatting.md)
Replaces fixed Gaussian splatting with a deformable Beta Kernel to better capture flat surfaces and specular highlights, and uses Spherical Beta for view-dependent color. Choose this when geometric fidelity and view-dependent appearance modeling are critical.

### [Universal Beta Splatting (UBS)](10589-universal-beta-splatting-ubs.md)
An N-dimensional splatting kernel that replaces the Gaussian distribution with a Beta function to enable independent per-dimension shape control. Choose this when dimensions require fundamentally different profiles (e.g., flat vs. peaked) rather than coupled joint distributions.

## Operating characteristics
*   **Performance:** Beta footprints are smaller than Normal distribution footprints while providing equivalent visual quality, resulting in faster execution (e.g., twice as fast in tested examples) [S1, unofficial].
*   **Tuning:** Easier to tune under visual changes (opacity, zoom) compared to Gaussian kernels [S1, unofficial].
*   **Limitations:** Requires careful management of footprint size to avoid holes when opacity varies, particularly at feature boundaries [S1, unofficial].

## Background
The Beta Function Splatting Kernel was proposed in the context of splatting multiresolution volume data using a feature graph [S1, unofficial]. It was introduced to improve rendering performance by reducing footprint size and simplifying the tuning of visual parameters for classified datasets [S1, unofficial].

## Sources
[S1] Splatting multiresolution volume data using the feature graph, http://hdl.handle.net/2117/86461, fetched 2026-10-26 (unofficial)
