# Beta Function Splatting Kernel

Also called: Beta distribution splatting, Beta footprint

## Overview
The Beta Function Splatting Kernel replaces the standard Normal (Gaussian) distribution with a Beta function to define the 2D footprint of a splat [S1, unofficial]. It solves the problem of large footprint sizes associated with Gaussian kernels, offering smaller footprints that maintain equivalent visual quality while significantly reducing rendering time [S1, unofficial]. Unlike Gaussian kernels, the Beta function allows independent control over the openness, height, and width of the curve, making it easier to tune visual parameters like opacity and zoom [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $x$: Input variable to the Beta function within the range $[0, 1]$, used to control the curve's shape [S1, unofficial].
    *   $a, b$: Shape parameters controlling the curve's profile [S1, unofficial].
    *   $k_{scale}$: Scaling factor determining the maximum height/weight of the kernel [S1, unofficial].
*   **Outputs:**
    *   $W$: The kernel weight (opacity/density contribution) at input $x$ [S1, unofficial].

**Data Structures:**
The kernel is defined by the scalar parameters $a$, $b$, and $k_{scale}$ [S1, unofficial].

**Formula:**
The kernel value $W$ is calculated as:
$$ W(x) = k_{scale} \cdot x^a \cdot (1 - x)^b $$
where $x \in [0, 1]$ [S1, unofficial].

**Parameters:**
*   $a, b$: Shape parameters. Identical values ($a=b$) produce symmetric curves [S1, unofficial]. Lower values produce more "opened" (wider/flatter) curves [S1, unofficial].
*   $k_{scale}$: Scaling factor applied to adjust the range/height [S1, unofficial].

**Steps:**
1.  Calculate the input value $x$ for the kernel function, ensuring $x$ is clamped to $[0, 1]$ [S1, unofficial].
2.  Compute the base Beta function value: $x^a \cdot (1 - x)^b$ [S1, unofficial].
3.  Multiply by the scaling factor $k_{scale}$ to obtain the final weight $W$ [S1, unofficial].

**Pitfalls:**
*   **Holes at Boundaries:** Holes may appear when voxel opacity decreases, requiring dynamic changes in footprint size to maintain continuity between neighbor voxels [S1, unofficial]. This is especially noticeable at feature boundaries in tagged volumes [S1, unofficial].
*   **Tuning:** The ratio of pixel-to-voxel in zooming views, the shading function, and optical properties define the final footprint size needed for continuity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def beta_kernel(x: float, a: float, b: float, k_scale: float) -> float:
    """
    Computes the Beta function splatting kernel weight.
    
    Args:
        x: Input variable to the Beta function, clamped to [0, 1].
        a: Shape parameter for the rising edge.
        b: Shape parameter for the falling edge.
        k_scale: Scaling factor for the maximum weight.
        
    Returns:
        Kernel weight W.
    """
    # Clamp x to [0, 1] to handle boundary conditions
    if x < 0.0:
        x = 0.0
    elif x > 1.0:
        x = 1.0
        
    # Compute x^a * (1-x)^b
    # Handle edge cases where 0^0 is mathematically 1, but float pow may return NaN or 0
    term1 = x ** a if x > 0 or a == 0 else 1.0
    term2 = (1.0 - x) ** b if (1.0 - x) > 0 or b == 0 else 1.0
    
    return k_scale * term1 * term2
```

## Subtopics

### [Deformable Beta Splatting](9228-deformable-beta-splatting.md)
Replaces fixed Gaussian kernels with deformable Beta kernels to better capture flat surfaces and specular highlights, and uses Spherical Beta for view-dependent color.

### [Universal Beta Splatting (UBS)](10589-universal-beta-splatting-ubs.md)
An N-dimensional kernel allowing independent per-dimension shape control, addressing limitations of coupled Gaussian distributions.

## Operating characteristics
*   **Performance:** Beta footprints are smaller than Normal distribution footprints while providing equivalent visual quality, resulting in faster execution (e.g., twice as fast in tested examples) [S1, unofficial].
*   **Limitations:** Requires careful tuning of footprint size relative to voxel opacity to avoid visual artifacts like holes at feature boundaries [S1, unofficial].

## Background
The Beta Function Splatting Kernel was proposed in the context of splatting multiresolution volume data using a feature graph [S1, unofficial]. It was introduced as a generic footprint function to improve rendering performance by reducing footprint size and simplifying the tuning of visual parameters [S1, unofficial].

## Sources
[S1] Splatting multiresolution volume data using the feature graph, http://hdl.handle.net/2117/86461, fetched 2026-10-26 (unofficial)
