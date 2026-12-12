# Domain Colouring

## Overview
Domain Colouring maps complex numbers (real and imaginary parts) to colors using a cyclic colormap scaled by a degree parameter and brightness derived from the magnitude [S1, unofficial]. It solves the problem of visualizing multi-component or complex-valued scalar fields in a single image by orthogonally encoding phase (direction) as hue and magnitude (amplitude) as brightness [S2, unofficial].

## How it works
**Inputs:**
- `real_part`: Real component of the complex number $z$ [S1, unofficial].
- `imag_part`: Imaginary component of the complex number $z$ [S1, unofficial].
- `cyclic_colourmap`: A 2D array of shape $(N, 3)$ containing $N$ RGB color vectors [S1, unofficial].
- `degree`: An integer scaling factor for the angular resolution [S1, unofficial].

**Outputs:**
- `output`: An RGB color vector for each sample point [S1, unofficial].

**Data Structures:**
- The complex number is represented as $z = \text{real\_part} + i \cdot \text{imag\_part}$ [S1, unofficial].
- The colormap is a lookup table of size $N$ (number of colors) [S1, unofficial].

**Steps:**
1. Compute the argument (phase) of $z$:
   $$ \theta = \arg(z) = \operatorname{atan2}(\text{imag\_part}, \text{real\_part}) $$
   [S1, unofficial]
2. Compute the colormap index:
   $$ \text{index} = \left\lfloor \left( \frac{\theta}{2\pi} + 0.5 \right) \cdot \text{degree} \cdot N \right\rfloor \bmod N $$
   [S1, unofficial]
3. Retrieve the base color:
   $$ c = \text{cyclic\_colourmap}[\text{index}] $$
   [S1, unofficial]
4. Compute the brightness (magnitude):
   $$ b = |z| = \sqrt{\text{real\_part}^2 + \text{imag\_part}^2} $$
   [S1, unofficial]
5. Scale the color by the brightness:
   $$ \text{output} = b \cdot c $$
   [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def domain_colouring(real_part, imag_part, cyclic_colourmap, degree):
    """Maps complex numbers to colors using domain colouring. Operates element-wise on arrays."""
    N = cyclic_colourmap.shape[0]
    theta = math.atan2(imag_part, real_part)
    index = int(math.floor((theta / (2 * math.pi) + 0.5) * degree * N)) % N
    c = cyclic_colourmap[index]
    b = math.sqrt(real_part**2 + imag_part**2)
    return b * c
```

**Parameters:**
- `degree`: Scales the angular resolution of the colormap mapping [S1, unofficial].
- `cyclic_colourmap`: Must be seamless at $\pm \pi$ to avoid discontinuities [S2, unofficial]. Common choices include `twilight`, `HSV`, `infinity`, and `grayscale` [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Magnitude:** If $z=0$, the phase is undefined and brightness $b=0$, resulting in a black pixel regardless of the colormap index [S1, unofficial].
- **Boundary Discontinuities:** If the colormap is not seamless, a sharp color transition appears at the negative real axis where phase jumps from $\pi$ to $-\pi$ [S2, unofficial].

## Subtopics

### Tangent Shading
Projects surface normals onto the plane perpendicular to the ray direction, rotates them to camera space, and applies domain colouring to the resulting 2D tangent vectors [S1, unofficial].
- **Formula:** The tangent vector $\mathbf{t}$ is computed by projecting the surface normal $\mathbf{n}$ onto the plane perpendicular to the ray direction $\mathbf{r}$:
  $$ \mathbf{t} = \mathbf{n} - (\mathbf{n} \cdot \mathbf{r})\mathbf{r} $$
  The vector $\mathbf{t}$ is then rotated by the camera orientation conjugate, and domain colouring is applied to $t_x, t_y$ [S1, unofficial].
- **When to choose:** Use when visualizing spin orientation or surface twist relative to the camera in ray-marched scenes [S1, unofficial].

### Complex-field Direct Volume Rendering
Volumetric 3-D plotting of complex scalar fields $f(x, y, z) \in \mathbb{C}$ sampled on a grid [S2, unofficial]. The magnitude $|f|$ drives opacity and the phase $\arg(f)$ drives colour through a cyclic colormap, allowing amplitude and phase to be read orthogonally in one image [S2, unofficial].
- **Implementation:** Direct volume ray-marching implemented as a Vulkan compute pipeline [S2, unofficial].
- **Input Data:** `std::complex<float|double>` on a grid with x-fastest memory layout [S2, unofficial].
- **Magnitude Mapping:** $|f|$ drives opacity using linear or logarithmic transfer functions, with a decade window for high-dynamic-range data [S2, unofficial].
- **Phase Mapping:** $\arg(f)$ drives colour through a cyclic colormap (e.g., `twilight`, `HSV`, `infinity`, `grayscale`) [S2, unofficial].
- **Output:** R8G8B8A8_UNORM image [S2, unofficial].
- **When to choose:** Use for visualizing quantum-mechanical wavefunctions or other complex-valued volumetric data where both amplitude and phase information are critical [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample point for the basic domain colouring mapping [S1, unofficial]. For complex-field DVR, the cost is dominated by the ray-marching loop, which depends on the number of samples per ray and the density of the volume [S2, unofficial].
- **Memory Complexity:** $O(N)$ for the colormap, where $N$ is the number of colors [S1, unofficial]. For complex-field DVR, $O(V)$ for the volumetric data, where $V$ is the number of grid points [S2, unofficial].
- **Measured Performance:** ~15 ms/frame (~65 FPS) for a 500³ complex field using a Vulkan compute pipeline [S2, unofficial].
- **Strengths:** Orthogonal encoding of magnitude and phase allows simultaneous visualization of both attributes [S2, unofficial].
- **Limitations:** Brightness scaling can obscure phase details in high-magnitude regions [S2, unofficial]. Zero-magnitude regions are black, potentially hiding phase information (though phase is undefined there anyway) [S1, unofficial].
- **When to use:** Visualizing complex scalar fields, vector fields (via tangent shading), or any data that can be naturally mapped to the complex plane [S1, S2, unofficial].
- **When not to use:** Not given in the sources.

## Background
The technique has been adapted for ray marching and volume rendering to visualize complex-valued fields and surface orientations [S1, S2, unofficial]. It is used in scientific visualization, particularly for quantum-mechanical wavefunctions [S2, unofficial].

## Sources
[S1] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S2] steubengineer/imaginaryVolumes, https://github.com/steubengineer/imaginaryVolumes, fetched 2026-10-26 (unofficial)
