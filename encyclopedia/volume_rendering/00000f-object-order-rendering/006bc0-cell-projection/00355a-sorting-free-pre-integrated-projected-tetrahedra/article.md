# Sorting-free Pre-integrated Projected Tetrahedra

Also called: Pre-integrated Projected Tetrahedra, Sorting-free approach that controls the fragment rendering by using the opacity value, Sorting-free technique for volume rendering of an irregular volume dataset

## Overview
Sorting-free Pre-integrated Projected Tetrahedra (SPT) is a sorting-free volume rendering technique for irregular volume datasets that employs projected tetrahedra with pre-integration [S1]. It solves the problem of low image quality in particle-based methods (visible footprints) and the scalability/visibility-sorting requirements of conventional methods by treating volume rendering as a stochastic process where sampling points occur along a viewing ray with probability equal to opacity [S1]. Unlike conventional Projected Tetrahedra, it does not require visibility sorting of tetrahedral cells from back to front [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An irregular volume dataset represented as a tetrahedral mesh; a transfer function mapping density to luminosity/color; a viewing ray defined by the camera position and pixel coordinates [S1].
*   **Output:** A rendered image pixel value (brightness/color) [S1].

**Data Structures:**
*   **Tetrahedral Mesh:** Defined by vertices and connectivity; each tetrahedron contains scalar field data (density $\rho$) [S1].
*   **Ray Segments:** The viewing ray is subdivided into segments where particle luminosity ($c_k$) and density ($\rho_k$) are constant [S1].

**Core Optical Model:**
The method uses the density emitter model, where the 3D scalar field is characterized as a varying density emitter with a single level of scattering [S1]. The opacity is derived from the number of particles in a unit volume, assuming the number of particles follows a Poisson distribution [S1].

**Numbered Steps:**
1.  **Subdivision:** Subdivide the viewing ray into segments where particle luminosity ($c_k$) and density ($\rho_k$) are constant [S1].
2.  **Opacity Calculation:** Calculate the opacity for each segment based on the Poisson distribution assumption [S1].
3.  **Stochastic Rendering:** Use the opacity value to control fragment rendering to achieve semi-transparency without alpha-blending by repeating the calculation multiple times [S1].
    *   **Step 1:** Fragments are rendered with a probability equal to the opacity value at each ray-segment along a viewing ray [S1].
    *   **Step 2:** The luminosity is accumulated if the fragment is not discarded [S1].
    *   **Step 3:** Steps 1 and 2 are repeated $N$ times, and the resulting brightness values are accumulated to obtain the average [S1].

**Formulas:**
*   **Brightness Calculation:** The brightness $B_k$ for a ray segment is calculated as:
    $$ B_k = c_k \times (1 - e^{-\rho \times A \times \Delta t}) $$
    where $c_k$ is particle luminosity, $\rho$ is particle density, $A$ is the cross-sectional area of the ray segment within the tetrahedron, and $\Delta t$ is the ray-segment length [S1].
*   **Opacity:** The opacity $\tau$ is given by:
    $$ \tau = 1 - e^{-\rho \times A \times \Delta t} $$
    where $\pi r^2 \rho \Delta t$ expresses the number of particles in a ray segment [S1].
*   **Probability of Luminosity:** The possibility that the $k$-th luminosity equals the brightness value is defined by the event where there is no particle from the first to the $(k-1)$-th ray-segments and more than one particle in the $k$-th ray segment [S1].

**Parameters:**
*   **Repetition Level ($N$):** The number of times the rendering calculation is repeated [S1]. Typical values tested include 1, 25, 100, and 144 [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The error of stochastic volume rendering decreases with the number of repetitions [S1].
*   **Boundaries:** Concave sub-volumes fail visibility-order compositing strategies, which is why sorting-free methods are preferred [S1].
*   **Drastic Density Changes:** Unlike Particle-based Volume Rendering (PBVR), this method handles precipitous transfer functions better, visualizing continuous iso-surfaces where PBVR generates an insufficient number of particles [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def random_float():
    """Returns a random float in [0, 1)."""
    return random.random()

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

def compute_plane(p1, p2, p3):
    """Computes plane normal and d for ax+by+cz+d=0."""
    normal = cross(sub(p2, p1), sub(p3, p1))
    return normal, -dot(normal, p1)

def intersect_ray_tetrahedron(ray_o, ray_d, v0, v1, v2, v3):
    """
    Returns a list of intersection segments for a ray against a tetrahedron.
    Each segment is a dict with 'length', 'area', and 'density'.
    Uses the slab method for ray-convex polyhedron intersection.
    """
    segments = []
    t_min, t_max = 0.0, float('inf')
    # Define tetrahedron faces as plane equations
    faces = [
        compute_plane(v0, v1, v2), compute_plane(v0, v2, v3),
        compute_plane(v0, v1, v3), compute_plane(v1, v2, v3)
    ]
    for normal, d in faces:
        denom = dot(ray_d, normal)
        if abs(denom) > 1e-8:
            t = -(dot(ray_o, normal) + d) / denom
            if denom > 0:
                t_min = max(t_min, t)
            else:
                t_max = min(t_max, t)
    if t_min < t_max:
        length = t_max - t_min
        area = 1.0  # Cross-sectional area of the ray within the cell [G]
        segments.append({'length': length, 'area': area, 'density': 0.0})
    return segments

def render_pixel_stochastic(ray_o, ray_d, tetrahedra, transfer_function, repetition_level):
    """
    Renders a single pixel using the sorting-free pre-integrated projected tetrahedra method.
    """
    total_brightness = 0.0
    for rep in range(repetition_level):
        current_brightness = 0.0
        for tet in tetrahedra:
            segments = intersect_ray_tetrahedron(ray_o, ray_d, *tet.vertices)
            for seg in segments:
                seg['density'] = tet.density
                opacity = 1.0 - math.exp(-seg['density'] * seg['area'] * seg['length'])
                if random_float() < opacity:
                    current_brightness += transfer_function(seg['density'])
        total_brightness += current_brightness
    return total_brightness / repetition_level
```

## Subtopics

### Projected Tetrahedra
A fast algorithm for unstructured volume visualization that generates triangles which may be rendered by hardware acceleration [S1]. It is a view-dependent technique that needs to sort the tetrahedra before rendering [S1]. [Link](877-projected-tetrahedra.md)

### Sorting-free Projected Tetrahedra
A technique that removes the need for visibility sorting in projected tetrahedra rendering [S1]. [Link](7393-sorting-free-projected-tetrahedra.md)

### Particle-based Volume Rendering (PBVR)
A particle-based technique that suffers from visible footprints and insufficient particle generation in high-density gradients [S1]. [Link](820-tetrahedral-volume-rendering.md)

### Hardware-Assisted Visibility Sorting (HAVS)
A technique that uses k-buffer for visibility sorting, requiring significant memory overhead [S1]. [Link](5625-hardware-assisted-projection.md)

## Operating characteristics
*   **Time Complexity:** The computational complexity of the basic brightness calculation is $O(n^2)$ if intermediate brightness values are considered [S1]. The performance is greatly influenced by the number of pixels [S1].
*   **Memory Complexity:** PBVR is memory-consuming since the increase in image resolution affects the number of particles [S1]. HAVS requires memory space for sorting cell faces about twice that for tetrahedral cells, whereas PBVR avoids this overhead [S1].
*   **Measured Performance:** On an NVIDIA GeForce 9600GT, PBVR can render ~10 million particles at 25.7 milliseconds per repetition with 1024x1024 resolution [S1]. For 1024x1024 resolution, the computing time is estimated at 1.4 seconds per repetition for larger datasets [S1].
*   **Strengths:** Sorting-free, avoiding artifacts caused by insufficient k-buffer size (HAVS) and visible footprints (PBVR) [S1]. Handles large-scale irregular volumes distributed across multiple computing nodes [S1]. Better handling of precipitous transfer functions compared to PBVR [S1].
*   **Limitations:** Performance is heavily influenced by the number of pixels and requires multiple repetitions for high-quality images, which can be computationally expensive [S1].
*   **When to Use:** Suitable for large-scale irregular volume datasets where visibility sorting is difficult or impossible (e.g., distributed computing environments) and where particle-based methods produce visible artifacts [S1].
*   **When Not to Use:** When real-time performance is critical and the dataset is small enough for efficient sorting (HAVS may be faster for smaller datasets) [S1]. Preferred over PBVR when the dataset contains fewer than 24.5 million tetrahedral cells [S1].

## Background
The method was introduced in a paper titled "Sorting-free pre-integrated projected tetrahedra" [S1]. It addresses the limitations of conventional volume rendering techniques that require visibility sorting, which is difficult for large-scale irregular volumes distributed across multiple computing nodes [S1]. The technique was developed to solve the low image quality issues of particle-based volume rendering, particularly when the viewing point is near the volume dataset [S1]. It applies the concept of stochastic volume rendering to object-order volume rendering techniques like cell-by-cell rendering [S1].

## Sources
[S1] Sorting-free pre-integrated projected tetrahedra, https://doi.org/10.1145/1838544.1838546, fetched 2026-11-01
