# Isotropic SPH

Also called: SPH Kernel Reconstruction, Standard SPH

## Overview
Isotropic SPH is a particle-based volume rendering method that reconstructs values at arbitrary locations in a flow field by weighting particle contributions based on distance using a spherically symmetric smoothing kernel [S2]. It differs from its parent, Anisotropic SPH, by using an isotropic support radius $h$ that defines a spherical support domain rather than an ellipsoidal one [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of particles, where each particle $i$ has a position $\mathbf{x}_i$, a scalar attribute value $A_i$, and a smoothing length $h_i$ [S2]. A query point $\mathbf{x}$ specifies the location for reconstruction [S2].
*   **Output:** The reconstructed scalar field value $A(\mathbf{x})$ at the query point [S2].

**Data Structures**
To reduce neighbor search complexity from $O(N^2)$ to $O(N \cdot c)$, the simulation domain is divided into uniform spatial cells of size $h$ [S1]. This cell structure is solely for data handling and does not introduce a grid-based simulation methodology [S1]. The cell size corresponds to the particle support radius [S1].

**Kernel Function**
The reconstruction uses a kernel function to weight particle contributions based on the distance $\|\mathbf{r}\|$ from the sample location to the particle, considering only particles within one smoothing length $h$ [S2]. For a query point $\mathbf{x}$ and a particle at $\mathbf{x}_i$, let $\mathbf{r} = \mathbf{x} - \mathbf{x}_i$ be the vector from the sample to the particle [S2]. The kernel value $W(\mathbf{r}, h)$ is defined as [S2]:
$$W(\mathbf{r}, h) = \frac{15}{\pi h^6} \begin{cases} (h - \|\mathbf{r}\|)^3 & \text{if } 0 \leq \|\mathbf{r}\| \leq h \\ 0 & \text{if } \|\mathbf{r}\| > h \end{cases}$$
Where:
*   $W$ is the kernel weight [S2].
*   $h$ is the smoothing length, a scalar representing the particle's radius of influence [S2].
*   $\|\mathbf{r}\|$ is the Euclidean distance between the sample point and the particle [S2].

**Reconstruction Formula**
The value at a sample location of an arbitrary quantity is the weighted sum of the quantity's value per particle [S2]:
$$A(\mathbf{x}) = \sum_{i \in \text{neighbors}} A_i W(\mathbf{x} - \mathbf{x}_i, h_i)$$

**Parameter Determination**
For near-incompressible fluids, a single global smoothing length $h$ is commonly used [S2]. If $h$ is derived from particle rest volume $V_i$ and a target neighbor count $N_h$, it is calculated as [S1]:
$$h_i = \sqrt[3]{\frac{3 N_h V_i}{4 \pi}}$$
Typical values:
*   $N_h = 50$ for the cubic spline kernel [S1].
*   $V_i$ is the rest volume of particle $i$ (e.g., $\frac{4}{3}\pi r^3$ for a spherical particle of radius $r$) [S1].

**Algorithm Steps**
1.  **Preprocessing:** Divide the simulation domain into uniform cells of size $h$ for spatial indexing [S1]. Map each particle to its corresponding cell based on position $\mathbf{x}_i$ [S1].
2.  **Query:** For a sample point $\mathbf{x}$, identify the grid cell containing $\mathbf{x}$ [S1].
3.  **Neighbor Search:** Retrieve all particles located in the current cell and its neighboring cells [S1].
4.  **Filter:** For each candidate particle $i$, calculate the distance $d = \|\mathbf{x} - \mathbf{x}_i\|$. Discard particles where $d > h_i$ [S2].
5.  **Weight Calculation:** For remaining particles, compute the kernel weight $W_i$ using the kernel function formula [S2].
6.  **Accumulation:** Sum the products $A_i \cdot W_i$ to produce the final field value [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def reconstruct_isotropic_sph(query_point, particles, smoothing_length):
    """
    Reconstructs a scalar field value at query_point using isotropic SPH.
    Args:
        query_point: 3D tuple (x, y, z)
        particles: List of dicts with keys 'pos' (3-tuple), 'attr' (float), 'h' (float)
        smoothing_length: Scalar float, global h for all particles
    Returns:
        float: Reconstructed value at query_point
    """
    total_value = 0.0
    h = smoothing_length
    coeff = 15.0 / (math.pi * (h ** 6))

    for p in particles:
        # Explicit distance calculation
        dx = query_point[0] - p['pos'][0]
        dy = query_point[1] - p['pos'][1]
        dz = query_point[2] - p['pos'][2]
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)

        if dist <= h:
            weight = coeff * ((h - dist) ** 3)
            total_value += p['attr'] * weight

    return total_value
```
*Note: In practice, a uniform grid of size $h$ is used to retrieve the `particles` list efficiently, reducing complexity to $O(N \cdot c)$ [S1].*

**Edge Cases and Pitfalls**
*   **Variable Smoothing Lengths:** When particles have different $h_i$ values, symmetric or gather formulations are used. For rendering at arbitrary points, the gather formulation using the particle's own $h_i$ is standard [S1].
*   **Support Domain:** Only particles within one smoothing length $h$ contribute to the reconstruction [S2].

## Operating characteristics
*   **Time Complexity:** $O(N^2)$ without spatial indexing, reduced to $O(N \cdot c)$ with uniform cells of size $h$, where $c$ is the number of particles accessed per particle [S1].
*   **Memory Complexity:** $O(N)$ to store particle positions and attributes, plus overhead for the spatial grid structure [S1].
*   **Strengths:** Provides a continuous volumetric representation from discrete particles using a simple spherical support domain [S1, S2].
*   **Limitations:** Produces spherical blobs, which may not capture directional stretching or thin fluid sheets as effectively as anisotropic methods [S1].
*   **When to use:** Suitable for near-incompressible fluids where a single smoothing length is used and directional stretching is negligible [S1, S2].
*   **When not to use:** Unsuitable for flows requiring ellipsoidal support domains to handle directional stretching or fluid surfaces [S1].

## Background
Smoothed Particle Hydrodynamics (SPH) is a particle-based fluid simulation technique that uses a kernel function to reconstruct values at arbitrary locations in a flow field [S2]. The isotropic formulation, which assumes an isotropic support radius $h$ resulting in a spherical support domain, is the standard approach in many SPH simulations [S1]. The method relies on weighting particle contributions based on distance, considering only particles within the smoothing length [S2].

## Sources
[S1] Multi‐Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics, https://doi.org/10.1111/cgf.14090, fetched 2026-10-28
[S2] WebGL-Enabled Remote Visualization of Smoothed Particle Hydrodynamics Simulations, https://doi.org/10.2312/eurovisshort.20151116, fetched 2026-10-26
