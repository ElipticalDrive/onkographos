# Uniform Sphere Sampling

Also called: Direction Sampling, SphereSampler, Uniform Solid Angle Sampling, UniformSphereSampler, getSampleUniformSolidAngle, sampleUniformSphere

## Overview
Uniform Sphere Sampling generates a random direction vector uniformly distributed over the surface of a unit sphere [S2, S4, unofficial]. It solves the problem of isotropic ray generation, ensuring that every direction on the sphere has an equal probability density function (PDF) of $1/4\pi$ [S2, S4, unofficial]. It sets itself apart from [Random Hemisphere Sampling](2034-random-hemisphere-sampling.md) by covering the full $4\pi$ steradians rather than restricting samples to a half-space, and from [Rejection Sampling for Uniform Sphere Sampling](3286-rejection-sampling-for-uniform-sphere-sampling.md) by using direct spherical coordinate conversion which avoids the computational overhead and variance of rejection loops [G].

## How it works
**Inputs and Outputs**
*   **Input:** Two independent uniform random numbers $u, v \in [0, 1)$ [S1, S2, S4, unofficial]. These are typically derived from a seed or a hash function based on thread/pixel coordinates [S1, S4, unofficial].
*   **Output:** A 3D unit vector $\mathbf{d} = (x, y, z)$ representing the sampled direction [S2, S4, unofficial].

**Data Structures**
The method operates on scalar random values and produces a 3D vector [S1, unofficial]. No complex data structures, fields, sizes, or bit packing are required; intermediate calculations use standard floating-point temporaries [G]. In shader implementations, inputs are typically `vec2` and output is `vec3` [S2, S4, unofficial]. In Python/PyTorch implementations, inputs are generated via `torch.rand` or `np.random` [S5, unofficial].

**Steps**
1.  **Generate Random Inputs:** Obtain two independent uniform random numbers $u$ and $v$ in the range $[0, 1)$ [S1, S2, S4, unofficial].
2.  **Compute Azimuthal Angle ($\phi$):** Calculate the angle in the $xy$-plane:
    $$ \phi = 2\pi u $$
    [S1, S2, S4, unofficial]
3.  **Compute Polar Angle Cosine ($\cos \theta$):** Calculate the cosine of the polar angle (angle from the $z$-axis):
    $$ \cos \theta = 2v - 1 $$
    [S1, S2, S4, unofficial]
    *   This maps the uniform input $v \in [0, 1)$ to $\cos \theta \in [-1, 1]$, ensuring uniform distribution over the sphere's surface area [S2, unofficial].
4.  **Compute Polar Angle Sine ($\sin \theta$):** Calculate the sine of the polar angle:
    $$ \sin \theta = \sqrt{1 - \cos^2 \theta} $$
    [S2, S4, unofficial]
5.  **Convert to Cartesian Coordinates:** Compute the components of the direction vector:
    $$ x = \sin \theta \cos \phi $$
    $$ y = \sin \theta \sin \phi $$
    $$ z = \cos \theta $$
    [S1, S2, S4, unofficial]
6.  **Return Vector:** Return $(x, y, z)$. The formula inherently produces a unit vector, so explicit normalization is unnecessary [G].

**Formulas**
The complete transformation from random inputs $(u, v)$ to direction $\mathbf{d}$ is:
$$ \mathbf{d} = \left( \sqrt{1 - (2v - 1)^2} \cos(2\pi u), \sqrt{1 - (2v - 1)^2} \sin(2\pi u), 2v - 1 \right) $$
[S2, unofficial]
*Note: Sources [S1, unofficial] and [S4, unofficial] use swapped variable names for azimuth and polar angles but implement the identical mathematical mapping.*

**Parameters**
*   $u, v$: Uniform random numbers in $[0, 1)$.
*   $\pi$: Mathematical constant $\approx 3.1415926538$ [S2, unofficial].

**Edge Cases and Pitfalls**
*   **Precision at Poles:** At the poles ($\cos \theta = \pm 1$), $\sin \theta = 0$, making $x$ and $y$ zero regardless of $\phi$. This is mathematically correct and does not introduce bias, but floating-point precision errors in $\sqrt{1 - \cos^2 \theta}$ can occasionally yield negative values under the root due to rounding. Clamping $\cos^2 \theta$ to $[0, 1]$ before subtraction is a safe guard [G].
*   **Random Number Quality:** The uniformity of the output depends heavily on the quality of the input random numbers $u$ and $v$ [G].
*   **Hemisphere vs. Sphere:** If only the upper hemisphere is needed, $z$ should be sampled directly from $[0, 1]$ instead of deriving it from $v \in [0, 1)$ [S6, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_uniform_sphere(u: float, v: float) -> tuple:
    """
    Samples a direction uniformly distributed on the unit sphere.
    
    Args:
        u: Uniform random number in [0, 1) for azimuthal angle.
        v: Uniform random number in [0, 1) for polar angle cosine.
        
    Returns:
        A tuple (x, y, z) representing the unit direction vector.
    """
    # Step 1: Compute azimuthal angle phi
    phi = 2.0 * math.pi * u
    
    # Step 2: Compute cosine of polar angle theta
    cos_theta = 2.0 * v - 1.0
    
    # Step 3: Compute sine of polar angle theta
    # Clamp to avoid precision errors leading to sqrt of negative number
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    
    # Step 4: Convert to Cartesian coordinates
    x = sin_theta * math.cos(phi)
    y = sin_theta * math.sin(phi)
    z = cos_theta
    
    return (x, y, z)
```

## Subtopics

### [Random Hemisphere Sampling](2034-random-hemisphere-sampling.md)
Generates directions uniformly over a hemisphere. Use when rays must point into a specific half-space (e.g., diffuse reflection).

### [Importance Phong Sampling](2224-importance-phong-sampling.md)
Generates directions biased towards a specular lobe. Use for glossy materials to reduce variance.

### [Random Camera Batch Generation](2595-random-camera-batch-generation.md)
Samples camera positions on a sphere. Use for training NeRFs or generating novel views.

### [Rejection Sampling for Uniform Sphere Sampling](3286-rejection-sampling-for-uniform-sphere-sampling.md)
Uses rejection sampling to generate uniform sphere points. Use when trigonometric functions are expensive or unavailable.

### [Spherical Background Sampling](3991-spherical-background-sampling.md)
Maps directions to environment map coordinates. Use for skybox/environment lighting.

### [Anisotropic Scattering via Importance Sampling](4770-anisotropic-scattering-via-importance-sampling.md)
Samples directions based on a phase function. Use for participating media with anisotropic scattering.

### [Spherical Coordinate Test Data Generation](12368-spherical-coordinate-test-data-generation.md)
Generates deterministic spherical test data. Use for validating sampling implementations.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample [G].
*   **Memory Complexity:** $O(1)$ temporaries [G].
*   **Measured Performance:** Fast on GPU shaders; trigonometric function overhead dominates on CPU [G].
*   **Strengths:** Simple to implement, unbiased, covers the full sphere, no rejection loops [G].
*   **Limitations:** Requires trigonometric functions, which can be slower on some hardware compared to rejection sampling [G].
*   **When to Use:** When isotropic direction sampling is required, such as for ambient occlusion, sky sampling, or initial ray generation in path tracing [G].
*   **When Not to Use:** When hemisphere-only sampling is needed (use [Random Hemisphere Sampling](2034-random-hemisphere-sampling.md)), or when trigonometric functions are prohibitively expensive and rejection sampling is preferred [G].

## Background
Uniform Sphere Sampling is a standard Monte Carlo integration technique for generating isotropic directions [S2, unofficial]. It is used in volume rendering and graphics for sky sampling, lighting directions, and camera views [S2, S4, S6, unofficial].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] newDINO/voxel_ray_demo, https://github.com/newDINO/voxel_ray_demo, fetched 2026-10-24 (unofficial)
[S3] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
[S4] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S5] albertgassol1/vf-nerf, https://github.com/albertgassol1/vf-nerf, fetched 2026-10-26 (unofficial)
[S6] yumehiko/3dgs-dataset-builder, https://github.com/yumehiko/3dgs-dataset-builder, fetched 2026-10-27 (unofficial)
