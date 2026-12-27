# Particle Density Field Computation

Also called: EME Power Density Computation, GPU-based 3D Power Density Calculation, Parallel Radio Link Calculation, Particle Power Summation, Particle-to-Grid Transfer

## Overview
Particle Density Field Computation generates a 3D scalar field by summing the contributions of a set of particles at each voxel of a 3D grid [S1][S2, unofficial]. It solves the problem of efficiently computing large-scale volumetric data fields, such as electromagnetic environments or particle densities, by leveraging GPU parallelism [S1]. Unlike [Radial Gaussian Density Field Generation](2081-radial-gaussian-density-field-generation.md), which uses normalized radial Gaussians, this method employs a piecewise polynomial kernel and may incorporate environmental factors like terrain masking [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A buffer of particles, each defined by position $(x, y, z)$ and a radius parameter $r$ (stored in $w$) [S2, unofficial]. For electromagnetic applications, inputs also include radio device parameters (Position, Power, Gain, Frequency, System loss) and a terrain height texture [S1].
*   **Outputs:** A 3D scalar field stored in a texture or structured buffer, where each voxel contains the accumulated density or power value [S1][S2, unofficial].

**Data Structures:**
*   **Particle Buffer:** A structured buffer storing particles as $(x, y, z, \text{radius})$ [S2, unofficial].
*   **Terrain Data (Optional):** A $2048 \times 2048$ 2D texture storing elevation data for terrain profile interpolation [S1].
*   **Output Buffer:** A 3D texture or structured buffer storing the output as $(\text{density}, \text{density}, \text{density}, 1.0)$ [S1][S2, unofficial].
*   **Ping-Pong Buffers (Iterative):** Two 3D textures used to accumulate contributions from multiple radio sources iteratively [S1].

**Algorithm Steps:**
1.  **Grid Discretization:** Divide the 3D space into a grid of $m \times k \times n$ voxels [S1]. The resolution is determined by the bounding box and GPU capabilities, typically $256 \times 256 \times 64$ [S1].
2.  **Dispatch:** Launch a compute shader with thread groups of size $8 \times 8 \times 8$ where each thread processes one voxel [S2, unofficial], or execute a fragment shader for each slice of the 3D texture by rendering a single quad [S1].
3.  **Voxel Position:** Calculate the world position of the current voxel:
    $$ \mathbf{t} = (id.x \cdot \Delta, id.y \cdot \Delta, id.z \cdot \Delta) $$
    where $\Delta$ is the voxel spacing (`textureSizeScale`) [S2, unofficial].
4.  **Accumulation:** Initialize an accumulator $p = 0.0$ [S2, unofficial]. Iterate over all particles in the buffer. For each particle $\mathbf{p}_i$:
    a. Calculate the normalized squared distance metric $m^2$:
    $$ m^2 = \frac{\|\mathbf{p}_i - \mathbf{t}\|^2}{r_i^2} $$
    where $\mathbf{p}_i$ is the particle position and $r_i$ is the particle radius [S2, unofficial].
    b. Evaluate the kernel function $f(m^2)$:
    $$ f(m^2) = \begin{cases} 0.25 - m^2 + (m^2)^2 & \text{if } m^2 < 0.5 \\ 0.0 & \text{if } m^2 \ge 0.5 \end{cases} $$
    c. Add the contribution to the accumulator: $p \leftarrow p + f(m^2)$ [S2, unofficial].
    *Note: In electromagnetic contexts, this step may also involve terrain masking using an Interpolation Terrain Model (ITM) and summing pre-computed densities from ping-pong buffers [S1].*
5.  **Output:** Write the accumulated value $p$ to the output buffer at the linearized index corresponding to the voxel [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Inputs: pos_buffer (list of (x, y, z, radius)), num_particles (int),
#         grid_dims (tuple: grid_x, grid_y, grid_z), voxel_scale (float),
#         output_buffer (list of (density, density, density, 1.0))
def compute_density(pos_buffer, num_particles, grid_dims, voxel_scale, output_buffer):
    grid_x, grid_y, grid_z = grid_dims
    for id_z in range(grid_z):
        for id_y in range(grid_y):
            for id_x in range(grid_x):
                # 1. Calculate voxel world position
                test_pos = (id_x * voxel_scale, id_y * voxel_scale, id_z * voxel_scale)
                density = 0.0
                # 2. Iterate over particles
                for i in range(num_particles):
                    particle = pos_buffer[i]
                    diff = (particle[0] - test_pos[0], particle[1] - test_pos[1], particle[2] - test_pos[2])
                    m_sq = (diff[0]**2 + diff[1]**2 + diff[2]**2) / (particle[3]**2)
                    # 3. Evaluate kernel
                    if m_sq < 0.5:
                        density += 0.25 - m_sq + m_sq**2
                # 4. Linearize index and write output
                idx = (id_z * grid_y + id_y) * grid_x + id_x
                output_buffer[idx] = (density, density, density, 1.0)
```

**Parameters:**
*   `voxel_scale`: Voxel spacing between adjacent grid voxels [S2, unofficial].
*   `num_particles`: Total number of particles stored in the particle buffer [S2, unofficial].
*   `grid_dims`: Tuple containing the grid dimensions in X, Y, and Z, used to linearize 3D thread IDs to 1D buffer indices [S2, unofficial].
*   Typical resolution: $256 \times 256 \times 64$ [S1].

**Edge Cases and Pitfalls:**
*   **Sharp Cutoff:** The kernel function uses a hardcoded threshold of $0.5$ for $m^2$, resulting in a sharp cutoff rather than a smooth falloff outside the radius [S2, unofficial].
*   **Bounding Box Limits:** If the required computing area exceeds the defined bounding box, it must be divided into appropriate bricks along latitude and longitude [S1].
*   **Precision:** Floating-point rounding errors can propagate in recursive coefficient updates, leading to unstable results and 'sprinkling' artifacts [S3].

## Subtopics

### Quantization for Exact Arithmetic
A technique to prevent higher-order rounding error propagation during the recursive computation of polynomial coefficients by converting floating-point quantities to fixed-point integers [S3]. It shifts knot positions and coefficients into integer multiples of quantum values $\tau$ (length) and $\zeta$ (field value) [S3]. The update rule becomes integer-only: $\bar{a}_{kd} = \bar{a}_{kd} + \sum_{j=d}^D \binom{j}{d} \bar{a}_{(k-1)j} (\bar{t}_k - \bar{t}_{k-1})^{j-d}$, provided $\zeta_d = \frac{\zeta}{\tau^d}$ [S3]. This avoids the 'sprinkling' artifacts caused by floating-point instability [S3].

## Operating characteristics
*   **Time Complexity:** $O(V \cdot N)$, where $V$ is the number of voxels and $N$ is the number of particles [S1].
*   **Performance:** GPU implementation provides approximately 30x speedup over CPU [S1]. For a $256 \times 256 \times 64$ volume, CPU took 132s (Intel Pentium Dual 1.8 GHz) while GPU took 3.64s (GeForce 8600 GT) [S1].
*   **Memory:** Requires storage for the particle buffer, terrain texture (if used), and output 3D textures (often two for ping-pong accumulation) [S1][S2, unofficial].
*   **Strengths:** High parallelism suitability; efficient for large-scale volumetric data generation [S1].
*   **Limitations:** Sharp kernel cutoffs; potential for rounding errors in recursive methods without quantization [S2, unofficial][S3].

## Background
The method originated in the context of visualizing 3D Electromagnetic Environments (EME) on virtual globes, where calculating radio power density for large areas was computationally prohibitive on CPUs [S1]. It was adapted for general particle density fields in graphics programming contexts, such as GPU-based marching cubes implementations [S2, unofficial]. The quantization variant was proposed to address numerical instability in particle-wise approximation approaches [S3].

## Sources
[S1] GPU-Based Volume Rendering for 3D Electromagnetic Environment on Virtual Globe, https://doi.org/10.5815/ijigsp.2010.01.07, fetched 2026-10-26
[S2] kristofe/UnityGPUMarchingCubes, https://github.com/kristofe/UnityGPUMarchingCubes, fetched 2026-10-26 (unofficial)
[S3] Particle-Wise Higher-Order SPH Field Approximation for DVR, https://arxiv.org/abs/2401.02896v1, fetched 2026-10-26
