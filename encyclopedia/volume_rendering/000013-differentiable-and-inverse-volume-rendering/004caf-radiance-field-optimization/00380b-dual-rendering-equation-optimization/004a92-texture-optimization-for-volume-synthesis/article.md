# Texture Optimization for Volume Synthesis

Also called: Kwatra et al. method adaptation

## Overview
This method synthesizes a 3D cloud volume $V$ from a set of example voxel blocks $C_{ex}$ by minimizing an energy function that measures the distance between input image pixel blocks and rendered voxel blocks [S1]. It adapts the texture optimization technique proposed by Kwatra et al. to the 3D volume domain, treating voxel blocks as optimization variables [S1].

## How it works
**Inputs and Outputs:**
- Input: A single high-resolution photograph $I_{ph}$ (or augmented with a second orthogonal image $I_{xz}$), and a database of example cloud volumes $V_{ex}$ from which voxel blocks $C_{ex} = \{C_1, \dots, C_K\}$ are extracted [S1].
- Output: A synthesized cloud volume $V$ represented as a grid of voxels [S1].

**Data Structures:**
- **Voxel Blocks:** Each example volume $V_i^{ex}$ is resampled so that the grid resolution in the Z-direction equals $N_z$, yielding blocks of dimensions $w \times w \times N_z$ [S1].
- **Vectors:** $x_V^p$ contains the voxel values of block $C(p)$, $x_p^I$ contains the pixel values of block $B_{ph}(p)$ in $I_{ph}$, and they are concatenated into $x_p = \{x_p^I, x_V^p\}$ [S1]. For example blocks, $z = \{z_I, z_V\}$ where $z_I = R(z_V, \tau, L_0^*, L_a^*)$ is the rendered image of $z_V$ using pre-optimized lighting $L_0^*, L_a^*$ and transmittance $\tau$ [S1].

**Parameters:**
- $\lambda$: Relative weighting coefficient for the pixel difference term in the distance metric. Default value is 100 [S1].
- $k$: Number of nearest neighbors searched in the M-step acceleration strategy [S1].
- $\mu$: Relative weighting coefficient for the second image plane difference term (used in the Two-Orthogonal Image Synthesis Extension) [S1].

**Algorithm Steps:**
1. **Preprocessing:** Pre-optimize lighting parameters $L_0, L_a$ by minimizing the difference between rendered images of all example cloud volumes and the input image using a quasi-Newton method [S1]. Extract voxel blocks $C_{ex}$ from the example database $V_{ex}$ [S1].
2. **Sorting:** Sort all voxel blocks in the order in which incident sunlight reaches them. This ensures that transmittance $\tau$ can be calculated for voxels closer to the sun first [S1].
3. **Optimization Loop:** Repeat the following E-step and M-step until the energy converges or a specified number of iterations is reached [S1]:
    - **E-step (Expectation-Step):** Minimize the energy with respect to $x_p$ (specifically $x_V^p$) keeping $z_p$ fixed [S1]. This results in a least squares problem. The energy function is minimized by solving a linear system of equations constructed by making the derivatives of the energy function with respect to $x_V^p$ equal to zero. This simplifies to a weighted average computation of neighbor voxel blocks [S1].
    - **M-step (Maximization-Step):** Minimize the energy with respect to $z_p$ keeping $x_p$ fixed [S1]. This involves searching for the closest vector $z_p$ from the set of all vectors $z$ [S1]. To accelerate this search:
        1. For each $x_V^p$, find $k$ nearest neighbor vectors $z_V^1, \dots, z_V^k$ using the FLANN library [S1].
        2. Render each $z_V^i$ to compute $z_I^i$ [S1].
        3. Search for the closest vector $z_p$ from the set $\{z^1, \dots, z^k\}$ [S1].
    - **Accumulation:** Accumulate the best $z_V^p$ into the corresponding voxels in $V$ [S1].

**Distance Metric:**
The distance $d(x_p, z)$ between the input vector $x_p$ and an example vector $z$ is defined as:
$$ d(x_p, z) = \|x_V^p - z_V\|^2 + \lambda \|x_p^I - z_I\|^2 $$
where $\| \cdot \|$ denotes the standard Euclidean norm [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def synthesize_volume(input_image, example_volumes, lambda_weight=100, k_neighbors=10, max_iter=100, tol=1e-4):
    # Pre-optimize lighting parameters L0, La using quasi-Newton method [S1]
    L0_star, La_star = optimize_lighting_quasi_newton(input_image, example_volumes)

    # Extract voxel blocks C_ex from example database V_ex [S1]
    # Resample example volumes so Z-resolution is Nz [S1]
    Nz = 20  # Example value from sources [S1]
    voxel_blocks = []
    for vol in example_volumes:
        blocks = resample_and_slice(vol, Nz)
        voxel_blocks.extend(blocks)

    # Initialize synthesized volume V as a dictionary mapping 3D coordinates to voxel values [G]
    V = {}

    # Sort voxel blocks by sunlight incidence order [S1]
    sun_direction = (0.0, 0.0, 1.0)
    sorted_blocks = sorted(voxel_blocks, key=lambda b: b.center.dot(sun_direction))

    prev_energy = float('inf')
    for iteration in range(max_iter):
        total_energy = 0.0
        # Process pixels in sunlight order to compute transmittance correctly [S1]
        for p in sorted_pixels_by_sun(input_image, sun_direction):
            # Get input pixel block values [S1]
            x_I_p = input_image.crop(p.x, p.y, w, w)

            # E-step: Update x_V_p keeping z_p fixed [S1]
            # Minimizes energy by solving dE/dx_V_p = 0, simplifying to weighted average of neighbors [S1]
            neighbors = get_neighbor_blocks(V, p, w)
            x_V_p = weighted_average(neighbors) if neighbors else None

            # M-step: Find closest z_p to x_p from all z [S1]
            # Accelerated search: Find k nearest neighbors in voxel space [S1]
            dists = [(math.dist(x_V_p, z_V), z_V) for z_V in voxel_blocks]
            dists.sort(key=lambda x: x[0])
            z_V_candidates = [z_V for _, z_V in dists[:k_neighbors]]

            best_z_V = None
            min_dist = float('inf')

            for z_V_cand in z_V_candidates:
                # Render candidate voxel block to compute z_I [S1]
                z_I_cand = render_volume_block(z_V_cand, L0_star, La_star)

                # Compute distance [S1]
                dist = math.dist(x_V_p, z_V_cand)**2 + lambda_weight * math.dist(x_I_p, z_I_cand)**2

                if dist < min_dist:
                    min_dist = dist
                    best_z_V = z_V_cand

            # Accumulate best voxel block into volume V [S1]
            V[(p.x, p.y)] = best_z_V
            total_energy += min_dist

        if abs(prev_energy - total_energy) < tol:
            break
    return V

def optimize_lighting_quasi_newton(img, vols):
    # Quasi-Newton optimization of L0, La [S1]
    return 0.5, 0.5

def resample_and_slice(vol, Nz):
    # Resample volume to Z-resolution Nz and return list of w x w x Nz blocks [G]
    return [vol]

def sorted_pixels_by_sun(img, dir):
    # Return pixels sorted by projection along dir [G]
    return img.pixels

def get_neighbor_blocks(V, p, w):
    # Retrieve neighboring voxel blocks in V around pixel p [G]
    return []

def weighted_average(blocks):
    # Compute weighted average of neighbor blocks [G]
    return blocks[0] if blocks else None

def render_volume_block(block, L0, La):
    # Render voxel block z_V to image using pre-optimized lighting [S1]
    # Standard volume rendering operator R [S1]
    return block
```

## Subtopics

### Two-Orthogonal Image Synthesis Extension
An extension of the texture optimization method to synthesize a cloud volume such that rendered images from two orthogonal directions (e.g., xy and xz planes) match two input images [S1]. It augments the vector $x_p$ with pixel values from the second image plane ($x_p^{I_{xz}}$) and $z$ with rendered values from the second plane ($z_I^{xz}$) [S1]. The distance metric becomes:
$$ d(x_p, z) = \|x_V^p - z_V\|^2 + \lambda \|x_p^I - z_I\|^2 + \mu \|x_p^{I_{xz}} - z_I^{xz}\|^2 $$
where $\mu$ is a relative weighting coefficient (e.g., $\mu=10$ in experiments) [S1].

### Patch-based Texture Synthesis
A method to synthesize a new texture patch $P_n$ by pasting an example patch $E_n$ from an input image $I_{in}$ into the output $I_{out}$, ensuring boundary matching to avoid feature mismatches [S2]. It uses an overlap region to initialize optimized kd-trees for accelerating approximate nearest neighbors (ANN) search [S2]. In each step, ANN search finds the $k$ most similar patches $\{E_{ni}\}_{i=1}^k$ [S2]. A probability density function (PDF) is computed based on $d(\partial(P_n), \partial(E_{ni}))$ for $i=1$ to $k$, and a patch is randomly chosen according to the computed PDF [S2]. The chosen patch is pasted into $I_{out}$ and the overlap area is blended for smooth transition [S2]. The matching condition is $d(\partial(P_n), \partial(E_n)) < \eta$, where $\partial(\cdot)$ is the boundary zone, $d(\cdot, \cdot)$ is the L2 distance, and $\eta$ is a prescribed constant [S2].

## Operating characteristics
- **Time Complexity:** The M-step is computationally expensive because it involves rendering voxel blocks to compute $z_I$ [S1]. The acceleration strategy using FLANN reduces the search space from $K$ (total number of voxel blocks) to $k$ (number of nearest neighbors), but rendering $k$ blocks per pixel per iteration remains costly [S1].
- **Memory Complexity:** Requires storing the example volume database $V_{ex}$ and the synthesized volume $V$ [S1]. The resolution of the synthesized volume in the example was $64 \times 51 \times 20$ [S1].
- **Measured Performance:** On a desktop PC with an Intel Core-i7 4790 3.60 GHz CPU, the preprocessing time was about 4 minutes for a database of 137 cloud volumes with resolutions ranging from 30 to 60 [S1].
- **Strengths:** Allows for example-based synthesis, preserving realistic textures and structures from the input database [S1].
- **Limitations:** The optimization process is iterative and can be slow due to the rendering required in the M-step [S1].

## Background
The method was proposed by Kei Iwasaki, Yoshinori Dobashi, and Makoto Okabe in their paper "Example-based synthesis of three-dimensional clouds from photographs" presented at CGI ’17, June 27-30, 2017, Yokohama, Japan [S1]. It adapts the texture optimization technique proposed by Kwatra et al. to the 3D volume domain [S1]. The example cloud volume database consists of 137 cloud volumes created using a fluid simulation method [S1].

## Sources
[S1] Example-based synthesis of three-dimensional clouds from photographs, https://doi.org/10.1145/3095140.3095168, fetched 2026-10-29
[S2] NeRF Synthesis with Shading Guidance, https://link.springer.com/chapter/10.1007/978-981-99-9666-7_16, fetched 2026-10-26
