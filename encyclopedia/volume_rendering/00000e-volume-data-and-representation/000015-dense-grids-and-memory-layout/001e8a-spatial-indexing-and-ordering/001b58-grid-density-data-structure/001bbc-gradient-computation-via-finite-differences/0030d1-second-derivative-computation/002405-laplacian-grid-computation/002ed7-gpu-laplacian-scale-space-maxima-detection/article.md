# GPU Laplacian Scale-Space Maxima Detection

Also called: GPU Scale-Space Computation, GPU Scale-Space Computation and Maxima Detection, Laplacian pyramid computation, On-the-fly Scale Detection, Per-iteration scale detection, Ping-Pong Diffusion, Scale abstraction generation

## Overview
This method computes a scale field (scale abstraction) by detecting local maxima of the Laplacian response across a scale space, encoding derivative information in RGBA channels to avoid multiple passes for neighbor comparison [S1, S2][S3, unofficial]. It merges scale-space computation and scale detection into a single per-iteration pass to avoid storing the full scale-space in GPU memory [S1, S2]. Unlike pyramid representations that subsample space and restrict maxima to discrete scales, this approach maintains full spatial resolution to accurately locate Laplacian maxima [S1, S2]. It builds on [Laplacian Grid Computation](3160-laplacian-grid-computation.md) by solving the diffusion equation iteratively on the GPU [S2].

## How it works
**Inputs and Outputs:**
- Input: A 3D texture slice representing the volume data at the current scale iteration $t$ [S1, S2][S3, unofficial].
- Output: A 3D texture slice for the next iteration $t+1$, and a list of pixels denoting scale maxima read back to the CPU [S1, S2][S3, unofficial].

**Data Structures:**
The method uses a ping-pong buffer approach with two 3D textures (or slices thereof) to avoid simultaneous reads and writes to the same memory location [S1, S2]. Each pixel in the texture stores four channels $[R, G, B, A]$ encoding the following values [S1, S2][S3, unofficial]:
- $R$: $L(\mathbf{x}; t+1)$, the diffused field value at the next iteration.
- $G$: $\nabla^2 L(\mathbf{x}; t+1)$, the second derivative (Laplacian of the Laplacian) at the next iteration.
- $B$: $\nabla^2 L(\mathbf{x}; t)$, the second derivative at the current iteration.
- $A$: $\nabla^2 L(\mathbf{x}; t-1)$, the second derivative at the previous iteration.

Here, $L(\mathbf{x}; t)$ denotes the diffused field value at position $\mathbf{x}$ and iteration $t$, and $\nabla^2 L$ denotes its Laplacian [S1, S2][S3, unofficial]. The iteration index $t$ is incremented at each step [S1, S2][S3, unofficial].

**Algorithm Steps:**
1. **Initialization:** Load the initial volume data into the texture memory and compute the initial Laplacian $\nabla^2 L(\mathbf{x}; 0)$ using the 6-point stencil from [Laplacian Grid Computation](3160-laplacian-grid-computation.md) [S1, S2]. Initialize the ping-pong buffers and set $t=1$ [S1, S2].
2. **Diffusion and Derivative Computation:** For each voxel $\mathbf{x}$ in the current slice, solve the diffusion equation (Eq. 4 in [S1, S2]) to compute the diffused value at $t+1$. Simultaneously, compute the second derivatives $\nabla^2 L(\mathbf{x}; t+1)$ and $\nabla^2 L(\mathbf{x}; t)$ [S1, S2][S3, unofficial].
3. **Channel Encoding:** Pack the computed values into the RGBA channels as defined above [S1, S2][S3, unofficial]. Specifically, the Blue channel holds the current Laplacian $\nabla^2 L(\mathbf{x}; t)$, which is used for maxima detection [S1, S2][S3, unofficial].
4. **Maxima Detection:** A pixel is identified as a scale-space maximum if the Laplacian value in the Blue channel ($\nabla^2 L(\mathbf{x}; t)$) is greater than or equal to the Laplacian values of its spatial neighbors at iterations $t-1$ (Alpha channel), $t$ (Blue channel), and $t+1$ (Green channel) [S1, S2][S3, unofficial]. The comparison is performed by reading the neighbor's pixel data from the texture and extracting its G, B, and A channels [S1, S2][S3, unofficial].
5. **Write Output:** Write the new RGBA-encoded pixel to the output texture slice [S1, S2][S3, unofficial].
6. **Ping-Pong Swap:** Swap the input and output textures for the next iteration [S1, S2][S3, unofficial].
7. **Iteration:** Increment $t$. Repeat steps 2-6 until the desired scale range is covered [S1, S2][S3, unofficial].
8. **Readback:** Read back the pixels denoting scale maxima to the CPU and store them as the scale abstraction [S1, S2][S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_scale_space_maxima(field, diffusion_coeff, max_iterations, width, height, depth):
    # Initialize ping-pong RGBA textures: [R, G, B, A]
    # R: L(x; t+1), G: ∇²L(x; t+1), B: ∇²L(x; t), A: ∇²L(x; t-1)
    tex_in = [[[0.0, 0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    tex_out = [[[0.0, 0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    
    # Initialize with t=0 Laplacian in B channel, zeros elsewhere [S1, S2]
    for z in range(depth):
        for y in range(height):
            for x in range(width):
                tex_in[y][x][2] = _stencil_6pt(field, x, y, z, width, height, depth)

    scale_maxima = []
    t = 1

    for iteration in range(max_iterations):
        for z in range(depth):
            for y in range(height):
                for x in range(width):
                    # 1. Solve diffusion equation for t+1 (Eq. 4 formula not provided in sources [S1, S2])
                    next_field_val = field[y][x][z] + diffusion_coeff * _stencil_6pt(field, x, y, z, width, height, depth)

                    # 2. Compute second derivative (Laplacian) for t+1
                    next_laplacian = _stencil_6pt(next_field_val, x, y, z, width, height, depth)
                    curr_laplacian = tex_in[y][x][2]  # ∇²L(x; t)
                    prev_laplacian = tex_in[y][x][3]  # ∇²L(x; t-1)

                    # 3. Channel Encoding: Pack into RGBA for output texture
                    tex_out[y][x][0] = next_field_val          # R: L(x; t+1)
                    tex_out[y][x][1] = next_laplacian          # G: ∇²L(x; t+1)
                    tex_out[y][x][2] = curr_laplacian          # B: ∇²L(x; t)
                    tex_out[y][x][3] = prev_laplacian          # A: ∇²L(x; t-1)

                    # 4. Maxima Detection: Compare B channel of current voxel against G, B, A of spatial neighbors
                    is_max = True
                    for dx, dy, dz in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
                        nx, ny, nz = x+dx, y+dy, z+dz
                        if 0 <= nx < width and 0 <= ny < height and 0 <= nz < depth:
                            n_g = tex_in[ny][nx][1]  # Neighbor's ∇²L at t+1
                            n_b = tex_in[ny][nx][2]  # Neighbor's ∇²L at t
                            n_a = tex_in[ny][nx][3]  # Neighbor's ∇²L at t-1
                            if curr_laplacian < n_g or curr_laplacian < n_b or curr_laplacian < n_a:
                                is_max = False
                                break
                    if is_max:
                        scale_maxima.append((x, y, z, iteration))

        # 5. Ping-Pong Swap
        tex_in, tex_out = tex_out, tex_in
        t += 1

    return scale_maxima

def _stencil_6pt(field, x, y, z, width, height, depth):
    # 6-point Laplacian stencil [G]
    val = field[y][x][z]
    lap = 0.0
    for dx, dy, dz in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
        nx, ny, nz = x+dx, y+dy, z+dz
        if 0 <= nx < width and 0 <= ny < height and 0 <= nz < depth:
            lap += field[ny][nx][nz]
        else:
            lap += val  # Boundary handling: clamp to edge value [G]
    return lap - 6.0 * val
```

**Parameters:**
- `diffusion_coeff`: Coefficient for the diffusion equation. Typical values are not given in the sources. [S1, S2]
- `max_iterations`: Determines the scale range. A 256^3 volume might require up to 64 scales at 8-bit resolution or 16 at 32-bit resolution if stored fully [S1, S2].

**Edge Cases and Pitfalls:**
- **Memory Limitations:** A 512^3 full-precision scale field cannot fit in current GPU texture memory [S2][S3, unofficial]. Solution: Compute at lower resolution or analyze sub-regions [S2][S3, unofficial].
- **Subsampling Artifacts:** If subsampling by a factor of 4, features of sizes from 1 to 4 voxels wide cannot be discerned and will be collectively detected as the smallest size [S2][S3, unofficial].
- **Background Separation:** The approach works best when features are clearly separated from the background. For smooth density variations (e.g., flow simulations), thresholding is needed [S2][S3, unofficial].

## Subtopics

### [Feature Detectors in Scale Space](6587-feature-detectors-in-scale-space.md)
This method detects volumetric structures (blobs) by identifying local maxima of the Laplacian response across a constructed scale space. It determines the representative size and location of features within a volume. Unlike pyramid representations that subsample space and restrict maxima to discrete scales, this approach maintains full spatial resolution to accurately locate Laplacian maxima. It builds on the GPU Laplacian Scale-Space Maxima Detection method [GPU Laplacian Scale-Space Maxima Detection](5852-gpu-laplacian-scale-space-maxima-detection.md) by interpreting the detected maxima as defining parameters for feature descriptors [G].

#### Sub-region Analysis for Large Data Sets
To handle data sets larger than GPU texture memory, analyze sub-regions at a time so each fits in texture memory [S2]. This allows detection of sub-voxel sizes and higher granularity of sizes through zooming [S2]. If subsampling by a factor of 4, features of sizes from 1 to 4 voxels wide cannot be discerned and will be collectively detected as the smallest size [S2].

## Operating characteristics
**Time and Memory Complexity:**
- Memory: O(N) per iteration, where N is the number of voxels, as only one temporary volume is stored at a time [S1, S2]. This avoids the O(N * S) memory requirement for S scales [S1, S2].
- Time: O(N * S), where S is the number of iterations/scales [S1, S2].

**Measured Performance:**
- A 256^3 volume requires 1GB of memory to store 64 scales at 8-bit resolution, or 16 scales at 32-bit resolution if stored fully [S1, S2]. The method avoids this by computing iteratively [S1, S2].
- Tested on an Intel Core 2 Duo 2.4 GHz with 2GB of RAM and an nVidia GeForce 8800 GTX [S1, S2].

**Strengths and Limitations:**
- Strengths: Maintains full spatial resolution; avoids large memory footprint; merges computation and detection [S1, S2][S3, unofficial].
- Limitations: Limited by GPU texture memory for large volumes; subsampling reduces size granularity; requires feature-background separation [S2][S3, unofficial].

**When to Use:**
- Use when memory is constrained and full spatial resolution is maintained for scale detection [S1, S2][S3, unofficial].
- Use when features are clearly separated from the background [S2][S3, unofficial].

**When Not to Use:**
- Do not use for smooth density variations without thresholding [S2][S3, unofficial].
- Do not use if sub-voxel size detection is critical and memory allows for full-resolution storage [S2][S3, unofficial].

## Background
Origin: This method was introduced in the paper "Size-based Transfer Functions: A New Volume Exploration Technique" by Correa, Ma, et al. (2008) [S1, S2][S3, unofficial]. It was developed to address the memory limitations of storing full scale-spaces in GPU memory [S1, S2]. The method is used in volume rendering for size-based transfer functions, allowing for the exploration of volumetric data based on feature size [S1, S2][S3, unofficial].

## Sources
[S1] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://vis.cs.ucdavis.edu/papers/correa_ma_stf_2008.pdf, fetched 2026-10-29
[S2] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29
[S3] Size-based Transfer Functions: A New Volume Exploration Technique, https://www.researchgate.net/publication/23456199_Size-based_Transfer_Functions_A_New_Volume_Exploration_Technique, fetched 2026-10-30 (unofficial)
