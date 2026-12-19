# Particle-based Volume Rendering (PBVR)

Also called: Particle Density Estimation for PBVR, Particle density estimation, Particle-based Volume Rendering with Density Estimation, Stochastic approach for previewing large irregular volume datasets, Tetrahedral Particle Generation

## Overview
Particle-based Volume Rendering (PBVR) is a stochastic rendering technique that represents unstructured volume data as a distribution of 3D particles, avoiding the occlusion and visibility-sorting bottlenecks of traditional ray-casting [S2, unofficial]. Unlike standard Object-space PBVR (O-PBVR) which generates opaque particles and causes visible boundaries when footprints intersect, this method derives particle density directly from the optical model equation to ensure the final image is uniquely determined by the transfer function, independent of arbitrary particle counts or sub-pixel resolutions [S2, unofficial]. It is designed as a preview technology for large-scale irregular volume datasets that exceed available memory, leveraging streaming processing without visibility sorting [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Unstructured volume data (typically tetrahedral meshes), a transfer function mapping scalar values to opacity ($\alpha$) and color, a sub-pixel level parameter ($L$), and a ray segment length ($\Delta t$) [S2, unofficial].
*   **Output:** A 2D image where each pixel value is the average luminance of its constituent sub-pixels [S2, unofficial].

**Data Structures:**
*   **Particle:** A structure containing 3D position $(x, y, z)$, color $(R, G, B)$, and normal $(n_x, n_y, n_z)$ [S2, unofficial].
*   **Particle Buffer:** A buffer prepared by subdividing the frame buffer into $L^2$ sub-pixels per pixel to store depth and color for occlusion handling [S2, unofficial].

**Parameters:**
*   **Sub-pixel level ($L$):** An integer controlling detail and flicker reduction [S2, unofficial]. Typical values range from 1 to 10, with 7 used in performance tests [S2, unofficial].
*   **Particle radius ($r$):** Defined as $r = \frac{1}{2 \cdot L}$, ensuring the particle diameter divides the pixel width evenly [S2, unofficial].

**Method Steps:**

1.  **Particle Density Estimation:**
    Calculate the particle density $\rho$ required to match the opacity $\alpha$ from the transfer function over a ray segment of length $\Delta t$ [S2, unofficial]. The density is derived from the particle emission model [S2, unofficial]:
    $$ \rho = \frac{-\log(1 - \alpha)}{\pi r^2 \Delta t} $$
    Alternatively, expressed with a constant $k$ derived from the model:
    $$ \rho = \frac{k \cdot L^2}{\Delta t} $$
    where $L$ is the sub-pixel level [S2, unofficial].

2.  **Particle Generation (Streaming):**
    For each tetrahedral cell $T_i$ in the dataset (processed in streaming order to avoid memory overflow):
    a. Determine the representative density $\rho_g$ at the cell's centroid [S2, unofficial]. Assume uniform density within the cell [S2, unofficial].
    b. Calculate the expected number of particles $N$ for the cell volume $V_{Cell}$:
       $$ N = \rho_g \cdot V_{Cell} $$
    c. Determine the integer number of particles $n$ to generate using a random threshold $R \in [0, 1)$:
       $$ n = \begin{cases} \lfloor N \rfloor + 1 & \text{if } R \le N - \lfloor N \rfloor \\ \lfloor N \rfloor & \text{otherwise} \end{cases} $$
    d. Generate $n$ particles inside the tetrahedron using barycentric coordinates [S2, unofficial]. For each particle $j$:
       i. Generate 4 random numbers $b_k \in [0, 1]$ for $k=0,1,2,3$ [S2, unofficial].
       ii. Normalize them: $s = \sum_{k=0}^{3} b_k$, then $b_k \leftarrow b_k / s$ [S2, unofficial].
       iii. Compute position $P_j$ and normal $N_j$ using the tetrahedron vertices $V_k$ and vertex normals $n_k$:
            $$ P_j = \sum_{k=0}^{3} b_k V_k $$
            $$ N_j = \sum_{k=0}^{3} b_k n_k $$
       [S2, unofficial]

3.  **Projection and Discretization:**
    a. Project each generated particle onto the image plane [S2, unofficial].
    b. Discretize the projected coordinates to sub-pixel positions based on the sub-pixel level $L$ [S2, unofficial].

4.  **Sub-pixel Rendering:**
    a. Divide each pixel into $L^2$ sub-pixels [S2, unofficial].
    b. Render particles into the particle buffer for each sub-pixel [S2, unofficial]. Use an O-buffer (depth buffer) to ensure only the closest (front-most) opaque particle contributes to the sub-pixel's luminance [S2, unofficial].

5.  **Final Image Composition:**
    a. Calculate the luminance value for each sub-pixel [S2, unofficial].
    b. Average the luminance values of all $L^2$ sub-pixels within a pixel to determine the final pixel value [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def particle_based_volume_rendering(tetrahedra_stream, transfer_function, sub_pixel_level, image_width, image_height, ray_segment_length):
    """
    Renders volume data using particle-based density estimation.
    :param tetrahedra_stream: Iterator yielding tetrahedral cells with .vertices, .normals, .centroid_scalar, .volume.
    :param transfer_function: Callable(scalar) -> (alpha, color)
    :param sub_pixel_level: Integer L controlling resolution and particle radius.
    :param image_width, image_height: Output image dimensions.
    :param ray_segment_length: Delta t for density calculation.
    :return: 2D list of RGB tuples.
    """
    # Initialize particle buffer: stores (depth, color) for each sub-pixel
    num_sub_pixels = sub_pixel_level * sub_pixel_level
    buffer = [None] * (image_width * image_height * num_sub_pixels)

    # Particle radius r = 1 / (2 * L)
    r = 1.0 / (2.0 * sub_pixel_level)

    for tet in tetrahedra_stream:
        # 1. Get density from transfer function at centroid
        scalar_val = tet.centroid_scalar
        alpha, color = transfer_function(scalar_val)

        # 2. Density estimation
        rho = -math.log(1.0 - alpha) / (math.pi * r**2 * ray_segment_length)

        # 3. Expected particle count
        cell_volume = tet.volume
        expected_n = rho * cell_volume

        # 4. Integer particle count with random threshold
        rand_val = random.random()
        if rand_val <= (expected_n - math.floor(expected_n)):
            n = math.floor(expected_n) + 1
        else:
            n = math.floor(expected_n)

        # 5. Generate particles using barycentric coordinates
        vertices = tet.vertices  # List of 4 (x, y, z)
        normals = tet.normals    # List of 4 (nx, ny, nz)

        for _ in range(n):
            # Generate barycentric coordinates
            b = [random.random() for _ in range(4)]
            s = sum(b)
            b = [bi / s for bi in b]

            # Compute particle position and normal
            px = sum(b[k] * vertices[k][0] for k in range(4))
            py = sum(b[k] * vertices[k][1] for k in range(4))
            pz = sum(b[k] * vertices[k][2] for k in range(4))

            pnx = sum(b[k] * normals[k][0] for k in range(4))
            pny = sum(b[k] * normals[k][1] for k in range(4))
            pnz = sum(b[k] * normals[k][2] for k in range(4))

            # 6. Project to image plane (standard perspective/orthographic projection)
            # In practice, apply camera projection matrix to transform world coords to pixel space [G]
            proj_x, proj_y = px, py
            depth = pz

            # 7. Discretize to sub-pixel
            pix_x = int(math.floor(proj_x))
            pix_y = int(math.floor(proj_y))
            sub_x = int(math.floor((proj_x - pix_x) * sub_pixel_level))
            sub_y = int(math.floor((proj_y - pix_y) * sub_pixel_level))

            # Clamp to bounds
            pix_x = max(0, min(image_width - 1, pix_x))
            pix_y = max(0, min(image_height - 1, pix_y))
            sub_x = max(0, min(sub_pixel_level - 1, sub_x))
            sub_y = max(0, min(sub_pixel_level - 1, sub_y))

            # 8. Render to buffer (O-buffer logic)
            idx = (pix_y * image_width + pix_x) * num_sub_pixels + (sub_y * sub_pixel_level + sub_x)
            current = buffer[idx]
            if current is None or depth < current[0]:
                buffer[idx] = (depth, color)

    # 9. Average sub-pixels to final image
    image = [[(0.0, 0.0, 0.0)] * image_width for _ in range(image_height)]
    for y in range(image_height):
        for x in range(image_width):
            r_sum, g_sum, b_sum = 0.0, 0.0, 0.0
            count = 0
            for sy in range(sub_pixel_level):
                for sx in range(sub_pixel_level):
                    idx = (y * image_width + x) * num_sub_pixels + (sy * sub_pixel_level + sx)
                    if buffer[idx] is not None:
                        c = buffer[idx][1]
                        r_sum += c[0]; g_sum += c[1]; b_sum += c[2]
                        count += 1
            if count > 0:
                image[y][x] = (r_sum / count, g_sum / count, b_sum / count)
            else:
                image[y][x] = (0.0, 0.0, 0.0)
    return image
```

**Pitfalls:**
*   **Flicker:** Particle positions are determined stochastically, so changing the random seed alters the image [S2, unofficial]. This flicker is mitigated by increasing the sub-pixel level [S2, unofficial].
*   **Boundary Artifacts:** Assuming uniform density within a tetrahedron using the centroid value may cause artifacts at cell boundaries if the density varies significantly or the aspect ratio is high [S2, unofficial].
*   **Large Projections:** If tetrahedra are projected large relative to the image size, artifacts appear near grid faces due to discretization errors in overlapping projected areas [S2, unofficial].

## Subtopics

### [Image Composition-based Parallel Particle Based Volume Rendering](15440-image-composition-based-parallel-particle-based-volume-rende.md)
A parallel variant that reduces memory consumption by gathering and processing image data (color and depth) instead of particle data. It uses a sort-last approach where nodes generate partial images from assigned sub-volumes, which are then merged. Unlike traditional parallel PBVR, it eliminates particles immediately after projection, keeping memory usage constant regardless of ensemble repetitions.

### [Particle-Based Fused Rendering](24049-particle-based-fused-rendering.md)
A technique for handling multiple intersecting irregular volumes (e.g., from coupled simulations) without visibility sorting. It solves the artifact problem where cell boundaries become visible in standard O-PBVR by using an image-space approach to model data as a stochastic distribution of particles, enabling semi-transparent rendering of multiple volumes.

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** O(1) with respect to the total dataset size when using streaming, as only one tetrahedral cell and its generated particles are held in memory at a time [S2, unofficial]. The particle buffer is prepared by subdividing the frame buffer into $L^2$ sub-pixels per pixel to store depth and color for occlusion handling [S2, unofficial].
*   **Time:** Linear with respect to the number of tetrahedral cells and the number of generated particles [S2, unofficial]. Processing time scales linearly with the number of cells [S2, unofficial].

**Measured Performance:**
*   On the Sf2 dataset (9.0M particles, sub-pixel level 7): Sampling time 6202 msec, Rendering time 1106 msec [S2, unofficial].
*   Rendering 1.25M tetrahedral cells (bucky ball) at sub-pixel level 1 achieved 23.6 fps [S2, unofficial].
*   Processing 1.0 billion tetrahedra took approximately 10,000 seconds [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** No visibility sorting required; handles datasets larger than available RAM via streaming; uniquely determined images from transfer functions [S2, unofficial].
*   **Limitations:** Flicker (stochastic variation) occurs due to random particle placement, mitigated by increasing the sub-pixel level [S2, unofficial]. Artifacts may appear near grid faces if density varies significantly within a tetrahedron or if tetrahedra are projected large relative to the image size [S2, unofficial]. Not a replacement for high-fidelity volume ray-casting but a preview tool [S2, unofficial].

## Background
Originated by Takuma Kawamura, Naohisa Sakamoto, Akira Yamasaki, and Koji Koyamada in 2008 [S2, unofficial]. The method was developed to address the memory bandwidth bottleneck caused by visibility sorting in large-scale unstructured volume rendering [S2, unofficial]. Previous PBVR methods used Metropolis sampling with opacity as energy, leading to non-unique images dependent on particle count [S2, unofficial]. This method derives particle density directly from the optical model equation to ensure unique image generation [S2, unofficial]. It is used for previewing large-scale unstructured volume data from distributed simulation environments where data aggregation is difficult [S2, unofficial].

## Sources
[S2] 粒子ベースボリュームレンダリングのための粒子密度推定法, https://www.jstage.jst.go.jp/article/tvsj/28/11/28_11_69/_pdf, fetched 2026-10-30 (unofficial)
