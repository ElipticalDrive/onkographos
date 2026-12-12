# Ray Casting with Depth/Alpha Test for Empty Space Skipping

Also called: Empty Space Skipping via OpenGL Tests, Ray Casting using Alpha and Depth Tests, Texture Slab Volume Rendering with GPU-based Acceleration, Westermann & Sevenich Empty Space Skipping, Westermann & Sevenich Technique

## Overview
This method accelerates ray-based volume rendering by determining the entry and exit points of active volume regions along each pixel's ray using the graphics hardware's depth and alpha tests, thereby skipping sampling in empty space [S3, unofficial]. It differs from its parent, [Empty Space Skipping via Data Structures](5619-empty-space-skipping-via-data-structures.md), by constructing the acceleration structure (Slab Silhouette Maps) on the fly via two rendering passes rather than using a pre-built CPU-side data structure like an octree [S1, unofficial][S3, unofficial]. Unlike [Space Leaping](5863-space-leaping.md), which uses integer grid traversal, this technique operates on continuous ray segments defined by hardware occlusion culling [S3, unofficial].

## How it works
**Inputs:**
- Volumetric dataset $V$ with scalar values (density/opacity) [S3, unofficial].
- Camera parameters: Projection matrix $P$, Modelview matrix $M$, and View matrix $V$ (or combined Modelview-Projection $PM$) [S3, unofficial].
- Rendering resolution $(W, H)$ [G].

**Outputs:**
- Final color image $C(x,y)$ [G].

**Data Structures:**
1. **Volume Data:** 3D array of scalar values [S3, unofficial].
2. **Gradient Data:** 3D array of 3-component vectors (normals), computed via central differences [S3, unofficial].
3. **Texture Slabs:** 2D textures representing slices of the volume, grouped to reduce state changes [S1, unofficial].
4. **Depth Buffer:** Hardware buffer storing normalized device coordinates (NDC) depth values $[0, 1]$ [S3, unofficial].
5. **Slab Silhouette Maps (SSM):** Implicitly stored in the depth buffer during the setup passes, representing the near and far boundaries of the volume [S1, unofficial].

**Algorithm Steps:**

1. **Preprocessing (CPU):** Compute the gradient for each voxel in $V$ using central differences [S3, unofficial]. Perform illumination and shading calculations based on the model variables and store the result in main memory or a texture [S3, unofficial].
2. **Texture Preparation:** For each axis (X, Y, Z), create 2D textures for planes parallel to that axis [S3, unofficial]. Load these textures into GPU memory [S3, unofficial]. Create display lists for front-to-back and back-to-front rendering orders for each axis set [S3, unofficial].
3. **Determine Ray Segments (Two-Pass Setup):** The goal is to find the near point $P$ and far point $Q$ for each pixel where the ray intersects non-transparent volume [S3, unofficial].
   - **Pass 1 (Find Near Point):** Initialize the depth buffer to $1.0$ (maximum depth) [S3, unofficial]. Enable the Alpha Test with `GL_GREATER` and a reference value $> 0$ [S3, unofficial]. This discards fragments with zero opacity [S3, unofficial]. Set the depth write criterion to `GL_LESS` [S3, unofficial]. Render the volume slabs from front-to-back [S1, unofficial]. The depth buffer now stores the depth of the *closest* significant fragment for each pixel [S3, unofficial]. Let this be $Z_{\text{near}}^{\text{NDC}}$ [S3, unofficial].
   - **Pass 2 (Find Far Point):** Initialize the depth buffer to $0.0$ (minimum depth) [S3, unofficial]. Enable the Alpha Test with `GL_GREATER` and a reference value $> 0$ [S3, unofficial]. Set the depth write criterion to `GL_GREATER` [S3, unofficial]. Render the volume slabs from back-to-front [S3, unofficial]. The depth buffer now stores the depth of the *farthest* significant fragment for each pixel [S3, unofficial]. Let this be $Z_{\text{far}}^{\text{NDC}}$ [S3, unofficial].
   - **Coordinate Transformation:** Read $Z_{\text{near}}^{\text{NDC}}$ and $Z_{\text{far}}^{\text{NDC}}$ from the depth buffer for each pixel $(x_s, y_s)$ [S3, unofficial]. Convert these NDC coordinates to world coordinates [S3, unofficial]. For a pixel at screen coordinates $(x_s, y_s)$ with depth $z_s$, the world homogeneous coordinates $(x, y, z, w)$ are calculated as:
     $$
     \begin{bmatrix} x \\ y \\ z \\ w \end{bmatrix} = (PM)^{-1} V \begin{bmatrix} x_s \\ y_s \\ z_s \\ 1 \end{bmatrix}
     $$
     where $x_s, y_s$ are normalized screen coordinates and $z_s$ is the depth value from the buffer [S3, unofficial]. Let $P = (P_x, P_y, P_z)$ be the world coordinate of the near point [S3, unofficial]. Let $Q = (Q_x, Q_y, Q_z)$ be the world coordinate of the far point [S3, unofficial].
4. **Ray Casting and Compositing:** For each pixel, cast a ray from $P$ to $Q$ [S3, unofficial]. Sample the volume along the segment $PQ$ [S3, unofficial]. The parametric equation for a point $X(t)$ on the ray is:
   $$
   X(t) = P + (Q - P)t, \quad t \in [0, 1]
   $$
   The increment in $t$ is determined by the number of samples $n$ per ray: $\Delta t = 1/n$ [S3, unofficial]. Perform front-to-back compositing using the precomputed illumination data and the volume's opacity/absorption coefficients [S3, unofficial]. The rendering integral is reduced from the full volume extent $[x_A, x_B]$ to the active segment $[x_{A'}, x_{B'}]$ corresponding to $P$ and $Q$:
   $$
   L(x) = \int_{x_{A'}}^{x_{B'}} \left[ e^{-\int_{x_{A'}}^{x_0} \phi_t(x') dx'} \epsilon(x_0) dx_0 \right]
   $$
   where $\phi_t$ is the extinction coefficient and $\epsilon$ is the emitted color [S3, unofficial]. Write the final composited color to the framebuffer [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_volume(volume_data, camera_params, resolution):
    # 1. Preprocessing (CPU)
    # Compute gradients using central differences [S3, unofficial]
    gradients = compute_central_differences(volume_data)
    # Perform illumination and shading based on model variables, store in memory/texture [S3, unofficial]
    illuminated_volume = apply_lighting(volume_data, gradients)

    # 2. Texture Preparation
    # Create 2D textures for planes parallel to X, Y, Z axes [S3, unofficial]
    slabs = create_texture_slabs(illuminated_volume)

    # 3. Determine Ray Segments (Two-Pass Setup)
    # Pass 1: Find closest non-transparent fragment
    depth_buffer = [1.0] * (resolution[0] * resolution[1])
    alpha_test_ref = 0.001
    # Render slabs front-to-back, writing depth only if new depth < existing depth (GL_LESS)
    # and alpha > alpha_test_ref [S3, unofficial]
    render_slabs_front_to_back(slabs, depth_buffer, alpha_test_ref)
    near_depths = depth_buffer[:]

    # Pass 2: Find farthest non-transparent fragment
    depth_buffer = [0.0] * (resolution[0] * resolution[1])
    # Render slabs back-to-front, writing depth only if new depth > existing depth (GL_GREATER)
    # and alpha > alpha_test_ref [S3, unofficial]
    render_slabs_back_to_front(slabs, depth_buffer, alpha_test_ref)
    far_depths = depth_buffer[:]

    # 4. Ray Casting and Compositing
    final_image = [[0.0, 0.0, 0.0] for _ in range(resolution[1])]
    inv_pm = inverse(camera_params.projection * camera_params.modelview)
    inv_v = inverse(camera_params.view)

    for y in range(resolution[1]):
        for x in range(resolution[0]):
            idx = y * resolution[0] + x
            z_near_ndc = near_depths[idx]
            z_far_ndc = far_depths[idx]

            # Skip if no volume detected or invalid segment
            if z_near_ndc >= z_far_ndc:
                continue

            # Convert NDC to World Coordinates [S3, unofficial]
            # Assuming standard OpenGL NDC: x,y in [-1, 1], z in [0, 1]
            x_ndc = (2.0 * x / resolution[0]) - 1.0
            y_ndc = 1.0 - (2.0 * y / resolution[1]) # Flip Y for screen coords

            clip_near = [x_ndc, y_ndc, z_near_ndc, 1.0]
            clip_far = [x_ndc, y_ndc, z_far_ndc, 1.0]

            # Transform to World Space [S3, unofficial]
            world_near = transform(inv_pm, transform(inv_v, clip_near))
            world_far = transform(inv_pm, transform(inv_v, clip_far))

            P = [world_near[i] / world_near[3] for i in range(3)]
            Q = [world_far[i] / world_far[3] for i in range(3)]

            # Ray Marching [S3, unofficial]
            ray_dir = [Q[i] - P[i] for i in range(3)]
            ray_len = math.sqrt(sum(d*d for d in ray_dir))
            if ray_len < 1e-6:
                continue

            num_samples = 64 # Example constant [G]
            step = [ray_dir[i] / num_samples for i in range(3)]

            alpha_accum = 0.0
            color_accum = [0.0, 0.0, 0.0]
            current_pos = P[:]

            for i in range(num_samples):
                val = sample_volume(current_pos)
                alpha = val.opacity
                color = val.color

                contribution = (1.0 - alpha_accum) * alpha
                color_accum = [color_accum[j] + color[j] * contribution for j in range(3)]
                alpha_accum += contribution

                if alpha_accum >= 1.0:
                    break

                current_pos = [current_pos[j] + step[j] for j in range(3)]

            final_image[y][x] = color_accum

    return final_image

# Helper functions defined for self-containment
def compute_central_differences(volume):
    # Standard central difference gradient computation [G]
    pass

def apply_lighting(volume, gradients):
    # Illumination based on model variables [S3, unofficial]
    pass

def create_texture_slabs(volume):
    # Group slices into 2D textures per axis [S1, unofficial]
    pass

def render_slabs_front_to_back(slabs, depth_buf, alpha_ref):
    # Simulates GPU rasterization for Pass 1 [S3, unofficial]
    pass

def render_slabs_back_to_front(slabs, depth_buf, alpha_ref):
    # Simulates GPU rasterization for Pass 2 [S3, unofficial]
    pass

def inverse(mat):
    # Standard matrix inversion [G]
    pass

def transform(mat, vec):
    # Standard matrix-vector multiplication [G]
    pass

def sample_volume(pos):
    # Trilinear interpolation of volume data at pos [G]
    pass
```

## Subtopics

### [Polygon Assisted Ray Casting](2930-polygon-assisted-ray-casting.md)
Uses a polyhedral envelope and Z-buffering to skip rays, constructing an external geometric boundary rather than relying on internal alpha tests.

### [Impostor Depth Optimization](4434-impostor-depth-optimization.md)
Renders primitives as camera-facing quads and uses depth testing to skip shading for occluded primitives, differing by using discrete proxy images instead of continuous volume slabs.

## Operating characteristics
- **Time Complexity:** The setup phase (two passes) is $O(W \times H)$ [G]. The ray casting phase is proportional to the number of active samples, which is significantly reduced compared to naive ray casting [S3, unofficial].
- **Memory Complexity:** Requires storage for the volume data, gradients, and texture slabs [S1, unofficial]. The depth buffer requires $O(W \times H)$ memory [G].
- **Performance:** Reported to be 3 to 4 times faster than naive ray casting that samples the entire ray extension [S3, unofficial]. In specific tests, it reduced ray casting time to almost a quarter of the naive implementation [S3, unofficial].
- **Strengths:** No CPU-side preprocessing for the acceleration structure [S1, unofficial]. Utilizes hardware z-occlusion culling [S1, unofficial]. Simple implementation using standard OpenGL features [S3, unofficial].
- **Limitations:** Illumination is static (calculated once on CPU) [S3, unofficial]. Effectiveness degrades with high data dispersion (internal empty space is not skipped, only external) [S3, unofficial]. Coordinate system mismatches between NDC and volume space must be handled carefully [S3, unofficial].

## Background
The method was introduced by Westermann and Sevenich in [WS01] as an efficient technique for accelerating direct volume rendering on programmable graphics hardware [S3, unofficial]. It leverages the OpenGL pipeline's alpha and depth tests to perform empty space skipping without CPU-side preprocessing [S1, unofficial]. It is distinct from the Engel, Kraus & Ertl method, which performs illumination on the GPU, whereas Westermann & Sevenich calculates it on the CPU in the initial phase [S3, unofficial].

## Sources
[S1] Acceleration of direct volume rendering with texture slabs on programmable graphics hardware, https://core.ac.uk/works/315972218, fetched 2026-10-26 (unofficial)
[S2] Volume ray casting techniques and applications using general purpose computations on graphics processing units, https://repository.rit.edu/cgi/viewcontent.cgi?article=6466&context=theses, fetched 2026-10-28 (unofficial)
[S3] Texture Mapping Based Volume Rendering, https://www.ciroduran.com/files/Tesis.pdf, fetched 2026-10-29 (unofficial)
