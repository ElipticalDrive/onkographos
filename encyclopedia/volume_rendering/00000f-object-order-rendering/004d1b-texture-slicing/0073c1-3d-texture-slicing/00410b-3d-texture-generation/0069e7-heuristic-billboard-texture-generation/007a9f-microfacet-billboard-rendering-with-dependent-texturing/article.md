# Microfacet Billboard Rendering with Dependent Texturing

Also called: Billboard Texturing, Hardware Accelerated Rendering

## Overview
Microfacet Billboard Rendering with Dependent Texturing is a hardware-accelerated method for video-based rendering that uses textured billboards to preserve details from source images, relying on a coarse voxel model of the visual hull as scene geometry [S1]. It solves the problem of rendering high-quality views of a scene from arbitrary viewpoints in real-time using synchronized video streams from a small number of calibrated cameras [S1]. It sets itself apart from its sibling [Heuristic Billboard Texture Generation](20494-heuristic-billboard-texture-generation.md) by explicitly using dependent texturing to map 3D voxel positions to 2D camera images during the rendering pass, rather than pre-computing view-dependent textures via transparency heuristics [S1].

## How it works
The method renders a voxelized volume by projecting each voxel onto the two nearest camera images and blending them [S1]. It relies on a preprocessing step to build lookup tables for camera projections and a two-pass rendering loop per frame [S1].

### Inputs and Outputs
*   **Inputs:**
    *   $N$ calibrated camera images $I_i$ (where $i \in \{1, \dots, N\}$) [S1].
    *   A coarse voxel volume discretizing the visual hull, defined within the unit cube $[0, 1]^3$ [S1].
    *   Camera projection matrices (implicit in the precomputed mappings) [S1].
*   **Outputs:**
    *   A rendered 2D image from an arbitrary viewpoint [S1].

### Data Structures
*   **3D Projection Textures ($T_i^{\Pi}$):** For each camera $i$, a 3D texture of size $s \times s \times s$ [S1].
    *   **Layout:** At grid location $P$ (center of a voxel), the texture stores the homogeneous 2D texture coordinate $\Pi_i(P)$ in the **Red** and **Alpha** channels [S1].
    *   **Parameter:** $s$ is the resolution of the 3D texture grid. The unit cube is divided into $s^3$ smaller cubes [S1].
*   **Camera Image Textures ($T_i^I$):** For each camera $i$, a 2D texture loaded from image $I_i$ [S1].
    *   **Alpha Channel:**
        *   $1.0$ for silhouette pixels (pixels belonging to the visual hull) [S1].
        *   $0.0$ for non-silhouette pixels (full transparency) [S1].
        *   $0.5$ for boundary pixels (to smooth blending between camera selections) [S1].
*   **Billboard Geometry:** A single rectangle parallel to the current image plane, centered on voxel center $V$ [S1].
    *   **Size:** $\sqrt{3}d \times \sqrt{3}d$, where $d$ is the voxel diameter [S1]. This size ensures the billboard covers the voxel's projection in the worst case [S1].
    *   **Texture Coordinates:** Set equal to the vertex positions [S1].

### Numbered Steps

1.  **Preprocessing (One-time):**
    *   Divide the unit cube $[0, 1]^3$ into an $s \times s \times s$ grid [S1].
    *   For each camera $i$ and each cube center $P$:
        *   Compute the projection $\Pi_i(P)$ of $P$ into camera $i$'s image plane [S1].
        *   Encode the resulting homogeneous 2D texture coordinate into the Red and Alpha channels of $T_i^{\Pi}$ at location $P$ [S1].

2.  **Frame Setup (Per Frame):**
    *   Load current camera images $I_i$ as 2D textures $T_i^I$ onto the graphics card [S1].
    *   Set the alpha channel of $T_i^I$ according to the silhouette rules defined above [S1].
    *   *Optimization:* To minimize texture image changes, paste multiple source image textures vertically into one large single texture, translating the $v$ coordinate depending on the current camera. Do the same for mapping textures $T_i^{\Pi}$ [S1].

3.  **Rendering Pass 1 (First Camera Contribution):**
    *   Select the first contributing camera $j$ for the current voxel based on viewing direction [S1].
    *   Configure Texture Unit 1:
        *   `SHADER_OPERATION` = `TEXTURE_3D`
        *   `TEXTURE_ENV_MODE` = `NONE`
        *   Sample $T_j^{\Pi}$ to generate texture coordinates [S1].
    *   Configure Texture Unit 2:
        *   `SHADER_OPERATION` = `DEPENDENT_AR___TEXTURE_2D_NV`
        *   `TEXTURE_ENV_MODE` = `COMBINE`
        *   `COMBINE_RGB` = `REPLACE`, `SOURCE0_RGB` = `TEXTURE`, `OPERAND0_RGB` = `SRC_COLOR`
        *   `COMBINE_ALPHA` = `REPLACE`, `SOURCE0_ALPHA` = `PREVIOUS`, `OPERAND0_ALPHA` = `SRC_ALPHA`, `SOURCE1_ALPHA` = `TEXTURE`, `OPERAND1_ALPHA` = `SRC_ALPHA`
        *   Sample $T_j^I$ using coordinates from Unit 1 [S1].
    *   Set Blending:
        *   `BlendEquation` = `FUNC_ADD`
        *   `BlendFunc` = `SRC_ALPHA, ONE_MINUS_SRC_ALPHA`
    *   Set Primary Color Alpha to $1.0$ [S1].
    *   Render the billboard back-to-front [S1].

4.  **Rendering Pass 2 (Second Camera Contribution):**
    *   Select the second contributing camera $k$ [S1].
    *   Configure Texture Unit 1 and 2 similarly to Pass 1, but sampling $T_k^{\Pi}$ and $T_k^I$ [S1].
    *   Calculate blending weight $\omega_k$:
        $$ \omega_{j,k} := 1 - \frac{\alpha_{j,k}}{\alpha_j + \alpha_k} $$
        Where $\alpha_j$ and $\alpha_k$ are the alpha values of the selected pixels in images $j$ and $k$, and $\alpha_{j,k}$ is a transition term [S1].
    *   Store $\omega_k$ in the Alpha channel of the current color [S1].
    *   Render the billboard again. The blending weight modulates the output of Texture Unit 2 [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess(cameras, s):
    """Precompute 3D projection textures for all cameras."""
    projection_textures = {}
    for i, camera in enumerate(cameras):
        # Initialize s x s x s texture storage
        T_pi = [[[[0.0, 0.0, 0.0, 0.0] for _ in range(s)] for _ in range(s)] for _ in range(s)]
        for x in range(s):
            for y in range(s):
                for z in range(s):
                    # P is center of voxel in unit cube
                    P = ((x + 0.5) / s, (y + 0.5) / s, (z + 0.5) / s)
                    # Compute homogeneous 2D texture coordinate
                    uv = camera.project_homogeneous(P)
                    # Store in Red and Alpha channels
                    T_pi[x][y][z] = [uv.x, uv.y, 0.0, 1.0]
        projection_textures[i] = T_pi
    return projection_textures

def render_frame(cameras, projection_textures, voxel_volume, s, viewpoint):
    """Render a single frame using dependent texturing and blending."""
    # Load camera images into 2D textures with alpha masking
    image_textures = {}
    for i, camera in enumerate(cameras):
        T_i = camera.current_image.copy()
        for pixel in T_i:
            if pixel.is_silhouette_boundary:
                pixel.alpha = 0.5
            elif pixel.is_silhouette:
                pixel.alpha = 1.0
            else:
                pixel.alpha = 0.0
        image_textures[i] = T_i

    # Setup blending state
    blend_equation = "FUNC_ADD"
    blend_func = ("SRC_ALPHA", "ONE_MINUS_SRC_ALPHA")

    # Sort voxels back-to-front relative to viewpoint
    sorted_voxels = sorted(voxel_volume, key=lambda v: dot(v.center - viewpoint.position, viewpoint.direction))

    for voxel in sorted_voxels:
        V = voxel.center
        d = voxel.diameter
        # Billboard geometry: size sqrt(3)*d, parallel to image plane
        billboard_vertices = create_billboard(center=V, size=sqrt(3)*d, parallel_to=viewpoint.image_plane)

        # Select two nearest cameras j and k
        j, k = select_two_nearest_cameras(cameras, V, viewpoint)

        # Pass 1: Camera j
        # Texture Unit 1 samples T_j^Pi to generate coordinates
        uv_j = projection_textures[j][int(V[0]*s)][int(V[1]*s)][int(V[2]*s)]
        # Texture Unit 2 samples T_j^I using coordinates from Unit 1
        color_j = image_textures[j].sample(uv_j.x, uv_j.y)
        # Primary color alpha set to 1.0
        render_state.color = (1.0, 1.0, 1.0, 1.0)
        draw_billboard(billboard_vertices)

        # Pass 2: Camera k
        # Sample projection and image textures for camera k
        uv_k = projection_textures[k][int(V[0]*s)][int(V[1]*s)][int(V[2]*s)]
        color_k = image_textures[k].sample(uv_k.x, uv_k.y)
        alpha_j = image_textures[j].sample_alpha(uv_j.x, uv_j.y)
        alpha_k = image_textures[k].sample_alpha(uv_k.x, uv_k.y)
        
        # Calculate blending weight omega_k
        # Note: alpha_jk definition is not provided in the sources [S1]
        alpha_jk = 0.5  # Placeholder for undefined transition term
        if alpha_j + alpha_k > 0:
            omega_k = 1.0 - (alpha_jk / (alpha_j + alpha_k))
        else:
            omega_k = 0.0
            
        # Store omega_k in the Alpha channel of the current color
        render_state.color = (1.0, 1.0, 1.0, omega_k)
        draw_billboard(billboard_vertices)
```

### Edge Cases and Pitfalls
*   **Precision Limitation:** Image coordinates are converted into 8-bit values, limiting the discretized range of $\Pi_i$ to $256 \times 256$ distinct points [S1]. Higher image resolution helps mitigate this due to bilinear interpolation on the graphics card [S1].
*   **Texture Cache Optimization:** To minimize texture image changes, paste multiple source image textures vertically into one large single texture, translating the $v$ coordinate depending on the current camera. Do the same for mapping textures [S1].
*   **Blending Order:** Voxels must be drawn in back-to-front order to correctly blend them one upon the other [S1].
*   **Smooth Transitions:** The blending is not perfectly smooth everywhere because it only considers two cameras, ignoring the complex boundary lines between all possible camera selections [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Renders a $64 \times 64 \times 64$ voxel volume at 30 fps on a 1.8GHz Pentium IV Xeon with a GeForce 4 Ti 4600 graphics card [S1].
*   **Scaling:** Data transfer from memory to the graphics card is limited to six very efficient texture loads per frame, one for each camera image [S1]. This amounts to 1.8MB of raw data in the case of 320 x 240 RGBA source images [S1].
*   **Strengths:** Preserves details from source images; real-time performance on off-the-shelf hardware; minimal geometry data transfer [S1].
*   **Limitations:** Requires a coarse voxel model; blending is not perfectly smooth at camera boundaries; performance bottleneck can be hard drive retrieval speed if compression is not used [S1].
*   **When to use:** Real-time free-viewpoint video rendering with a small number of calibrated cameras and a coarse geometry approximation [S1].
*   **When not to use:** When dependent texturing hardware is not available, as performance decreases slightly if the mapping is computed on the CPU or a vertex program [S1].

## Background
The method was presented by Bastian Goldlücke and Marcus Magnor from the Max-Planck-Institut für Informatik [S1]. It is designed for free-viewpoint video rendering, aiming to reconstruct high-quality views from synchronized video streams [S1]. The approach leverages the multi-texturing and blending capabilities of graphics cards available in the early 2000s, specifically utilizing NVIDIA's `NV_texture_shader` extension [S1].

## Sources
[S1] Real-time Microfacet Billboarding for Free-viewpoint Video Rendering, https://publications.lightfield-analysis.net/GM03_RMB.pdf, fetched 2026-10-30
