# Two-Pass Ray Entry/Exit Determination

Also called: Krüger and Westermann approach, Two-Pass Rasterization Intersection, Ray/Box Intersection with Rasterization, Two-Pass Raycasting with Back-Face Depth Buffering, Ray Setup Pass, Object-order ray setup, Rasterize bounding box, Ray casting setup rendering, Rasterization-based intersection, Rasterized Bounding Box Ray Setup, Back/Front face culling intersection

## Overview
This method determines the 3D entry and exit points of view rays intersecting a volume’s bounding box by rasterizing the box geometry to textures, thereby avoiding procedural intersection calculations in the fragment shader [S1, S4]. It sets apart from analytical ray-box intersection tests by leveraging the GPU's parallel rasterization pipeline to generate ray setup data (origins and directions) as a byproduct of rendering a simple color cube [S4]. Unlike the parent method which uses geometry shaders to output hit positions, this approach relies on standard vertex/fragment pipelines with face culling to separate front and back intersections [S2, S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A unit cube (or scaled bounding box) representing the volume boundaries; the concatenated World-View-Projection matrix ($M_{WVP}$); and the camera position in world space ($P_{cam}$) [S2, unofficial][S4].
*   **Outputs:** Two 2D textures (resolution $W \times H$) storing the 3D texture coordinates of the ray entry point and the ray exit point for every pixel [S4][S6, unofficial]. From these, the ray direction is derived [S3, unofficial].

**Data Structures:**
1.  **Bounding Box Geometry:** A cube with 8 vertices. In model space, vertices are typically in the range $[-0.5, 0.5]^3$ [S3, unofficial]. Each vertex is assigned a color equal to its 3D texture coordinate (e.g., vertex at $(0,0,0)$ has color $(0,0,0)$, vertex at $(1,1,1)$ has color $(1,1,1)$) [S6, unofficial].
2.  **Ray Setup Textures:** Two 2D textures matching the screen resolution to store the 3D coordinates [S6, unofficial].
3.  **Constant Buffer:** Contains the $M_{WVP}$ matrix passed to the vertex shader [S3, unofficial].

**Numbered Steps:**
1.  **Prepare Geometry:** Create a cube mesh. Assign vertex colors corresponding to the volume's texture coordinate space in $[0,1]^3$ (e.g., black for $(0,0,0)$, red for $(1,0,0)$, green for $(0,1,0)$, blue for $(0,0,1)$) [S6, unofficial].
2.  **Pass 1: Determine Exit Point (Back Faces):** Enable face culling to cull front faces (`GL_FRONT` or equivalent) [S6, unofficial]. Render the cube to the "Exit Point" texture. The fragment shader outputs the interpolated vertex color (which represents the 3D texture coordinate of the intersection) as RGB, with alpha set to 1.0 [S3, S6, unofficial]. The depth buffer retains the farthest intersection (the exit point) for each ray [S6, unofficial].
3.  **Pass 2: Determine Entry Point (Front Faces):** Disable face culling or enable culling to cull back faces (`GL_BACK`) [S6, unofficial]. Render the cube to the "Entry Point" texture. The fragment shader outputs the interpolated vertex color (entry point texture coordinate) as RGB [S3, S6, unofficial]. In some implementations, Pass 2 reads the Exit Point texture from Pass 1 at the fragment's position to retrieve the exit coordinates [S6, unofficial].
4.  **Compute Ray Direction:** For each pixel, retrieve the entry point texture coordinate $T_{entry}$ and exit point texture coordinate $T_{exit}$ from the setup textures. The ray direction in texture space is $D = T_{exit} - T_{entry}$ [S4][S6, unofficial].
5.  **Main Raycasting Pass:** Use the entry point and direction to traverse the volume and accumulate color and opacity along the ray using the volume rendering equation [S4].

**Formulas:**
*   **Vertex Shader Transformation:**
    $$Pos_{clip} = M_{WVP} \times Pos_{model}$$
    Where $Pos_{model}$ is the vertex position in model space [S3, unofficial].
*   **Texture Coordinate Mapping (if model space is $[-0.5, 0.5]$):**
    $$T_{xyz} = Pos_{model}.xyz + (0.5, 0.5, 0.5)$$
    This shifts coordinates to $[0.0, 1.0]$ [S3, unofficial].
*   **Ray Direction:**
    $$D = P_{exit} - P_{entry}$$
    Where $P_{exit}$ and $P_{entry}$ are the 3D texture coordinates retrieved from the setup textures [S4].
*   **Volume Rendering Equation (Discrete):**
    $$C \approx \sum_{i=0}^{n-1} \left( (1 - \alpha_i) \sum_{j=0}^{i-1} (1 - \alpha_j) \alpha_i c_i \right)$$
    Where $\alpha_i$ is opacity, $c_i$ is color, and $n$ is the number of samples [S4].

**Parameters:**
*   **Matrix $M_{WVP}$:** Concatenated World-View-Projection matrix. Must be updated every frame to reflect camera movement [S3, unofficial].
*   **Culling Mode:** `GL_FRONT` for exit point pass, `GL_BACK` or disabled for entry point pass [S6, unofficial].

**Edge Cases and Pitfalls:**
*   **Depth Buffer:** The method relies on the depth buffer to resolve front/back intersections [S6, unofficial].
*   **Orthographic vs. Perspective:** The two-pass method works for both projection types independently [S2, S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_texture(width, height, format="RGB32F"):
    return [[None for _ in range(height)] for _ in range(width)]

def bind_fbo(texture):
    pass

def clear_depth_buffer():
    pass

def enable_culling():
    pass

def set_cull_face(face):
    pass

def draw_cube_with_vertex_colors(m_wvp):
    pass

def read_fbo():
    pass

def sample_texture(tex, x, y):
    return tex[x][y]

def setup_ray_entry_exit(screen_width, screen_height, m_wvp):
    exit_texture = create_texture(screen_width, screen_height)
    bind_fbo(exit_texture)
    clear_depth_buffer()
    enable_culling()
    set_cull_face("GL_FRONT")
    draw_cube_with_vertex_colors(m_wvp)
    exit_tex = read_fbo()

    entry_texture = create_texture(screen_width, screen_height)
    bind_fbo(entry_texture)
    clear_depth_buffer()
    enable_culling()
    set_cull_face("GL_BACK")
    draw_cube_with_vertex_colors(m_wvp)
    entry_tex = read_fbo()

    return entry_tex, exit_tex

def compute_ray_direction(entry_tex, exit_tex, x, y):
    t_entry = sample_texture(entry_tex, x, y)
    t_exit = sample_texture(exit_tex, x, y)
    return [t_exit[i] - t_entry[i] for i in range(3)]
```

## Operating characteristics
*   **Time Complexity:** $O(W \times H)$ for the setup passes (rasterizing a constant-size cube) plus $O(W \times H \times N)$ for the main raycasting pass, where $N$ is the number of samples per ray [S4].
*   **Measured Performance:** The rasterization setup is extremely fast, leveraging the GPU's fixed-function rasterizer and avoiding the overhead of branch-heavy procedural intersection tests in the fragment shader [S2, unofficial][S4].
*   **Strengths:**
    *   Efficient use of parallel rasterization hardware [S4].
    *   Independent of projection type (orthographic or perspective) [S2, S5, unofficial].
    *   Avoids procedural intersection calculations in the fragment shader [S1, S4].
*   **Limitations:**
    *   Requires two additional render passes and FBO binds [S6, unofficial].
    *   Only works for convex, box-like volumes [S4].
*   **When to use:** When the volume is axis-aligned or can be tightly bounded by a box, and when procedural intersection is too slow or complex. Ideal for real-time raycasting on GPUs with limited shader complexity [S1, S4].
*   **When not to use:** For non-convex volumes, or when memory bandwidth is extremely constrained and FBO binds are costly. Also less suitable if the volume is not box-shaped [S4].

## Background
The method was introduced by Krüger and Westermann in 2003 as an efficient way to perform volume raycasting on GPUs by leveraging rasterization [S2, S5, unofficial]. It was developed as an alternative to procedural ray-box intersection, which placed a heavy load on fragment shaders [S2, S5, unofficial]. The technique has been widely adopted in GPU-based volume rendering pipelines, particularly in early implementations of real-time raycasting [S1, S4].

## Sources
[S1] Different Ray-Casting Algorithm Implementations for Volume Rendering, https://doi.org/10.35940/ijitee.g1011.0597s20, fetched 2026-10-24
[S2] GPU-Based Volume Ray-Casting with Advanced Illumination, https://doi.org/10.2312/egt.20091069, fetched 2026-10-26 (unofficial)
[S3] BernhardKidalka/D3DVolumeRaycaster, https://github.com/BernhardKidalka/D3DVolumeRaycaster, fetched 2026-10-26 (unofficial)
[S4] (PDF) A Comparison between GPU-based Volume Ray Casting ..., https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
[S5] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
[S6] CISC/CMPE 454, GPU Volume Rendering, https://watkins.cs.queensu.ca/~jstewart/454/notes/44/44-gpu-volume-rendering.html, fetched 2026-10-30 (unofficial)
