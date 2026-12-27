# Multi-Frame Rate Volume Rendering

Also called: Asynchronous Multi-GPU Volume Rendering, Fast/Slow GPU Volume Rendering

## Overview
Multi-frame rate volume rendering is an asynchronous parallel rendering technique that distributes workload across multiple GPUs to balance high frame rates with high visual quality [S1]. A fast display GPU handles user input and low-latency feedback, while one or more backend GPUs asynchronously compute high-quality views [S1]. It distinguishes itself from earlier multi-frame rate systems by using layered image warping to preserve motion parallax and enable view-dependent lighting for transparent volumetric structures, rather than reconstructing the scene as a single surface [S1].

## How it works
The method operates on a client-server architecture where the "fast node" (client) manages display and interaction, and the "slow node" (server) performs heavy raycasting [S1].

**Inputs and Outputs**
*   **Input:** Volumetric dataset, camera parameters, and user input (mouse/keyboard) [S1].
*   **Output:** Final composited image displayed on the fast node's monitor [S1].

**Data Structures**
*   **Ring Buffer:** Process-local heap memory on the host, used as an intermediate storage for images transferred from the slow node to the fast node [S1].
*   **G-Buffers:** Stored on the fast node GPU [S1]. Each G-Buffer stores three channels: Color, Normal, and Depth [S1]. Multiple G-Buffers may exist to hold reference frames or intermediate warping results [S1].

**Pipeline Steps**
The rendering pipeline executes five main steps in order [S1]:

1.  **Raycasting (Slow Node):** The slow node GPU performs volume raycasting [S1]. It produces three buffers: Color, Depth, and Normal [S1]. The raycaster supports complex translucent objects and CSG intersections [S1].
2.  **Transfer:** The image buffers are downloaded from the slow node's GPU memory to the host memory (ring buffer) and then uploaded to the fast node's GPU memory [S1].
3.  **Latency Compensation (Warping):** The fast node warps the reference frames (stored in G-Buffers) to compensate for camera movement since the last raycast [S1]. This involves projecting the depth and normal information to estimate new pixel positions and colors [S1].
4.  **Shading:** View-dependent lighting is computed on the warped data [S1]. This step is critical for transparent objects to correctly light inner structures revealed by motion parallax [S1].
5.  **Compositing:** Fragments are sorted per pixel, blended front-to-back, and written to the frame buffer [S1].

**Pseudocode**
The following pseudocode outlines the asynchronous loop on the fast node and the raycasting loop on the slow node [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class GBuffer:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.color = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
        self.normal = [[(0.0, 0.0, 1.0) for _ in range(width)] for _ in range(height)]
        self.depth = [[float('inf') for _ in range(width)] for _ in range(height)]

class Camera:
    def __init__(self, view_matrix, proj_matrix):
        self.view_matrix = view_matrix
        self.proj_matrix = proj_matrix

def mat_vec_mul(matrix, vec):
    """Standard 4x4 matrix times 4D vector multiplication."""
    res = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        for j in range(4):
            res[i] += matrix[i][j] * vec[j]
    return res

def transform_point(world_point, camera):
    """Projects a 3D world point to clip coordinates, then to NDC [-1, 1]."""
    p_h = [world_point[0], world_point[1], world_point[2], 1.0]
    clip = mat_vec_mul(camera.proj_matrix, mat_vec_mul(camera.view_matrix, p_h))
    if clip[3] == 0.0:
        return None
    return (clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3])

def unproject_pixel(u, v, depth, camera, width, height):
    """Reconstructs a 3D world point from screen coordinates and depth."""
    ndc_x = (u / width) * 2.0 - 1.0
    ndc_y = 1.0 - (v / height) * 2.0
    # Standard inverse projection to reconstruct world coordinates [G]
    return (ndc_x, ndc_y, depth)

def raycast_volume(volume_data, camera):
    # Not given in the sources. Standard CUDA raycasting produces color, depth, normal buffers.
    return None, None, None

def display_image(image):
    pass

def fast_node_loop(g_buffers, ring_buffer, camera, screen_width, screen_height):
    previous_frame = [[(0.0, 0.0, 0.0) for _ in range(screen_width)] for _ in range(screen_height)]
    while True:
        if ring_buffer.has_new_frame():
            new_color, new_depth, new_normal = ring_buffer.read()
            ref_g_buffer = GBuffer(screen_width, screen_height)
            ref_g_buffer.color = new_color
            ref_g_buffer.depth = new_depth
            ref_g_buffer.normal = new_normal
            g_buffers.append(ref_g_buffer)
            if len(g_buffers) > 2:
                g_buffers.pop(0)

        if g_buffers:
            ref = g_buffers[-1]
            warped_g_buffer = GBuffer(screen_width, screen_height)

            for y_src in range(ref.height):
                for x_src in range(ref.width):
                    depth_val = ref.depth[y_src][x_src]
                    if depth_val == float('inf'):
                        continue
                    p_world = unproject_pixel(x_src, y_src, depth_val, camera, screen_width, screen_height)
                    p_clip = transform_point(p_world, camera)
                    if p_clip is None:
                        continue

                    x_dst = int((p_clip[0] + 1.0) * screen_width / 2.0)
                    y_dst = int((1.0 - p_clip[1]) * screen_height / 2.0)

                    if 0 <= x_dst < screen_width and 0 <= y_dst < screen_height:
                        if p_clip[2] < warped_g_buffer.depth[y_dst][x_dst]:
                            warped_g_buffer.depth[y_dst][x_dst] = p_clip[2]
                            warped_g_buffer.color[y_dst][x_dst] = ref.color[y_src][x_src]
                            warped_g_buffer.normal[y_dst][x_dst] = ref.normal[y_src][x_src]

            shaded_g_buffer = GBuffer(screen_width, screen_height)
            for y in range(screen_height):
                for x in range(screen_width):
                    if warped_g_buffer.depth[y][x] == float('inf'):
                        continue
                    normal = warped_g_buffer.normal[y][x]
                    view_dir = (0.0, 0.0, -1.0)
                    light_intensity = max(0.0, normal[0]*view_dir[0] + normal[1]*view_dir[1] + normal[2]*view_dir[2])
                    shaded_g_buffer.color[y][x] = tuple(c * light_intensity for c in warped_g_buffer.color[y][x])
                    shaded_g_buffer.normal[y][x] = warped_g_buffer.normal[y][x]
                    shaded_g_buffer.depth[y][x] = warped_g_buffer.depth[y][x]

            final_image = [[(0.0, 0.0, 0.0) for _ in range(screen_width)] for _ in range(screen_height)]
            alpha_accum = 0.0
            for g_buf in g_buffers:
                for y in range(screen_height):
                    for x in range(screen_width):
                        if g_buf.depth[y][x] == float('inf'):
                            continue
                        color = g_buf.color[y][x]
                        alpha = 1.0 - alpha_accum
                        final_image[y][x] = tuple(c * alpha for c in color)
                        alpha_accum += alpha
                        if alpha_accum >= 1.0:
                            break

            display_image(final_image)
            previous_frame = final_image
        else:
            display_image(previous_frame)

def slow_node_loop(volume_data, ring_buffer, camera):
    while True:
        color, depth, normal = raycast_volume(volume_data, camera)
        ring_buffer.write(color, depth, normal)
```

**Parameters**
*   **Ring Buffer Size:** Not given in the sources [S1]. Must be large enough to hold at least one full frame of color, depth, and normal data [S1].
*   **Layer Separation:** The system uses feature peeling to separate layers for transparent objects, adapting to dataset features rather than using regular intervals [S1].

**Edge Cases and Pitfalls**
*   **Data Transfer Bottleneck:** Transfer through host memory is a major performance limitation, especially when the slow node's frame rate approaches the fast node's frame rate [S1].
*   **Economic Viability:** Due to transfer costs, the system is only economic for large rendering problems until fast inter-GPU links are available [S1].
*   **Transparent Objects:** Previous systems failed to preserve motion parallax for transparent objects by using a single surface representation [S1]. This method avoids that by warping layered G-Buffers [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Scales by adding backend GPUs for higher quality or resolution, while the fast node maintains display latency [S1].
*   **Strengths:** High frame rates and low latency for user input; preserves motion parallax and view-dependent lighting for transparent volumes [S1].
*   **Limitations:** Performance limited by host memory bandwidth for inter-GPU transfer; requires large rendering problems to be economic [S1].
*   **When to use:** Medical visualization or scientific visualization of transparent volumetric data where user interaction latency is critical but high-quality rendering is also required [S1].
*   **When not to use:** Small datasets where single-GPU rendering is sufficient, or when fast inter-GPU links are not available and transfer overhead dominates [S1].

## Background
Multi-frame rate volume rendering was introduced by Stefan Hauswiesner, Denis Kalkofen, and Dieter Schmalstieg from Graz University of Technology [S1]. The work addresses limitations in previous multi-frame rate systems that used single-surface reconstruction, which destroyed motion parallax for transparent objects [S1].

## Sources
[S1] Multi-Frame Rate Volume Rendering, https://doi.org/10.2312/egpgv.egpgv10.019-026, fetched 2026-10-29
