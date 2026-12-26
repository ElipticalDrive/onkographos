# Resolution and Frame Splitting

Also called: Performance Optimization: Resolution and Frame Splitting

## Overview
Resolution and Frame Splitting is an image-order volume rendering acceleration technique that reduces computational load by lowering spatial resolution or distributing rendering work across multiple frames [S1, unofficial]. It addresses high ray-marching costs in real-time volume rendering for large-scale effects like volumetric clouds [S1, unofficial].

## How it works
**Inputs:** Scene Color Render Target, camera parameters, and hardware capability tier (High/Mid/Low) [S1, unofficial].
**Outputs:** Final rendered image with volumetric effects composited into the Scene Color Render Target [S1, unofficial].

**Data Structures:**
*   **Resolution Buffer:** A render target with dimensions $W' \times H'$, where $W' \le W$ and $H' \le H$ [G].
*   **Frame History Buffer:** Stores previous frame's volumetric contribution for temporal accumulation [G].

**Steps:**
1.  **Hardware Tier Detection:** Determine if the target platform is High-end or Mid/Low-end [S1, unofficial].
2.  **Resolution Selection:** If High-end, set resolution to $1/2 \times 1/2$ of the original screen resolution ($W' = W/2, H' = H/2$) [S1, unofficial]. If Mid/Low-end, enable Frame Splitting, which distributes rendering work across frames and assumes clouds do not intersect other objects to simplify depth handling [S1, unofficial].
3.  **Ray Marching:** Perform volume integration at the selected resolution [S1, unofficial].
4.  **Temporal Filtering:** Apply blue noise dither to mitigate slice artifacts from insufficient samples, then apply temporal filtering to reduce noise and stabilize the image [S1, unofficial].
5.  **Upsampling:** Upsample the filtered volumetric buffer back to the original screen resolution ($W \times H$) [S1, unofficial].
6.  **Compositing:** Blend the upsampled volumetric result into the Scene Color Render Target [S1, unofficial].

**Formulas:** Not given in the sources.
**Parameters:** Resolution scale $0.5$ for High-end [S1, unofficial]. Splitting factor and temporal filter weights are not given in the sources.
**Edge Cases:** Cloud-object intersection is assumed absent for simplified frame splitting [S1, unofficial]. Rapid camera movement or fast cloud motion can cause ghosting artifacts if the temporal history is not properly aligned [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume_clouds(scene_color_rt, camera, hardware_tier):
    # 1. Determine resolution scale based on hardware tier [S1, unofficial]
    scale = 0.5 if hardware_tier == "High" else 1.0
    w_out = int(scene_color_rt.width * scale)
    h_out = int(scene_color_rt.height * scale)

    # 2. Initialize buffers
    vol_buffer = [[[0.0, 0.0, 0.0] for _ in range(w_out)] for _ in range(h_out)]
    history_buffer = [[[0.0, 0.0, 0.0] for _ in range(w_out)] for _ in range(h_out)]
    temporal_weight = 0.5  # [G] Standard temporal accumulation weight

    # 3. Ray march volumetric clouds at selected resolution [S1, unofficial]
    for y in range(h_out):
        for x in range(w_out):
            # Frame splitting for Mid/Low-end: alternate rendering subsets [S1, unofficial]
            if hardware_tier == "Mid/Low" and (x + get_frame_index()) % 2 != 0:
                continue
            ray = camera.generate_ray(x, y, w_out, h_out)
            vol_buffer[y][x] = ray_march(ray)

    # 4. Temporal filtering and upsampling [S1, unofficial]
    filtered_buffer = [[[0.0, 0.0, 0.0] for _ in range(w_out)] for _ in range(h_out)]
    for y in range(h_out):
        for x in range(w_out):
            filtered_buffer[y][x] = [
                history_buffer[y][x][c] * temporal_weight + vol_buffer[y][x][c] * (1.0 - temporal_weight)
                for c in range(3)
            ]
    history_buffer = filtered_buffer

    upsampled_buffer = [[[0.0, 0.0, 0.0] for _ in range(scene_color_rt.width)] for _ in range(scene_color_rt.height)]
    for y in range(scene_color_rt.height):
        for x in range(scene_color_rt.width):
            src_y = int(y / scene_color_rt.height * h_out)
            src_x = int(x / scene_color_rt.width * w_out)
            upsampled_buffer[y][x] = filtered_buffer[src_y][src_x]

    # 5. Composite to Scene Color RT [S1, unofficial]
    for y in range(scene_color_rt.height):
        for x in range(scene_color_rt.width):
            scene_color_rt[y][x] = blend(scene_color_rt[y][x], upsampled_buffer[y][x])

def get_frame_index():
    return frame_counter % 2  # [G] Standard frame counter modulo

def ray_march(ray):
    # [G] Standard volumetric ray marching returning RGB color
    return [0.0, 0.0, 0.0]

def blend(color1, color2):
    # [G] Standard alpha blending or additive blending
    return color2  # Simplified for volume compositing
```

## Subtopics

### [Interlaced Slice Rendering](20997-interlaced-slice-rendering.md)
Interlaced Slice Rendering is an image-order volume rendering optimization that halves the per-frame computational workload by rendering only half of the horizontal slices per frame, alternating between odd and even slices. It solves the problem of maintaining high frame rates in real-time volume rendering by doubling the effective frame rate perception while maintaining full spatial resolution over two frames, distinguishing itself from simple half-resolution rendering by preserving pixel detail when the camera is static or moving slowly.

## Operating characteristics
*   **Time Complexity:** Reduces ray marching cost by a factor of 4 for $1/2 \times 1/2$ resolution [S1, unofficial]. Frame splitting reduces cost by distributing work across frames [S1, unofficial].
*   **Memory Complexity:** Requires additional buffers for history and temporal accumulation [G].
*   **Performance:** Not given in the sources.
*   **Strengths:** Simple to implement; effective for static or slow-moving scenes; leverages temporal coherence [G].
*   **Limitations:** Introduces temporal artifacts (ghosting, jitter) if not filtered properly; resolution loss can be noticeable [G].
*   **When to Use:** Real-time rendering of large-scale volumetric effects where performance is critical [S1, unofficial].
*   **When Not to Use:** Scenes with fast-moving cameras or rapidly changing volumetric structures where temporal stability is hard to maintain [G].

## Background
This technique is commonly used in real-time game engines for rendering volumetric clouds [S1, unofficial]. It is mentioned in the context of High Dynamic Range Rendering (HDRP) and shares similarities with techniques used in *Red Dead Redemption 2* [S1, unofficial].

## Sources
[S1] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
