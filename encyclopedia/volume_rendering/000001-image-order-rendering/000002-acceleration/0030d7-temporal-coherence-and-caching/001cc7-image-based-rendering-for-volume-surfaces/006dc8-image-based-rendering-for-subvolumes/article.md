# Image-Based Rendering for Subvolumes

Also called: IBR Subvolume Culling, Image-Based Rendering for Virtual Colonoscopy, Slab Image Caching

## Overview
An image-based rendering scheme that accelerates volume visualization by caching and reusing pre-rendered slab images for subvolumes to generate novel frames [S1, unofficial]. It decides whether to re-render or reuse cached images for each subvolume based on a computed priority value [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset, a current viewpoint, a set of subvolumes approximating complex structures (e.g., a sequence of boxes for a colon), and a priority threshold [S1, unofficial].
*   **Output:** A composite image for the current frame, composed of re-rendered high-priority subvolumes and reused cached slab images for low-priority subvolumes [S1, unofficial].

**Data Structures:**
*   **Subvolume:** Represents a spatial region (typically a box), stores a priority value, and holds a cached 2D slab image [S1, unofficial].
*   **Priority Value:** A scalar indicating rendering urgency, decreasing as the subvolume moves further away from the viewpoint [S1, unofficial].

**Steps:**
1.  **Visibility and Priority Calculation:** Determine if each subvolume is visible from the current viewpoint [S1, unofficial]. Compute the priority value based on distance; priority decreases with increasing distance [S1, unofficial]. Mark newly visible subvolumes for rendering [S1, unofficial].
2.  **Decision Making:** Compare the computed priority against a threshold [S1, unofficial]. If the priority is high (near) or the subvolume is newly visible, mark for re-rendering [S1, unofficial]. If the priority is low (distant), mark for reuse of the cached slab image [S1, unofficial].
3.  **Rendering:** For subvolumes marked for re-rendering, specify a rendering quality according to the assigned priority value [S1, unofficial]. Pass this quality to the Cube Toolkit (CTK) so it chooses the proper thickness of the slab to render [S1, unofficial]. Render the slab and store the 2D image in the cache [S1, unofficial].
4.  **Reuse:** For subvolumes marked for reuse, retrieve the cached slab image from the previous frame and composite it into the current frame [S1, unofficial].

**Formulas:**
Not given in the sources. The priority $P_i$ is a scalar that decreases monotonically with distance $d_i$ from the viewpoint to subvolume $i$ [S1, unofficial]. A standard implementation uses inverse distance: $P_i = \frac{1}{d_i + \epsilon}$ [G].

**Parameters:**
*   **Priority Threshold:** Separates high-priority (re-render) from low-priority (reuse) subvolumes [S1, unofficial].
*   **Rendering Quality ($Q_i$):** Mapped from priority; higher priority implies higher quality [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Newly Visible Subvolumes:** Must always be rendered because no slab images are available for them [S1, unofficial].
*   **Parallax:** Distant subvolumes assume negligible parallax to allow 2D slab reuse; significant parallax causes distortion [G].
*   **CTK Integration:** The Cube Toolkit interprets the quality parameter to adjust slab thickness; incorrect quality mapping degrades visual fidelity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_subvolumes(subvolumes, viewpoint, priority_threshold, resolution):
    frame_buffer = []
    for sub in subvolumes:
        if not is_in_viewport(sub, viewpoint, resolution):
            continue
        dist = distance(sub.center, viewpoint)
        priority = 1.0 / (dist + 1e-6)
        if priority > priority_threshold or not sub.has_valid_cache:
            quality = priority
            slab_thickness = quality_to_thickness(quality)
            slab_image = ray_cast_subvolume(sub, slab_thickness, resolution)
            sub.cache = slab_image
            sub.has_valid_cache = True
            frame_buffer.append((slab_image, sub.screen_bounds))
        else:
            frame_buffer.append((sub.cache, sub.screen_bounds))
    return composite_all(frame_buffer)

def is_in_viewport(sub, viewpoint, resolution):
    # [G] Standard frustum culling check
    return sub.min_x < viewpoint.max_x and sub.max_x > viewpoint.min_x and \
           sub.min_y < viewpoint.max_y and sub.max_y > viewpoint.min_y

def quality_to_thickness(quality):
    # [G] Linear mapping from quality to slab thickness
    return max(1.0, quality * 10.0)

def ray_cast_subvolume(sub, thickness, resolution):
    # [G] Front-to-back volume raycasting for a slab
    image = [[0.0, 0.0, 0.0, 1.0] for _ in range(resolution[1])]
    for y in range(resolution[1]):
        for x in range(resolution[0]):
            ray_o = screen_to_world(x, y, viewpoint)
            ray_d = normalize(sub.center - ray_o)
            t_min, t_max = intersect_box(ray_o, ray_d, sub.bounds)
            if t_max < 0 or t_min > thickness:
                continue
            t_max = min(t_max, thickness)
            step = thickness / resolution[1]
            alpha = 0.0
            color = [0.0, 0.0, 0.0]
            t = t_min
            while t < t_max:
                sample = volume_sample(ray_o + t * ray_d)
                a, c = transfer_function(sample)
                alpha = alpha + a * (1.0 - alpha)
                color = [color[i] + c[i] * a * (1.0 - alpha) for i in range(3)]
                t += step
            image[y][x] = color + [alpha]
    return image

def composite_all(frame_buffer):
    # [G] Alpha compositing of slab images
    if not frame_buffer:
        return [[0.0, 0.0, 0.0, 1.0] for _ in range(100)]
    bg = [[0.0, 0.0, 0.0, 1.0] for _ in range(100)]
    for img, bounds in frame_buffer:
        for y in range(len(img)):
            for x in range(len(img[0])):
                c, a = img[y][x][:3], img[y][x][3]
                bg[y][x] = [bg[y][x][i] * (1.0 - a) + c[i] * a for i in range(3)] + [1.0]
    return bg
```

## Operating characteristics
Time complexity reduces rendering load for distant subvolumes by reusing cached images instead of performing full ray casting [S1, unofficial]. Memory usage is not given in the sources. Strengths include enabling interactive clinical visualization through prioritized caching [S1, unofficial]. Limitations include potential visual artifacts from parallax on distant subvolumes [G]. Use for interactive clinical visualization where near objects require high fidelity [S1, unofficial]. Not given in the sources for exact scaling or measured performance.

## Background
Developed for real-time volume rendering on commodity hardware like Cube-4/VolumePro to enable interactive clinical visualization on standard PCs [S1, unofficial]. Builds on earlier image-based rendering techniques for volume data [S1, unofficial]. The approach is applied to structures approximated by sequences of boxes, such as a colon [S1, unofficial].

## Sources
[S1] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
