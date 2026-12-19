# Image-Based Rendering for Subvolumes

Also called: IBR Subvolume Culling, Image-Based Rendering for Virtual Colonoscopy, Slab Image Caching

## Overview
An image-based rendering scheme that accelerates volume visualization by caching and reusing pre-rendered slab images for subvolumes to generate novel frames [S1, unofficial]. It decides whether to re-render or reuse cached images for each subvolume based on a computed priority value [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset, a current viewpoint, a set of subvolumes approximating complex structures (e.g., a sequence of boxes for a colon), and a priority threshold mechanism [S1, unofficial].
*   **Output:** A composite image for the current frame, composed of re-rendered high-priority subvolumes and reused cached slab images for low-priority subvolumes [S1, unofficial].

**Data Structures:**
*   **Subvolume Object:** Contains spatial bounds, a priority value, a cached slab image buffer, and a validity flag [S1, unofficial].
*   **Priority Value:** A scalar that decreases as the subvolume moves further away from the viewpoint [S1, unofficial].

**Steps:**
1.  **Visibility and Priority Calculation:** For each subvolume, determine visibility from the current viewpoint [S1, unofficial]. Compute the priority value based on distance; priority decreases with increasing distance [S1, unofficial]. If the subvolume is newly visible, mark it for rendering [S1, unofficial].
2.  **Decision Making:** Compare the computed priority against a threshold [S1, unofficial]. If the priority is high (near) or the subvolume is newly visible, mark for re-rendering [S1, unofficial]. If the priority is low (distant) and the subvolume was visible previously, mark for reuse [S1, unofficial].
3.  **Rendering:** For subvolumes marked for re-rendering, specify a rendering quality according to the assigned priority value [S1, unofficial]. Pass this quality to the Cube Toolkit (CTK) so it chooses the proper slab thickness [S1, unofficial]. Render the slab and store the 2D image in the cache [S1, unofficial].
4.  **Reuse:** For subvolumes marked for reuse, retrieve the cached slab image from the previous frame [S1, unofficial]. Transform the cached image to the current viewpoint and composite it into the frame buffer [S1, unofficial].

**Formulas:**
Let $d_i$ be the distance from the viewpoint to subvolume $i$. The priority $P_i$ decreases as $d_i$ increases [S1, unofficial]. A typical implementation uses an inverse distance function:
$$ P_i = \frac{1}{d_i + \epsilon} $$
where $\epsilon$ is a small constant to prevent division by zero [G].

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
def render_subvolumes(subvolumes, viewpoint, priority_threshold):
    frame_buffer = empty_image()
    for sub in subvolumes:
        if not is_visible(sub, viewpoint):  # [G]
            continue
        dist = distance(sub.center, viewpoint)  # [G]
        priority = 1.0 / (dist + 1e-6)  # [G]
        if priority > priority_threshold or not sub.has_valid_cache:
            quality = map_priority_to_quality(priority)  # [G]
            slab_thickness = CTK.choose_thickness(quality)  # [S1, unofficial]
            slab_image = ray_cast_subvolume(sub, slab_thickness)  # [G]
            sub.cache = slab_image
            sub.has_valid_cache = True
            frame_buffer.compose(slab_image, sub.screen_bounds)  # [G]
        else:
            cached = sub.cache
            projected = project_to_viewpoint(cached, viewpoint)  # [G]
            frame_buffer.compose(projected, sub.screen_bounds)  # [G]
    return frame_buffer
```

## Operating characteristics
Time complexity reduces rendering load for distant subvolumes by reusing cached images instead of performing full ray casting [S1, unofficial]. Memory usage depends on the number of cached slab images [S1, unofficial]. Strengths include interactive performance for large volumes [S1, unofficial]. Limitations include potential visual artifacts from parallax on distant subvolumes [G]. Use for interactive clinical visualization where near objects require high fidelity [S1, unofficial]. Not given in the sources for exact scaling or measured performance.

## Background
Developed for real-time volume rendering on commodity hardware like Cube-4/VolumePro to enable interactive clinical visualization on standard PCs [S1, unofficial]. Builds on earlier image-based rendering techniques for volume data [S1, unofficial]. The approach is applied to structures approximated by sequences of boxes, such as a colon [S1, unofficial].

## Sources
[S1] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
