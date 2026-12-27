# Space Leaping

Also called: Distance coding, Proximity clouds, Flat pyramid traversal, Cone step mapping, Relaxed cone step mapping, Leap buffer acceleration

## Overview
Space leaping is an acceleration technique for volume rendering that skips empty or transparent regions of the data set to reduce rendering complexity from $O(N^3)$ to $O(N^2)$ [S1, S9][S11, book]. It solves the problem of processing large volumes where significant portions contain no relevant information by using pre-computed data structures to determine the distance to the nearest non-transparent voxel [S1][S7, unofficial]. Unlike [Object-Order Empty Space Skipping](865-object-order-empty-space-skipping.md) which culls geometry before projection, or [Ray Casting with Depth/Alpha Test for Empty Space Skipping](1537-ray-casting-with-depth-alpha-test-for-empty-space-skipping.md) which uses depth buffers, space leaping operates by advancing the ray along its path by a calculated safe distance [S5, S8, unofficial]. It is distinct from [Semi-transparent Empty-Space Skipping](1911-semi-transparent-empty-space-skipping.md) in that it often relies on binary empty/non-empty or distance metrics rather than alpha thresholds for skipping [S7, unofficial][S9].

## How it works
Space leaping relies on three stages: construction of a secondary acceleration structure, definition of activity, and ray-based skipping [G]. The specific implementation varies by variant, but the core mechanism involves storing distance or uniformity information to guide ray traversal [S1][S6, unofficial].

### Inputs and Outputs
- **Input:** 3D volume dataset $V$ with dimensions $D_x \times D_y \times D_z$, and an opacity transfer function $T(v)$ that maps scalar values to opacity $\alpha$ [G].
- **Output:** Rendered 2D image $I$ with reduced computational cost [G].

### Data Structures
The primary data structure is a "distance data set" or "proximity cloud" [S1][S6, unofficial].
- **Layout:** A 3D grid of the same resolution as the input volume, or a hierarchical structure such as an octree or flat pyramid [S1][S6, unofficial].
- **Fields:** For each voxel $(x,y,z)$, the structure stores a value $d(x,y,z)$ representing the minimal distance (in voxels or world units) to the nearest non-transparent voxel [S1][S8, unofficial].
- **Flat Pyramid Variant:** In the flat pyramid structure, empty voxels store the level of the octree they belong to, allowing rays to jump to the first voxel outside a uniform region [S6, unofficial].
- **Leap Buffer Variant:** A 2D buffer of size $N \times N$ (where $N$ is the image plane dimension) storing the number of samples a detector ray took to reach a non-empty cell [S9].

### Algorithm Steps
1. **Preprocessing (Distance Transform):**
   Compute the distance to the nearest non-transparent voxel for every voxel in the volume [S1].
   - For each voxel $v$, if $T(v) > 0$, $d(v) = 0$ [S1][S8, unofficial].
   - For each empty voxel, the distance data set stores the minimal distance to the nearest non-transparent voxel [S1][S8, unofficial]. This is typically computed via a distance transform [S8, unofficial].
   - *Note:* This step is content-dependent and must be recomputed if the transfer function changes [S7, S8, unofficial].
2. **Ray Initialization:**
   For each pixel, cast a ray into the volume [G].
3. **Space Leaping Traversal:**
   While the ray is within the volume bounds:
   a. Read the skip value $d_{skip}$ from the distance data set at the current voxel index [S1].
   b. If $d_{skip} > 0$:
      - Advance the ray position $t$ by $d_{skip}$ steps (or units) [S1][S8, unofficial].
      - Continue to step 3a.
   c. If $d_{skip} == 0$:
      - The ray has hit a non-transparent region [S1].
      - Perform standard volume rendering compositing (sample, classify, composite) [S2, S6, unofficial].
      - Advance by a small fixed step size $\Delta t$ [S5, unofficial].
4. **Early Ray Termination (Optional):**
   If the accumulated opacity exceeds a threshold (e.g., 0.95), terminate the ray [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def space_leap_render(volume, transfer_function, distance_map, ray_origin, ray_direction, step_size, bounds_min, bounds_max):
    """
    Renders a single ray using space leaping.
    volume: 3D array of scalar values
    transfer_function: function mapping scalar -> (color, opacity)
    distance_map: 3D array of skip distances in voxels
    ray_origin: (x, y, z)
    ray_direction: normalized (dx, dy, dz)
    step_size: float, base sampling interval
    bounds_min, bounds_max: (x, y, z) defining the volume AABB
    """
    # Compute entry point into volume bounds using slab method [G]
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if ray_direction[i] != 0:
            t1 = (bounds_min[i] - ray_origin[i]) / ray_direction[i]
            t2 = (bounds_max[i] - ray_origin[i]) / ray_direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
        else:
            if ray_origin[i] < bounds_min[i] or ray_origin[i] > bounds_max[i]:
                return (0.0, 0.0, 0.0), 0.0 # Ray misses volume
    if t_min > t_max:
        return (0.0, 0.0, 0.0), 0.0 # Ray misses volume

    t = t_min
    accumulated_opacity = 0.0
    accumulated_color = (0.0, 0.0, 0.0)

    while t < t_max:
        # Convert ray position to voxel coordinates using floor for correct negative indexing
        x = int((ray_origin[0] + ray_direction[0] * t) // step_size)
        y = int((ray_origin[1] + ray_direction[1] * t) // step_size)
        z = int((ray_origin[2] + ray_direction[2] * t) // step_size)

        # Check bounds
        if not (0 <= x < volume.shape[0] and 0 <= y < volume.shape[1] and 0 <= z < volume.shape[2]):
            break

        skip_dist = distance_map[x][y][z]

        if skip_dist > 0:
            # Leap forward by skip_dist voxels
            t += skip_dist * step_size
        else:
            # Hit a non-transparent voxel, process it
            voxel_val = volume[x][y][z]
            color, opacity = transfer_function(voxel_val)

            # Front-to-back compositing
            alpha_new = opacity * (1.0 - accumulated_opacity)
            accumulated_color = (
                accumulated_color[0] + color[0] * alpha_new,
                accumulated_color[1] + color[1] * alpha_new,
                accumulated_color[2] + color[2] * alpha_new
            )
            accumulated_opacity += alpha_new

            # Early termination check
            if accumulated_opacity >= 0.95:
                break

            # Advance by base step size
            t += step_size

    return accumulated_color, accumulated_opacity
```

### Parameters
- **Step Size:** The base sampling interval [G].
- **Opacity Threshold:** The value at which early ray termination occurs (e.g., 0.95) [S4, unofficial].
- **Tessellation Size:** In variants like `voglSpaceLeap`, the size of adaptive subdivision sub-cubes [S12].

### Edge Cases and Pitfalls
- **Boundary Conditions:** If the leap buffer value is zero, the ray should not leap at all [S9].
- **Backtracking:** If a leap lands inside a non-empty cell, the ray may need to be backtracked to the start of that cell to ensure correct sampling [S9].
- **Transfer Function Changes:** Content-based space leaping requires extensive re-computation of the data structures whenever the opacity transfer function changes [S7, S8, unofficial].
- **High-Frequency Data:** Techniques break down on datasets with high-frequency information (e.g., ultrasound) where most voxels are relevant, potentially increasing rendering time [S10][S11, book].
- **Post-Object Space:** Space leaping is only possible between the image plane and the first object hit; empty space beyond the first hit cannot be leaped in some implementations [S9].

## Subtopics

### [Boundary Pixel Detector Ray Casting](5870-boundary-pixel-detector-ray-casting.md)
Boundary Pixel Detector Ray Casting is a safety mechanism within Space Leaping that ensures objects projecting only on boundary pixels are not missed by considering all boundary pixels as detector pixels. It distinguishes itself from standard space leaping by treating all image boundary pixels as mandatory detector pixels, preventing the algorithm from leaping over objects located at the periphery of the view frustum.

### [Hierarchical Box Space Leaping](16042-hierarchical-box-space-leaping.md)
Hierarchical Box Space Leaping is a ray casting acceleration technique that skips empty space to speed up rendering without affecting image quality. It facilitates fast traversal of regions with homogeneous structure by enclosing the object into a set of boxes, possibly hierarchical, allowing the ray to leap over empty regions before engaging in volumetric traversal. Unlike methods that sample every voxel, this method skips empty space, providing significant speedup.

### [Space-Leaping 2 (SL2)](23544-space-leaping-2-sl2.md)
Space-Leaping 2 (SL2) is a view-dependent preprocessing strategy for time-varying volume rendering that computes the sampling interval for each pixel of the T-Buffer as the position of the first and last samples along the ray that have a relevant value at some frame in the sequence. It distinguishes itself from its sibling [Space Leaping](5863-space-leaping.md) by skipping not only empty voxels but also non-selected ones. While it incurs a higher preprocessing cost than SL1 variants, it provides more efficient space-leaping for successive frames.

### Leap Buffer Boundary Condition Handling
The leap buffer stores the number of samples the detector ray took to reach a non-empty cell [S9]. The sample before that is the last sample in an empty cell [S9]. If the leap buffer value is zero, the space leap ray should not be leaped at all [S9].

## Operating characteristics
- **Time Complexity:** Reduces rendering complexity from $O(N^3)$ to $O(N^2)$ for a volume of $N^3$ voxels [S1, S9][S11, book].
- **Memory Complexity:** Requires $O(N^2)$ memory for the leap buffer, where $N \times N$ is the image plane size (e.g., 256x256 bytes for a 256x256 image) [S9].
- **Performance:** Achieved speedups of up to 165% over non-space leap ray casting on a Pentium-IV, 2.6GHz PC with 1GB RAM [S9].
- **Scaling:** Performance gains are highest when the volume has large empty regions. Volumes with a high percentage of relevant voxels (e.g., shockwave dataset) do not benefit much [S10].
- **Strengths:** Ideal for virtual endoscopy and applications requiring camera placement close to object surfaces, where there is plenty of empty space in front of the camera [S9]. Low memory overhead for leap buffer variants [S9].
- **Limitations:** Cannot achieve as much empty space skipping as techniques using full data structures for empty/non-empty voxel info (e.g., only leaps one out of every 4 rays in some implementations, getting 75% of possible acceleration) [S9]. Highly data-dependent; breaks down on high-frequency data [S11, book]. Content-based variants require re-computation on transfer function changes [S7, unofficial].

## Background
Space leaping was introduced as an optimization technique to mitigate the high computational cost of direct volume rendering [S11, book]. Early approaches used hierarchical spatial data structures like octrees or flat pyramids to skip uniform regions [S2, S6, unofficial]. The concept of "proximity clouds" and distance transforms was developed to provide geometric-based skipping independent of content [S6, S8, unofficial]. The technique was incorporated into systems like Vikon for virtual colonoscopy, using space leap ray casting to accelerate rendering [S9]. It is often used in conjunction with early-ray termination [S1].

## Sources
[S1] Volume Rendering FPGA Hardware, https://doi.org/10.5753/sbac-pad.1999.19799, fetched 2026-10-24
[S2] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S3] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S4] Direct Volume Rendering Data, https://www.scribd.com/document/1050958395/Direct-Volume-Rendering-Data, fetched 2026-10-25 (unofficial)
[S5] What Is Ray Marching?, https://computergraphics.stackexchange.com/questions/161/what-is-ray-marching-is-sphere-tracing-the-same-thing, fetched 2026-10-26 (unofficial)
[S6] [PDF] Direct Volume Rendering | CGL @ ETHZ, https://cgl.ethz.ch/teaching/former/scivis_07/Notes/stuff/StuttgartCourse/VIS-Modules-06-Direct_Volume_Rendering.pdf, fetched 2026-10-26 (unofficial)
[S7] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S8] Empty Space Skipping, https://users.cg.tuwien.ac.at/bruckner/homepage/content/mastersthesis/html/node11.html, fetched 2026-10-28 (unofficial)
[S9] PDF Light Weight Space Leaping using Ray Coherence, https://sci-hub.red/storage/moscow/3086/b1c8d8b37aeadf6b2ca729a1a7a2ae54/light-weight-space-leaping-using-ray-coherence.pdf, fetched 2026-10-28
[S10] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29
[S11] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S12] Appendix A. Volume Rendering Examples, https://techpubs.jurassic.nl/library/manuals/3000/007-3720-002/sgi_html/apa.html, fetched 2026-10-30
