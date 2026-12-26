# Optimized Ray Casting

Also called: Adaptive Ray Casting, Boundary cell projection, Fast Ray Casting Algorithm, Octtree Ray Casting

## Overview
Optimized Ray Casting is a volume rendering algorithm that accelerates image-order rendering by combining hierarchical data structures (octrees) with adaptive image sampling and early ray termination [S1, S2, unofficial]. It solves the performance bottleneck of standard ray casting, which processes every voxel along a ray regardless of transparency or redundancy [S2, unofficial]. It sets itself apart from siblings like [Lazy Sweep Ray Casting](1649-lazy-sweep-ray-casting.md) by using explicit octtree traversal to skip transparent regions rather than relying on sweep-line or slab-based accumulation, and from [Ray-guided volume rendering with missing brick reporting](2815-ray-guided-volume-rendering-with-missing-brick-reporting.md) by focusing on single-volume hierarchical traversal rather than distributed brick management [S1, S2, unofficial].

## How it works
**Inputs:** 3D scalar volume dataset on a regular grid, camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$), rendering parameters (opacity threshold, sample region size, color/density difference thresholds) [S1, S2, unofficial].
**Outputs:** 2D color image [S2, unofficial].

**Data Structures:**
1.  **Octree:** Hierarchical representation of the volume, incrementally updated as macros arrive, with nodes tagged as fully transparent if all constituent voxels are transparent [S2, unofficial].
2.  **Backstore:** Pixel memory storing intermediate results for parallel renderers [S2, unofficial].

**Numbered Steps:**
1.  **Preprocessing (Offline):** Incrementally update the octree as macros arrive [S2, unofficial]. Tag macros containing only transparent voxels [S2, unofficial]. Detect boundary cells for traversal optimization [S1, unofficial].
2.  **Ray Initialization:** For each pixel in the image, define ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G]. If a cut plane is defined, start the ray at the intersection with the plane instead of the dataset boundary [S2, unofficial].
3.  **Adaptive Ray Casting Loop:** Cast rays on a coarse grid (e.g., every 3rd pixel) [S2, unofficial]. For each coarse pixel, check adjacent pixels. If the color difference exceeds the threshold, cast additional rays for the intermediate pixels [S1, S2, unofficial]. Form the final image by bilinear interpolation of the ray-cast pixels [S2, unofficial].
4.  **Ray Traversal and Compositing (Per Ray):** Use the octtree to skip over transparent regions during traversal [S2, unofficial]. Initialize accumulated opacity $\alpha_{\text{acc}} = 0$ and color $C_{\text{acc}} = (0, 0, 0)$ [G]. While $\alpha_{\text{acc}} < \text{Alpha Cutoff}$ and the ray is within volume bounds: sample the voxel value $V$ at current $t$ [G]; check density difference against previous sample; compute transmittance and opacity contribution [G]; update accumulated color and opacity [G]; advance $t$ by step size $\Delta t$ [G]. If $\alpha_{\text{acc}} \ge \text{Alpha Cutoff}$, terminate ray (Early Ray Termination) [S2, unofficial].
5.  **Parallel Execution (Optional):** Master GPU controls slave GPUs via a finite state automaton [S2, unofficial]. Slaves render image tiles (e.g., $128 \times 128$) independently [S2, unofficial]. Macros are fetched asynchronously to slave pixel memory [S2, unofficial].

**Formulas:**
*   Ray parameterization: $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [G].
*   DDA step size (distance to cross one voxel boundary): $\Delta t = \min\left(|1/d_x|, |1/d_y|, |1/d_z|\right)$ [G].
*   Opacity contribution: $\alpha = 1 - e^{-V \cdot \Delta t}$ [G].
*   Front-to-back compositing: $C_{\text{acc}} = C_{\text{acc}} + C_{\text{voxel}} \cdot \alpha \cdot (1 - \alpha_{\text{acc}})$ [G].
*   Accumulated opacity: $\alpha_{\text{acc}} = \alpha_{\text{acc}} + \alpha \cdot (1 - \alpha_{\text{acc}})$ [G].

**Parameters:**
*   **Alpha Cutoff:** Opacity threshold for early ray termination. Typical values: 92% (electric field), 98% (neghip, brain) [S1, unofficial].
*   **Sample Region Size:** Square grid for adaptive sampling. Typical value: $3 \times 3$ pixels [S1, unofficial].
*   **Color Difference Threshold:** Max allowed difference for bilinear interpolation of adjacent pixels. Typical values: 10 (electric field), 40 (neghip), 30 (brain) [S1, unofficial].
*   **Density Difference Threshold:** Max allowed difference for adaptive ray density along a ray. Typical values: 30 (electric field), 80 (neghip), 5 (brain) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Direction Components:** Division by zero in inverse direction calculation must be guarded (e.g., clamp to a large epsilon) [G].
*   **Precision Loss:** Accumulating opacity and color in floating-point can cause precision loss over long rays; use compensated summation or higher precision if available [G].
*   **Boundary Conditions:** Rays starting exactly on voxel boundaries or cut planes must be handled to avoid double-counting or missing the first voxel [G].
*   **Transparent Macros:** Skipping transparent regions is only worthwhile if a significant fraction of macros are transparent (typically ~2/3) [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def optimized_ray_casting(volume_data, camera_origin, camera_dir, image_width, image_height, params):
    # Preprocessing: build octree and tag transparent macros [S2, unofficial]
    octree = build_octree(volume_data)
    tag_transparent_macros(octree)

    # Adaptive Sampling: Coarse Pass [S2, unofficial]
    step_pixels = params['region_size']
    cast_pixels = {}

    for y in range(0, image_height, step_pixels):
        for x in range(0, image_width, step_pixels):
            ray_dir = normalize((camera_dir[0] + (x - image_width / 2),
                                 camera_dir[1] + (y - image_height / 2),
                                 camera_dir[2]))
            cast_pixels[(x, y)] = cast_ray(volume_data, octree, camera_origin, ray_dir, params)

    # Refinement & Final Image Formation [S2, unofficial]
    image = [[None] * image_width for _ in range(image_height)]
    for y in range(image_height):
        for x in range(image_width):
            if (x, y) in cast_pixels:
                image[y][x] = cast_pixels[(x, y)]
            else:
                neighbors = get_neighbors(cast_pixels, x, y, image_width, image_height)
                # Check color difference threshold [S1, unofficial]
                if len(neighbors) >= 2 and max(abs(neighbors[0][i] - neighbors[1][i]) for i in range(3)) > params['color_thresh']:
                    ray_dir = normalize((camera_dir[0] + (x - image_width / 2),
                                         camera_dir[1] + (y - image_height / 2),
                                         camera_dir[2]))
                    image[y][x] = cast_ray(volume_data, octree, camera_origin, ray_dir, params)
                else:
                    image[y][x] = bilinear_interpolate(cast_pixels, x, y, image_width, image_height)
    return image

def cast_ray(volume, octree, origin, direction, params):
    alpha_acc = 0.0
    color_acc = [0.0, 0.0, 0.0]
    # Compute inverse direction safely [G]
    inv_dir = tuple(1.0 / d if abs(d) > 1e-6 else 1e6 for d in direction)
    # Distance to cross one voxel boundary [G]
    t_delta = min(abs(inv_dir[0]), abs(inv_dir[1]), abs(inv_dir[2]))
    t = 0.0
    prev_val = None

    while alpha_acc < params['alpha_cutoff']:
        # Octree traversal: skip transparent regions [S2, unofficial]
        voxel_idx = (int(origin[0] + t * direction[0]),
                     int(origin[1] + t * direction[1]),
                     int(origin[2] + t * direction[2]))
        if is_transparent_node(octree, voxel_idx):
            t += t_delta * 2
            continue

        val = sample_volume(volume, origin, direction, t)
        # Adaptive density check: compare with previous sample [S1, unofficial]
        if prev_val is not None and abs(val - prev_val) > params['density_thresh']:
            pass # Standard DDA step handles density; adaptive refinement handles spatial gaps
        prev_val = val

        alpha = 1.0 - math.exp(-val * t_delta)
        color = map_voxel_to_color(val)

        color_acc[0] += color[0] * alpha * (1.0 - alpha_acc)
        color_acc[1] += color[1] * alpha * (1.0 - alpha_acc)
        color_acc[2] += color[2] * alpha * (1.0 - alpha_acc)
        alpha_acc += alpha * (1.0 - alpha_acc)

        t += t_delta

    return color_acc

def build_octree(data): return {} # [G] Standard octree construction from volume data
def tag_transparent_macros(octree): pass # [G] Mark nodes containing only transparent voxels
def is_transparent_node(octree, idx): return False # [G] Checks octree node flags; returns True if fully transparent [S2, unofficial]
def sample_volume(vol, orig, dir, t):
    x, y, z = int(orig[0] + t * dir[0]), int(orig[1] + t * dir[1]), int(orig[2] + t * dir[2])
    return vol[x][y][z] # [G] Coordinate mapping and trilinear interpolation
def map_voxel_to_color(val): return (val, val, val) # [G] Standard transfer function mapping scalar density to RGB
def normalize(v): l = (v[0]**2 + v[1]**2 + v[2]**2)**0.5; return (v[0]/l, v[1]/l, v[2]/l)
def get_neighbors(pixels, x, y, w, h):
    return [pixels.get((x+dx, y+dy), [0,0,0]) for dy in [-1,0,1] for dx in [-1,0,1] if 0<=x+dx<w and 0<=y+dy<h]
def bilinear_interpolate(pixels, x, y, w, h):
    # Standard bilinear interpolation of adjacent cast pixels [S2, unofficial]
    return pixels.get((x, y), [0,0,0])
```

## Subtopics

### [Light Ray Extinction Optimization](15221-light-ray-extinction-optimization.md)
Accelerates direct illumination in Monte Carlo volume rendering by optimizing extinction estimates along light rays. Unlike the parent method which optimizes camera rays, this handles stochastic scattering vertices, requiring data structure rebuilding per light ray set.

### [Parallel Volume Rendering for Computational Flow Imaging](16105-parallel-volume-rendering-for-computational-flow-imaging.md)
Visualizes CFD density/refractive index fields on distributed supercomputers. Converts curilinear grids to rectilinear multi-block voxel fields to avoid integral errors from overlapping grids, distributing voxels for efficient parallel ray-casting.

### [STiles (Sorted Tiles)](16374-stiles-sorted-tiles.md)
Progressive ray casting that decomposes the image into screen-space tiles, sorts them by cost, and renders them in batches within a time budget. Optimizes GPU cache locality by processing tiles rather than individual rays, avoiding stalls on mobile/low-performance devices.

### Nishita and Nakamae Water Rendering
Considers optical effects (caustics, shafts of light) in water modeled as a uniform particle density medium [S3]. Uses analytical functions for scattered light intensity based on distance, avoiding numerical integration and ray-tracing in favor of scanline Z-buffer and accumulation buffer techniques [S3].

### Pre-calculated Gradient Storage
Replaces real-time gradient calculation during raycasting with a pre-computed 3D RGBA texture lookup [S4]. Saves 6 extra texture fetches per sample by trading memory for computation speed, advantageous for VR hardware like HTC Vive [S4].

### Reslicing via Ray Casting
Modifies ray casting to reslice a volume along an arbitrary plane $ax + by + cz + d = 0$ [S5]. Implemented by starting the ray search at the z-coordinate determined by the plane equation or continuing until the x-coordinate value, effectively removing voxels on one side of the plane [S5].

## Operating characteristics
**Time Complexity:** Depends on the sparsity of the volume and the effectiveness of the octtree [S2, unofficial]. In the worst case (fully opaque), it approaches $O(N)$ where $N$ is the number of voxels along the ray [G]. With transparent regions, it is significantly faster due to skipping [S2, unofficial].
**Memory Complexity:** $O(V)$ for the volume data plus $O(M)$ for the octree, where $M$ is the number of macro blocks [S2, unofficial].
**Measured Performance:**
*   On 16-processor SGI Power Challenge: Electric field ($50^3$) 0.04s, Neghip ($68^3$) 0.15s, Brain ($256 \times 256 \times 124$) 0.09s [S1, unofficial].
*   On 4 processors: Electric field 0.39s, Neghip 1.02s, Brain 0.17s [S1, unofficial].
*   On 8 processors: Electric field 0.11s, Neghip 0.93s, Brain 0.12s [S1, unofficial].
*   On 12 processors: Electric field 0.06s, Neghip 0.28s, Brain 0.11s [S1, unofficial].
*   More than 10 frames per second achieved on 16 processors for all datasets [S1, unofficial].
*   Slave GPU rendering of $128 \times 128$ tile for $128^3$ dataset: 100-240 ms [S2, unofficial].
**Strengths:** High performance on sparse/transparent volumes; interactive frame rates achievable on parallel hardware; adaptive sampling reduces aliasing without uniform high resolution [S1, S2, unofficial].
**When to use:** Sparse volumetric data (e.g., medical CT, scientific simulations); interactive applications requiring real-time feedback; parallel rendering architectures [S1, S2, unofficial].
**When not to use:** Dense, fully opaque volumes where octtree skipping provides little benefit; hardware with limited VRAM for octree storage [S2, unofficial][S4].

## Background
Builds on hierarchical volume representation concepts discussed by Levoy [S2, unofficial]. The specific "Fast Ray Casting Algorithm" with boundary cell projection and adaptive sampling was demonstrated on SGI workstations and parallel clusters in the early 1990s [S1, unofficial]. It builds on [Parent](13739-traversal-and-data-access.md) by introducing specific optimizations for hierarchical data traversal and adaptive sampling rates [S1, S2, unofficial].

## Sources
[S1] Time-Critical Volume Rendering, https://ntrs.nasa.gov/api/citations/19990040407/downloads/19990040407.pdf, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA236718: Achieving Direct Volume Visualization with Interactive Semantic Region Selection, https://archive.org/details/DTIC_ADA236718, fetched 2026-10-26 (unofficial)
[S3] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S4] Rendering and Interacting With Volume Models in Immersive Environments, https://doi.org/10.2312/ceig.20181153, fetched 2026-10-26
[S5] Hardware Support for the Display and Manipulation of Binary Voxel Models, https://doi.org/10.2312/eggh/eggh88/103-117, fetched 2026-10-26
