# Ray Tracing-Based Image Warping for Remote Volume Rendering

Also called: Object space ray tracing for volume rendering, Object-space splatting with ray tracing, Ray tracing-based remote volume rendering, Remote Volume Rendering with Ray Traced Point Cloud Augmentation, Sphere-based reprojection

## Overview
This method decouples volume rendering from display updates by transmitting object-space samples (color and depth-derived position) from a server to a client, where they are rendered as semi-transparent spheres using first-hit ray tracing [S1, S2, unofficial]. It improves upon the parent method's rasterization-based warping by varying the sphere footprint based on distance to the viewer, thereby reducing volumetric artifacts in transparent regions that occur with fixed-size point primitives [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Server Input:** Volume data, current camera parameters (origin $\mathbf{o}$, direction $\vec{d}$) [S1, S2, unofficial].
*   **Server Output:** A compacted list of object-space samples, each containing a 64-bit packed position/radius and a 32-bit color value [S1, S2, unofficial].
*   **Client Input:** The sample list and associated camera data [S2, unofficial].
*   **Client Output:** The final rendered image [S1, S2, unofficial].

**Data Structures:**
*   **Object Space Sample:** A 64-bit value packing the object-space coordinate $\mathbf{p}$ and the footprint radius $r$ [S1, S2, unofficial].
*   **Color Buffer:** 32 bits per color channel/component [S2, unofficial].
*   **Bounding Volume Hierarchy (BVH):** Built on the client using the Level-Bounded Volume Hierarchy (LBVH) algorithm [S1, S2, unofficial].

**Steps:**
1.  **Server: Volume Ray Marching.** Perform volume ray marching along rays $\mathbf{r} = \mathbf{o} + t\vec{d}$, where $\mathbf{o}$ is the ray origin, $\vec{d}$ is the direction vector, and $t$ is the ray parameter [S1, S2, unofficial]. Use a heuristic (as defined in the parent method) to estimate a representative depth value associated with a ray parameter $t_i$ [S1, S2, unofficial].
2.  **Server: Compute Object Space Coordinate.** Calculate the object-space coordinate $\mathbf{p}$ for the representative depth using the formula: $\mathbf{p} = \mathbf{o} + \vec{d}t_i$, where $\mathbf{p}$ is the object space coordinate, $\mathbf{o}$ is the ray origin, $\vec{d}$ is the ray direction vector, and $t_i$ is the ray parameter associated with the representative depth [S1, S2, unofficial].
3.  **Server: Determine Footprint Radius.** Assign a footprint radius $r$ to the sample: if the ray hit the volume and integrated a color with non-zero opacity, set $r$ to half the size of a voxel's diagonal; otherwise, set $r$ to zero [S1, S2, unofficial].
4.  **Server: Quantize and Pack.** Quantize the object space coordinate $\mathbf{p}$ and pack it together with the radius $r$ into a single 64-bit value [S1, S2, unofficial].
5.  **Server: Fill and Compact Buffer.** Fill a screen-sized buffer with these object space samples and their associated volume-rendered colors [S2, unofficial]. Compact the buffer by moving all samples with zero radius to one side [S1, S2, unofficial]. Send only the samples with non-zero radius to the client [S1, S2, unofficial].
6.  **Server: Transmit Data.** Send the position and color buffers to the client, along with the associated camera data so the client does not need to track it [S2, unofficial]. Camera motion processing and request dispatch are handled in threads separate from the main rendering thread to decouple from the display phase [S2, unofficial].
7.  **Client: Receive and Reinterpret.** Receive the buffers [S1, S2, unofficial]. Reinterpret the object space samples as semi-transparent spheres [S1, S2, unofficial].
8.  **Client: Build BVH.** Build a Bounding Volume Hierarchy (BVH) over the received positions (spheres) using the LBVH algorithm [S1, S2, unofficial].
9.  **Client: Render.** Render the point cloud using first-hit ray tracing [S1, S2, unofficial]. Each sphere is colorized according to its designated pixel color with no additional shading [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple

class Sphere:
    def __init__(self, center: Tuple[float, float, float], radius: float, color: Tuple[float, float, float]):
        self.center = center
        self.radius = radius
        self.color = color

def server_render(volume, camera_origin, camera_direction, voxel_diagonal):
    # 1. Ray Marching and Heuristic Depth Estimation
    # [G] Standard volume ray marching iterates along the ray, accumulating opacity/color until a heuristic selects t_i.
    hit, color, opacity, t_i = standard_volume_ray_march(camera_origin, camera_direction, volume)
    
    # 2. Compute Object Space Coordinate
    p = (camera_origin[0] + camera_direction[0] * t_i,
         camera_origin[1] + camera_direction[1] * t_i,
         camera_origin[2] + camera_direction[2] * t_i)
    
    # 3. Determine Footprint Radius
    if hit and opacity > 0.0:
        radius = 0.5 * voxel_diagonal
    else:
        radius = 0.0
        
    # 4. Quantize and Pack
    # [G] The sources do not specify the exact bit layout for the 64-bit packing.
    # Standard practice quantizes coordinates to fixed-point and packs with radius.
    packed_sample = standard_64bit_pack(p, radius)
    
    return packed_sample, color

def server_compact_and_send(samples_with_colors: List[Tuple[int, Tuple[float, float, float]]]):
    # 5. Compact Buffer
    valid_samples = []
    for packed_sample, color in samples_with_colors:
        # [G] Extract radius from packed sample to check validity.
        radius = standard_extract_radius(packed_sample)
        if radius > 0.0:
            valid_samples.append((packed_sample, color))
            
    # 6. Transmit
    # [G] Network transmission logic using Boost Asio is implementation-specific.
    standard_send_network(valid_samples)

def client_render(samples_with_colors: List[Tuple[int, Tuple[float, float, float]]], camera_data):
    # 7. Reinterpret as Spheres
    spheres = []
    for packed_sample, color in samples_with_colors:
        # [G] Unpack 64-bit value to get position p and radius r.
        p, r = standard_unpack_64bit(packed_sample)
        spheres.append(Sphere(center=p, radius=r, color=color))
        
    # 8. Build BVH
    # [G] LBVH construction is a standard spatial indexing algorithm.
    bvh = standard_build_lbvh(spheres)
    
    # 9. Render with First-Hit Ray Tracing
    # [G] First-hit ray tracing queries the BVH for the closest sphere intersection.
    # Shading uses the constant sample color without additional lighting.
    image = standard_render_first_hit(bvh, camera_data, shading_mode="CONSTANT_COLOR")
    return image

# [G] Standard helper definitions for steps not detailed in the sources:
def standard_volume_ray_march(origin, direction, volume): pass
def standard_64bit_pack(position, radius): pass
def standard_extract_radius(packed): pass
def standard_send_network(data): pass
def standard_unpack_64bit(packed): pass
def standard_build_lbvh(spheres): pass
def standard_render_first_hit(bvh, camera, shading_mode): pass
```

**Parameters:**
*   **Footprint Radius:** Half the size of a voxel’s diagonal for valid hits; zero otherwise [S1, S2, unofficial].
*   **Data Packing:** 64 bits per object space sample (position and radius) [S1, S2, unofficial].
*   **Color Precision:** 32 bits per color [S2, unofficial].
*   **Viewport Resolution:** 1024×1024 pixels [S2, unofficial].
*   **Ray Tracing Query:** First-hit ray tracing [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Rasterization Artifacts:** Fixed-size point primitives cause artifacts because their size does not vary with distance [S1, unofficial].
*   **OpenGL Point Rasterization Issues:** Variable point sizes are hard to control and bias results because opacity increases with fillrate [S2, unofficial].
*   **Multi-hit Ray Tracing:** Experimented with but resulted in mixed image quality, so first-hit was retained [S1, S2, unofficial].
*   **Network Performance:** Network-related performance depends on available bandwidth and latency and is not reported [S2, unofficial].
*   **Compaction Performance:** Server-side compaction is currently a bottleneck due to a serial implementation [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not explicitly given [S2, unofficial].
*   **Memory Complexity:** Not explicitly given [S2, unofficial].
*   **Measured Performance:** On an NVIDIA RTX 2080 GPU, rendering 5 views with a 1024×1024 viewport and 623,584 compacted object space samples yielded FPS of 292, 276, 283, 229, and 408 [S2, unofficial].
*   **Scaling:** Compaction and LBVH build times scale with the number of non-zero radius samples [S2, unofficial].
*   **Strengths:** Dramatically improves visual quality in regions that appear volumetric and transparent compared to OpenGL point rasterization, reducing artifacts even with slight camera movement [S2, unofficial].
*   **Limitations:** Server-side compaction performance is a bottleneck [S2, unofficial].
*   **When to use:** When remote volume rendering requires high visual quality in transparent/volumetric regions and the client supports real-time ray tracing [S1, S2, unofficial].
*   **When not to use:** When network bandwidth is severely constrained or the client lacks ray tracing hardware [S2, unofficial].

## Background
*   **Origin:** Based on the algorithm by Zellmann et al. (2012) for image-based remote real-time volume rendering [S2, unofficial].
*   **Development:** Augmented by switching from an image-based approach to an object-order approach based on real-time ray tracing [S1, unofficial].
*   **Usage:** Implemented using NVIDIA CUDA for rendering and C++ Boost Asio for network communication [S1, S2, unofficial].
*   **Testing:** Tested on NVIDIA RTX 2080 hardware [S2, unofficial].

## Sources
[S1] Augmenting Image Warping-Based Remote Volume Rendering with Ray Tracing, https://doi.org/10.48550/arxiv.2006.14726, fetched 2026-10-26 (unofficial)
[S2] Augmenting Image Warping-Based Remote Volume Rendering with Ray Tracing, https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.12568583.v1, fetched 2026-10-27 (unofficial)
