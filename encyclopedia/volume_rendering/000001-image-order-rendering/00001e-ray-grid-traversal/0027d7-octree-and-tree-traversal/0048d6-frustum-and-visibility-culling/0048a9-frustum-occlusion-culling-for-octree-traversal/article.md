# Frustum-Occlusion Culling for Octree Traversal

Also called: Frustum-octant traversal, Voxel LOD selection, Voxel LOD selection via Frustum Culling, Voxel Rasterization via Frustum Culling and Instancing

## Overview
This method identifies a set of visible voxels from an octree by traversing the hierarchy against the camera's view frustum, automatically selecting the Level of Detail (LOD) based on screen projection size [S1, unofficial]. It differs from sibling methods by explicitly coupling frustum intersection with a projected-area termination criterion to drive LOD, and by outputting a buffer of voxel instances for subsequent hardware instancing rasterization rather than rendering directly during traversal [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Camera view frustum; octree hierarchy (root node, occupied nodes, global axis-aligned bounding box); screen resolution [S1, unofficial].
- **Output:** A buffer of voxel instances, each containing `position` and `size` attributes [S1, unofficial].

**Data Structures:**
- **Octree Node:** Contains an occupancy mask and child pointers [S1, unofficial]. For compact breadth-first storage, a single 8-bit mask per node suffices [S1, unofficial].
- **Voxel Instance Buffer:** A list of structures holding `position` (3D center) and `size` (side length) [S1, unofficial]. These attributes are determined implicitly during traversal using the known global AABB [S1, unofficial].

**Canonical Voxel Template:**
The geometric primitive is a cube with extreme vertices at $c_{min} = (-1, -1, -1)$ and $c_{max} = (+1, +1, +1)$ [S1, unofficial]. This template is transformed by instance position and size during rasterization [S1, unofficial].

**Algorithm Steps:**
1. **Initialize Traversal:** Begin at the root octant [S1, unofficial].
2. **Frustum Intersection Test:** Check if the current octant intersects the view frustum [S1, unofficial]. For efficiency, implement this as a frustum-sphere intersection where the sphere's diameter equals the octant's diagonal [S1, unofficial].
3. **LOD Termination Criterion:** Calculate the projected area of the octant on the screen [S1, unofficial]. If the projected area is less than the area of a single pixel, halt traversal for this branch and append the voxel to the buffer [S1, unofficial].
4. **Recurse or Append:** If the octant intersects the frustum and passes the LOD criterion, recurse into each occupied child [S1, unofficial]. If no subdivisions remain, append the current voxel to the buffer [S1, unofficial].
5. **Rasterization:** Once traversal completes, rasterize the buffered voxels using hardware instancing methods (Geometry Shader, uniform buffer, hardware instancing texture buffer, or pipeline vertex buffer) with the canonical cube template [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def frustum_occlusion_cull_octree(root_octant, frustum_planes, global_aabb, screen_resolution):
    """
    Traverses an octree to collect visible voxel instances for rasterization.
    Args:
        root_octant: Root node of the octree.
        frustum_planes: List of 6 tuples (plane_normal, plane_dist) defining the view frustum.
        global_aabb: Axis-aligned bounding box of the entire octree.
        screen_resolution: Tuple (width, height) in pixels.
    Returns:
        voxel_buffer: List of dicts with 'position' and 'size'.
    """
    voxel_buffer = []

    def sphere_intersects_frustum(center, radius, planes):
        for normal, dist in planes:
            if dot(center, normal) - dist < -radius:
                return False
        return True

    def projected_area_2d(center, side_length, camera_matrix):
        corners = []
        half = side_length * 0.5
        for dx in [-1, 1]:
            for dy in [-1, 1]:
                for dz in [-1, 1]:
                    corners.append(center + vec3(dx, dy, dz) * half)
        screen_pts = [camera_matrix * c for c in corners]
        min_x = min(p.x for p in screen_pts)
        max_x = max(p.x for p in screen_pts)
        min_y = min(p.y for p in screen_pts)
        max_y = max(p.y for p in screen_pts)
        return max(0.0, (max_x - min_x) * (max_y - min_y))

    def traverse(octant, current_aabb):
        center = current_aabb.center()
        diagonal = current_aabb.diagonal_length()
        radius = diagonal * 0.5

        if not sphere_intersects_frustum(center, radius, frustum_planes):
            return

        proj_area = projected_area_2d(center, current_aabb.side_length(), camera_matrix)
        if proj_area < 1.0:
            voxel_buffer.append({'position': center, 'size': current_aabb.side_length()})
            return

        if octant.has_children():
            child_side = current_aabb.side_length() * 0.5
            for i in range(8):
                if octant.is_occupied(i):
                    offset = current_aabb.offset_for_child(i)
                    child_center = center + offset
                    child_aabb = AABB(child_center - child_side * 0.5, child_side)
                    traverse(octant.children[i], child_aabb)
        else:
            voxel_buffer.append({'position': center, 'size': current_aabb.side_length()})

    traverse(root_octant, global_aabb)
    return voxel_buffer
```

**Parameters:**
- **LOD Threshold:** Projected area < 1 pixel area [S1, unofficial].
- **Sphere Approximation:** Diameter of sphere = diagonal of octant AABB [S1, unofficial].
- **Voxel Template:** Cube from $(-1,-1,-1)$ to $(+1,+1,+1)$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Numeric Precision:** High subdivision levels can introduce numeric precision problems [S1, unofficial].
- **Excessive Subdivisions:** Deep trees may allocate many nodes for few actual leaf octants, but rendering rarely benefits from extreme subdivisions because LOD traversal halts at coarser levels based on screen-projection size [S1, unofficial].
- **Empty Octants:** Traversal only visits occupied octants, skipping empty branches [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Time:** Dominated by octree traversal and frustum-sphere intersection tests; early termination based on LOD criteria reduces visited nodes [S1, unofficial].
- **Memory:** Requires storage for the octree and the voxel instance buffer; buffer size scales with visible voxels at the selected LOD [S1, unofficial].

**Measured Performance:**
- **Hardware:** Intel Core i5-2540M, NVIDIA Quadro 3000M, Windows 7, OpenGL/GLSL 4.2 [S1, unofficial].
- **Resolution:** 1920x1280 pixels, with 25% to 85% of pixels covered by shaded fragments [S1, unofficial].
- **Voxel Rendering Times (ms) for 'basketball' dataset at octree depth 10:** Geometry Shader 3.454, Uniform Buffer 2.549, Hardware Texture Buffer 2.773, Instancing Vertex Buffer 5.599 [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Automatic LOD selection based on screen projection; efficient frustum culling using sphere approximations; flexible rasterization via hardware instancing [S1, unofficial].
- **Limitations:** Geometry Shader is the slowest method for voxel rasterization (unlike surfel rendering) due to the voxel cube's geometric complexity; regular vertex buffers are the slowest among buffering strategies [S1, unofficial].

**When to Use:**
- Suitable for rendering large-scale voxel data where LOD is important and hardware instancing is available [S1, unofficial].
- Best used when uniform buffers are available, as they yield the fastest performance among tested instancing methods [S1, unofficial].

**When Not to Use:**
- Avoid if the Geometry Shader is the only available instancing method, as it is significantly slower for voxels [S1, unofficial].
- Not ideal for scenes requiring extremely deep octree subdivisions due to precision issues and potential over-allocation [S1, unofficial].

## Background
This method is described in the paper "Hardware-accelerated geometry instancing for surfel and voxel rendering of scanned 4d media" [S1, unofficial]. It is part of a framework for rendering scanned 4D media, combining octree-based LOD selection with hardware instancing techniques [S1, unofficial]. The approach was tested on datasets such as 'basketball' and 'soccer' [S1, unofficial].

## Sources
[S1] Hardware-accelerated geometry instancing for surfel and voxel rendering of scanned 4d media, http://133.5.19.150/papers/2010_2013/1-1-36.pdf, fetched 2026-10-31 (unofficial)
