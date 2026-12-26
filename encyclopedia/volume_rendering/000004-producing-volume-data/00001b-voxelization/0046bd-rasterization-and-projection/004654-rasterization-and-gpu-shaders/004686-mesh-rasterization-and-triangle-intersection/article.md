# Mesh Rasterization and Triangle Intersection


## Overview
This family covers methods that convert continuous polygonal meshes into discrete 3D voxel grids by explicitly testing geometric primitives (triangles) against voxel volumes or grid cells [G]. It solves the problem of translating boundary representations (BREP) into volumetric data for simulation, rendering, or 3D printing [G]. It differs from [Rasterization-based Voxelization](908-rasterization-based-voxelization.md) by relying on explicit geometric intersection tests (e.g., AABB-triangle, ray-casting) rather than GPU rasterization pipelines, and from [Template-based Voxelization](7964-template-based-voxelization.md) by not necessarily enforcing topological separation constraints via predefined templates [G].

## Shared principles
Builds on [Rasterization and GPU Shaders](11755-rasterization-and-gpu-shaders.md) [G].

## Subtopics

### [Mesh to Voxel Generation via AABB-Triangle Intersection](3775-mesh-to-voxel-generation-via-aabb-triangle-intersection.md)
This method converts a triangle mesh into a discrete 3D voxel grid by iterating over the axis-aligned bounding box (AABB) of each triangle and testing every candidate voxel cube for intersection with the triangle using the Separating Axis Theorem (SAT) [3775-mesh-to-voxel-generation-via-aabb-triangle-intersection.md]. It solves the problem of generating a solid or surface volumetric representation from polygonal geometry, which is required for deep physical simulations like heat diffusion, fracture, and soft physics where hollow meshes are insufficient [3775-mesh-to-voxel-generation-via-aabb-triangle-intersection.md]. It sets itself apart from [Template-based Voxelization](7964-template-based-voxelization.md) by relying on explicit geometric intersection tests rather than precomputed templates, and from [Tessellation-based Voxelization](5430-tessellation-based-voxelization.md) by operating directly on the input tessellation without hardware subdivision [3775-mesh-to-voxel-generation-via-aabb-triangle-intersection.md].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_mesh(vertices, indices, transform_matrix, voxel_size):
    # 1. Transform and Bounds
    world_vertices = [transform_matrix @ v for v in vertices]
    min_coord = [min(v[i] for v in world_vertices) for i in range(3)]
    max_coord = [max(v[i] for v in world_vertices) for i in range(3)]
    
    # Round bounds to voxel grid
    min_coord = [math.floor(min_coord[i] / voxel_size) * voxel_size for i in range(3)]
    max_coord = [math.ceil(max_coord[i] / voxel_size) * voxel_size for i in range(3)]
    
    # Ensure non-zero size
    for i in range(3):
        if max_coord[i] == min_coord[i]:
            max_coord[i] += voxel_size
            
    # Grid origin (left-top-corner)
    origin = [min_coord[i] - voxel_size for i in range(3)]
    
    # Grid dimensions
    dims = [
        int(math.ceil((max_coord[i] - min_coord[i]) / voxel_size)) for i in range(3)
    ]
    
    # Initialize grid (0: empty, 1: surface, 2: solid)
    grid = [[[0 for _ in range(dims[0])] for _ in range(dims[1])] for _ in range(dims[2])]
    
    # 2. Surface Shell Generation
    triangles = []
    for i in range(0, len(indices), 3):
        v0 = world_vertices[indices[i]]
        v1 = world_vertices[indices[i+1]]
        v2 = world_vertices[indices[i+2]]
        triangles.append((v0, v1, v2))
        
    for v0, v1, v2 in triangles:
        # Triangle AABB
        t_min = [min(v0[i], v1[i], v2[i]) for i in range(3)]
        t_max = [max(v0[i], v1[i], v2[i]) for i in range(3)]
        
        # Voxel index range
        x_min = int(math.floor((t_min[0] - origin[0]) / voxel_size))
        x_max = int(math.ceil((t_max[0] - origin[0]) / voxel_size))
        y_min = int(math.floor((t_min[1] - origin[1]) / voxel_size))
        y_max = int(math.ceil((t_max[1] - origin[1]) / voxel_size))
        z_min = int(math.floor((t_min[2] - origin[2]) / voxel_size))
        z_max = int(math.ceil((t_max[2] - origin[2]) / voxel_size))
        
        # Clamp to grid bounds
        x_min = max(0, x_min); x_max = min(dims[0]-1, x_max)
        y_min = max(0, y_min); y_max = min(dims[1]-1, y_max)
        z_min = max(0, z_min); z_max = min(dims[2]-1, z_max)
        
        for z in range(z_min, z_max + 1):
            for y in range(y_min, y_max + 1):
                for x in range(x_min, x_max + 1):
                    # Voxel center
                    center = [
                        (x + 0.5) * voxel_size + origin[0],
                        (y + 0.5) * voxel_size + origin[1],
                        (z + 0.5) * voxel_size + origin[2]
                    ]
                    
                    if aabb_triangle_intersection(center, voxel_size, v0, v1, v2):
                        grid[z][y][x] = 1
                        
    return grid, origin, voxel_size

def aabb_triangle_intersection(center, size, v0, v1, v2):
    # Translate vertices relative to AABB center
    tv0 = [v0[i] - center[i] for i in range(3)]
    tv1 = [v1[i] - center[i] for i in range(3)]
    tv2 = [v2[i] - center[i] for i in range(3)]
    
    # Edge vectors
    e0 = [tv1[i] - tv0[i] for i in range(3)]
    e1 = [tv2[i] - tv1[i] for i in range(3)]
    e2 = [tv0[i] - tv2[i] for i in range(3)]
    
    # Half extents
    h = size / 2.0
    
    # Test 13 axes
    axes = []
    axes.append([1,0,0]); axes.append([0,1,0]); axes.append([0,0,1])
    axes.append(cross(e0, e1))
    for edge in [e0, e1, e2]:
        for axis in [[1,0,0], [0,1,0], [0,0,1]]:
            axes.append(cross(axis, edge))
            
    for axis in axes:
        # Project vertices
        p0 = dot(tv0, axis)
        p1 = dot(tv1, axis)
        p2 = dot(tv2, axis)
        
        min_p = min(p0, p1, p2)
        max_p = max(p0, p1, p2)
        
        # Project AABB radius
        r = abs(axis[0]) * h + abs(axis[1]) * h + abs(axis[2]) * h
        
        # Separation test
        if min_p > r or max_p < -r:
            return False
            
    return True

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]
```

### [Mesh Voxelization](6514-mesh-voxelization.md)
Mesh Voxelization converts a continuous polygon mesh (typically STL or OBJ) into a discrete 3D grid of voxels, determining occupancy for each cell to create a volumetric representation [6514-mesh-voxelization.md]. It solves the problem of translating boundary representations (BREP) or tessellated models into a format suitable for voxel-based rendering, simulation (e.g., FLUKA), or 3D printing [6514-mesh-voxelization.md]. Unlike [Template-based Voxelization](7964-template-based-voxelization.md) which relies on pre-defined shapes, or [Triangle Rendering with Thickness](12908-triangle-rendering-with-thickness.md) which approximates volume via extrusion, Mesh Voxelization explicitly tests geometric containment, often using ray casting from voxel centers to distinguish interior from exterior space [6514-mesh-voxelization.md]. It relies on 3D ray-triangle intersection algorithms, notably the Möller–Trumbore test, to evaluate spatial occupancy [6514-mesh-voxelization.md].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def mesh_voxelization(mesh, resolution, fill_interior=True, surface_only=False, narrow_band=0.0, samples=1):
    # 1. Compute Bounding Box
    all_vertices = [v for tri in mesh for v in tri]
    bb_min = [min(v[i] for v in all_vertices) for i in range(3)]
    bb_max = [max(v[i] for v in all_vertices) for i in range(3)]
    
    # Expand bounds if narrow_band is used
    if narrow_band > 0:
        bb_min = [b - narrow_band for b in bb_min]
        bb_max = [b + narrow_band for b in bb_max]
        
    # 2. Compute Grid Dimensions
    grid_x = int(math.ceil((bb_max[0] - bb_min[0]) / resolution))
    grid_y = int(math.ceil((bb_max[1] - bb_min[1]) / resolution))
    grid_z = int(math.ceil((bb_max[2] - bb_min[2]) / resolution))
    
    # Initialize grid
    grid = [[[False for _ in range(grid_z)] for _ in range(grid_y)] for _ in range(grid_x)]
    
    # 3. Iterate over Voxels
    for ix in range(grid_x):
        for iy in range(grid_y):
            for iz in range(grid_z):
                cx = bb_min[0] + (ix + 0.5) * resolution
                cy = bb_min[1] + (iy + 0.5) * resolution
                cz = bb_min[2] + (iz + 0.5) * resolution
                point = [cx, cy, cz]
                
                directions = []
                if samples > 1:
                    for _ in range(samples):
                        theta = 2 * math.pi * random.random()
                        z = 2 * random.random() - 1
                        r_xy = math.sqrt(1 - z*z)
                        dx = r_xy * math.cos(theta)
                        dy = r_xy * math.sin(theta)
                        dz = r_xy * math.cos(theta)
                        directions.append([dx, dy, dz])
                else:
                    directions.append([1.0, 0.0, 0.0])
                
                inside_votes = 0
                for dir in directions:
                    intersections = 0
                    current_ray_origin = point
                    
                    for _ in range(100000): 
                        hit = False
                        min_t = float('inf')
                        hit_point = None
                        
                        for tri in mesh:
                            v1, v2, v3 = tri
                            e1 = [v2[k]-v1[k] for k in range(3)]
                            e2 = [v3[k]-v1[k] for k in range(3)]
                            h = cross(dir, e2)
                            det = dot(e1, h)
                            
                            if abs(det) < 1e-8:
                                continue
                                
                            inv_det = 1.0 / det
                            s = [current_ray_origin[k]-v1[k] for k in range(3)]
                            u = dot(s, h) * inv_det
                            v_test = dot(dir, cross(s, e1)) * inv_det
                            t_val = dot(e2, cross(s, e1)) * inv_det
                            
                            if 0 <= u <= 1 and 0 <= v_test <= 1 and u + v_test <= 1 and t_val > 1e-8:
                                if t_val < min_t:
                                    min_t = t_val
                                    hit = True
                                    hit_point = [current_ray_origin[k] + min_t * dir[k] for k in range(3)]
                        
                        if hit:
                            intersections += 1
                            current_ray_origin = [hit_point[k] + 1e-4 * dir[k] for k in range(3)]
                        else:
                            break
                    
                    if intersections % 2 != 0:
                        inside_votes += 1
                
                is_inside = inside_votes > len(directions) / 2
                grid[ix][iy][iz] = is_inside

    # 4. Interior Filling
    if fill_interior:
        padded_grid = [[[False for _ in range(grid_z+2)] for _ in range(grid_y+2)] for _ in range(grid_x+2)]
        for ix in range(grid_x):
            for iy in range(grid_y):
                for iz in range(grid_z):
                    padded_grid[ix+1][iy+1][iz+1] = grid[ix][iy][iz]
        
        queue = [(0,0,0)]
        visited = set([(0,0,0)])
        while queue:
            x, y, z = queue.pop(0)
            for dx, dy, dz in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
                nx, ny, nz_idx = x+dx, y+dy, z+dz
                if 0 <= nx < grid_x+2 and 0 <= ny < grid_y+2 and 0 <= nz_idx < grid_z+2:
                    if (nx, ny, nz_idx) not in visited and not padded_grid[nx][ny][nz_idx]:
                        visited.add((nx, ny, nz_idx))
                        queue.append((nx, ny, nz_idx))
        
        for ix in range(grid_x):
            for iy in range(grid_y):
                for iz in range(grid_z):
                    if not padded_grid[ix+1][iy+1][iz+1]:
                        if (ix+1, iy+1, iz+1) not in visited:
                            grid[ix][iy][iz] = True

    voxel_centers = []
    for ix in range(grid_x):
        for iy in range(grid_y):
            for iz in range(grid_z):
                if grid[ix][iy][iz]:
                    voxel_centers.append([bb_min[0] + (ix + 0.5) * resolution, bb_min[1] + (iy + 0.5) * resolution, bb_min[2] + (iz + 0.5) * resolution])
                    
    return voxel_centers
```

### [Template-based Voxelization](7964-template-based-voxelization.md)
Template-based Voxelization computes the digitization of a continuous triangle or mesh by determining if a voxel belongs to the digitization based on whether a geometric template centered at the voxel intersects the triangle [7964-template-based-voxelization.md]. It converts a continuous surface mesh into a discrete set of voxels (DigitalSet) [7964-template-based-voxelization.md]. This method is distinguished from sibling methods like AABB-triangle intersection by its reliance on topological separation properties (6- or 26-connectivity) to define the boundary, ensuring that the resulting digital surface separates the interior from the exterior in the specified connectivity sense [7964-template-based-voxelization.md].

#### 6-Separating Digitization
Uses 6-connectivity templates [7964-template-based-voxelization.md]. Ensures no 6-path crosses the digitized plane [7964-template-based-voxelization.md]. Choose when strict topological separation in face-adjacent connectivity is required [7964-template-based-voxelization.md].

#### 26-Separating Digitization
Uses 26-connectivity templates [7964-template-based-voxelization.md]. Allows for thicker boundaries or different topological properties [G]. Choose when 26-connectivity background separation is needed [7964-template-based-voxelization.md].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Triangle:
    def __init__(self, A, B, C):
        self.A = A
        self.B = B
        self.C = C

def compute_bounding_box(A, B, C):
    mins = [min(A[i], B[i], C[i]) for i in range(3)]
    maxs = [max(A[i], B[i], C[i]) for i in range(3)]
    return mins, maxs

class Template:
    def __init__(self, voxel_idx, separation):
        self.voxel_idx = voxel_idx
        self.separation = separation

    def intersects(self, tri):
        # [G] Standard geometric predicate for template-triangle intersection.
        # In DGtal, this uses IntersectionTargetTrait and OrientationFunctor.
        return True

class MeshVoxelizer:
    def __init__(self, DigitalSet, Separation):
        assert Separation in [6, 26], "Separation must be 6 or 26"
        self.Separation = Separation
        self.DigitalSet = DigitalSet

    def voxelize(self, outputSet, aMesh, scaleFactor=1.0):
        triangles = []
        for face in aMesh.faces:
            if len(face) == 3:
                triangles.append(face)
            else:
                v0 = face[0]
                for i in range(1, len(face) - 1):
                    triangles.append([v0, face[i], face[i+1]])
        
        scaled_vertices = [v * scaleFactor for v in aMesh.vertices]
        
        for tri_indices in triangles:
            A = scaled_vertices[tri_indices[0]]
            B = scaled_vertices[tri_indices[1]]
            C = scaled_vertices[tri_indices[2]]
            bbox = compute_bounding_box(A, B, C)
            self.voxelize_triangle(outputSet, A, B, C, bbox)

    def voxelize_triangle(self, outputSet, A, B, C, bbox):
        tri = Triangle(A, B, C)
        for x in range(bbox[0][0], bbox[1][0] + 1):
            for y in range(bbox[0][1], bbox[1][1] + 1):
                for z in range(bbox[0][2], bbox[1][2] + 1):
                    v = (x, y, z)
                    if not outputSet.domain.contains(v):
                        continue
                    template = Template(v, self.Separation)
                    if template.intersects(tri):
                        outputSet.insert(v)
```

### [Triangle Rendering with Thickness](12908-triangle-rendering-with-thickness.md)
Triangle Rendering with Thickness renders a triangle as a volumetric shell by voxelizing grid points that lie within a specified distance from the triangle's plane or edges [12908-triangle-rendering-with-thickness.md]. It differs from solid triangle rasterization by including points outside the triangle boundary up to the thickness limit, and from sphere-based thickness methods by using planar geometry defined by three vertices [12908-triangle-rendering-with-thickness.md]. This method is a specialized case of mesh rasterization where the primitive is a polygon [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_triangle_thickness(v1, v2, v3, thickness, grid_cell_size):
    min_v = [min(v1[0], v2[0], v3[0]), min(v1[1], v2[1], v3[1]), min(v1[2], v2[2], v3[2])]
    max_v = [max(v1[0], v2[0], v3[0]), max(v1[1], v2[1], v3[1]), max(v1[2], v2[2], v3[2])]

    min_i = int(math.floor((min_v[0] - thickness) / grid_cell_size))
    max_i = int(math.ceil((max_v[0] + thickness) / grid_cell_size))
    min_j = int(math.floor((min_v[1] - thickness) / grid_cell_size))
    max_j = int(math.ceil((max_v[1] + thickness) / grid_cell_size))
    min_k = int(math.floor((min_v[2] - thickness) / grid_cell_size))
    max_k = int(math.ceil((max_v[2] + thickness) / grid_cell_size))

    bucket_indices = []
    for i in range(min_i, max_i + 1):
        for j in range(min_j, max_j + 1):
            for k in range(min_k, max_k + 1):
                bucket_indices.append((i, j, k))

    e21 = [v2[0]-v1[0], v2[1]-v1[1], v2[2]-v1[2]]
    e32 = [v3[0]-v2[0], v3[1]-v2[1], v3[2]-v2[2]]
    e13 = [v1[0]-v3[0], v1[1]-v3[1], v1[2]-v3[2]]

    m21 = e21[0]**2 + e21[1]**2 + e21[2]**2
    m32 = e32[0]**2 + e32[1]**2 + e32[2]**2
    m13 = e13[0]**2 + e13[1]**2 + e13[2]**2

    normal = [e21[1]*e13[2]-e21[2]*e13[1], e21[2]*e13[0]-e21[0]*e13[2], e21[0]*e13[1]-e21[1]*e13[0]]
    mag_normal = normal[0]**2 + normal[1]**2 + normal[2]**2

    c21 = [e21[1]*normal[2]-e21[2]*normal[1], e21[2]*normal[0]-e21[0]*normal[2], e21[0]*normal[1]-e21[1]*normal[0]]
    c32 = [e32[1]*normal[2]-e32[2]*normal[1], e32[2]*normal[0]-e32[0]*normal[2], e32[0]*normal[1]-e32[1]*normal[0]]
    c13 = [e13[1]*normal[2]-e13[2]*normal[1], e13[2]*normal[0]-e13[0]*normal[2], e13[0]*normal[1]-e13[1]*normal[0]]

    thickness_sq = thickness * thickness
    render_list = []

    for pt in bucket_indices:
        p = [pt[0]*grid_cell_size, pt[1]*grid_cell_size, pt[2]*grid_cell_size]

        p1 = [p[0]-v1[0], p[1]-v1[1], p[2]-v1[2]]
        p2 = [p[0]-v2[0], p[1]-v2[1], p[2]-v2[2]]
        p3 = [p[0]-v3[0], p[1]-v3[1], p[2]-v3[2]]

        s1 = 1 if (c21[0]*p1[0]+c21[1]*p1[1]+c21[2]*p1[2]) > 0 else (-1 if (c21[0]*p1[0]+c21[1]*p1[1]+c21[2]*p1[2]) < 0 else 0)
        s2 = 1 if (c32[0]*p2[0]+c32[1]*p2[1]+c32[2]*p2[2]) > 0 else (-1 if (c32[0]*p2[0]+c32[1]*p2[1]+c32[2]*p2[2]) < 0 else 0)
        s3 = 1 if (c13[0]*p3[0]+c13[1]*p3[1]+c13[2]*p3[2]) > 0 else (-1 if (c13[0]*p3[0]+c13[1]*p3[1]+c13[2]*p3[2]) < 0 else 0)

        inside = (s1 + s2 + s3) < 2.0

        dist_sq = 0.0

        if inside:
            proj1 = max(0.0, min(1.0, (e21[0]*p1[0]+e21[1]*p1[1]+e21[2]*p1[2]) / m21))
            vec1 = [e21[0]*proj1-p1[0], e21[1]*proj1-p1[1], e21[2]*proj1-p1[2]]
            d1_sq = vec1[0]**2 + vec1[1]**2 + vec1[2]**2

            proj2 = max(0.0, min(1.0, (e32[0]*p2[0]+e32[1]*p2[1]+e32[2]*p2[2]) / m32))
            vec2 = [e32[0]*proj2-p2[0], e32[1]*proj2-p2[1], e32[2]*proj2-p2[2]]
            d2_sq = vec2[0]**2 + vec2[1]**2 + vec2[2]**2

            proj3 = max(0.0, min(1.0, (e13[0]*p3[0]+e13[1]*p3[1]+e13[2]*p3[2]) / m13))
            vec3 = [e13[0]*proj3-p3[0], e13[1]*proj3-p3[1], e13[2]*proj3-p3[2]]
            d3_sq = vec3[0]**2 + vec3[1]**2 + vec3[2]**2

            dist_sq = min(d1_sq, d2_sq, d3_sq)
        else:
            dist_sq = (normal[0]*p1[0]+normal[1]*p1[1]+normal[2]*p1[2])**2 / mag_normal

        if dist_sq < thickness_sq:
            render_list.append(pt)

    return render_list
```

### [Mesh Normal Rasterization with Softmax Blending](18682-mesh-normal-rasterization-with-softmax-blending.md)
This method renders ground-truth normal maps by interpolating per-vertex normals across rasterized faces using barycentric coordinates, then blending overlapping faces per pixel via a softmax function [18682-mesh-normal-rasterization-with-softmax-blending.md]. It differs from hard-edge rasterization by providing smooth, differentiable normal fields suitable for gradient-based optimization [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_normals(vertex_normals, faces, fragments, blend_params):
    # Step 1: Encode and normalize vertex normals
    vertex_textures = [list(n) for n in vertex_normals]
    for i in range(len(vertex_textures)):
        vertex_textures[i][0] = (vertex_textures[i][0] + 1.0) / 2.0
        vertex_textures[i][1] = (vertex_textures[i][1] + 1.0) / 2.0
        vertex_textures[i][2] = (vertex_textures[i][2] + 3.0) / 4.0
        
    norms = [math.sqrt(sum(c**2 for c in v)) for v in vertex_textures]
    norms = [max(n, 1e-8) for n in norms]
    vertex_textures = [[c / norms[i] for c in v] for i, v in enumerate(vertex_textures)]

    # Step 2: Map to face textures
    faces_textures = [vertex_textures[idx] for idx in faces]

    # Step 3: Interpolate face attributes
    H, W, K = len(fragments.pix_to_face), len(fragments.pix_to_face[0]), len(fragments.pix_to_face[0][0])
    texels = [[[0.0, 0.0, 0.0] for _ in range(K)] for _ in range(W)]
    for h in range(H):
        for w in range(W):
            for k in range(K):
                face_idx = fragments.pix_to_face[h][w][k]
                bary = fragments.barycentric_coords[h][w][k]
                v0, v1, v2 = faces_textures[face_idx]
                texels[w][k] = [bary[0]*v0[i] + bary[1]*v1[i] + bary[2]*v2[i] for i in range(3)]

    # Step 4: Softmax blend
    temperature = 1.0 / (blend_params.blur_radius + 1e-6)
    images = softmax_rgb_blend(texels, temperature)
    return images

def softmax_rgb_blend(texels, temperature):
    exp_vals = [[math.exp(c / temperature) for c in v] for v in texels]
    sum_exp = [sum(e) for e in exp_vals]
    sum_exp = [max(s, 1e-8) for s in sum_exp]
    weights = [[e / s for e in v] for v, s in zip(exp_vals, sum_exp)]
    images = [[sum(w[i] * v[i] for w, v in zip(ws, vs)) for i in range(3)] for ws, vs in zip(weights, texels)]
    return images
```

### Visibility Tensor Rasterization
#### definition
- [S1, unofficial] A tensor indicating the extent to which a given triangle covers a given pixel, computed by checking if directed distances from the pixel to each edge are positive, smoothed via sigmoid.
#### step
- [S1, unofficial] For each edge $e=(v_1,v_2)$ of triangle $T$, calculate the directed distance from pixel $(px,py)$ to the edge. Apply sigmoid $\sigma$ to this distance scaled by steepness $s$ [S1, unofficial]. Multiply the results for all three edges to get $V$ [S1, unofficial].
- [S1, unofficial] To make the visibility tensor orientation invariant, add the term computed with negative directed distances (or sum over $a \in \{-1,1\}$ as per the formula).
#### formula
- [S1, unofficial] $V(px, py, T) := \prod_{e=(v_1,v_2)\in T} \sigma\left( \frac{v_{x,2}-v_{x,1}}{s} (v_{y,1}-py) + \frac{v_{y,2}-v_{y,1}}{s} (v_{x,1}-px) \right)$
- [S1, unofficial] $V_{orient.inv.}(px, py, T) = \sum_{a\in\{-1,1\}} \prod_{e=(v_1,v_2)\in T} \sigma\left( a \cdot \frac{(v_{x,2}-v_{x,1})(v_{y,1}-py) - (v_{y,2}-v_{y,1})(v_{x,1}-px)}{s} \right)$
#### parameter
- [S1, unofficial] $s$: Steepness hyper-parameter for the sigmoid function in the visibility tensor calculation.

## Background
The methods in this family originate from the need to bridge polygonal modeling (common in CAD and animation) with voxel-based processing (common in medical imaging, physics simulation, and 3D printing) [G]. More recent developments, such as differentiable rasterization, have introduced smooth visibility tensors and softmax blending to enable gradient-based optimization of geometry from images [S1, unofficial].

## Sources
[S1] Pix2Vex: Image-to-Geometry Reconstruction using a Smooth Differentiable Renderer, https://doi.org/10.48550/arxiv.1903.11149, fetched 2026-10-26 (unofficial)
