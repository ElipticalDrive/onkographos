# Rhombic Dodecahedron Ray Marching

Also called: Rhombic Dodecahedron Voxel Ray Marching

## Overview
A shader-based voxel rendering technique that uses signed distance functions (SDFs) to ray march through a scene composed of rhombic dodecahedron primitives [S1, unofficial]. It solves the problem of rendering voxel data with smooth, continuous geometry while maintaining perfect space tessellation, distinguishing itself from cubic voxel methods by using a shape that fills 3D space without gaps [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Fragment coordinates (`gl_FragCoord`), camera parameters (rotation matrix, position, focal length, screen dimensions), scene data (array of up to 100 `Voxel` structs, count), lighting parameters (directional lights, material properties), and rendering constants (`epsilon`, `farPlane`, `voxelSize`, `CONTOUR_WIDTH`).
*   **Output:** Final pixel color.

**Data Structures:**
*   `Voxel`: Contains `vec3 Position` and `int MaterialIndex`.
*   `Material`: Contains `vec3 Albedo`, `float Ambiant`, `float Diffuse`, `float Specular`, `float Shininess`.
*   `SceneSamplePayLoad`: Contains `float distToScene`, `Voxel closestVoxel`, `bool isCursorClosest`.
*   `RayPayLoad`: Contains `bool hitScene`, `bool hitCursor`, `Voxel hitVoxel`, `vec3 hitPosition`, `vec3 normal`, `float minDistToScene`, `float marchedDistance`.

**Step 1: Ray Generation**
Calculate the ray direction from the fragment coordinate.
1.  Convert `gl_FragCoord.xy` to normalized device coordinates (NDC) $x, y \in [-1, 1]$.
2.  Adjust aspect ratio: if `screenWidth > screenHeight`, scale $x$ by `screenWidth / screenHeight`; if `screenHeight > screenWidth`, scale $y$ by `screenHeight / screenWidth`.
3.  Set $z = \text{focalLength}$.
4.  Transform the vector $(x, y, z)$ by the `cameraRotation` matrix.
5.  Normalize the resulting vector to get `rayDirection`.

**Step 2: Signed Distance Function (SDF) Calculation**
For a given voxel and point $\mathbf{p}$, calculate the distance to the rhombic dodecahedron surface.
1.  Translate position: $\mathbf{p}' = \mathbf{p} - \text{voxel.Position}$.
2.  Apply symmetry to reduce the calculation domain:
    $$ \mathbf{p}'' = (\left| p'_x \right|, \text{sign}(p'_z) p'_y, \left| p'_z \right|) $$
3.  Calculate distances to the 5 unique face planes using dot products with specific normal vectors $\mathbf{n}_i$ and subtract `voxelSize`:
    $$ d_i = \mathbf{n}_i \cdot \mathbf{p}'' - \text{voxelSize} $$
    The normals are:
    *   $\mathbf{n}_a = (1, 0, 0)$
    *   $\mathbf{n}_b = (0.5, 0, \sqrt{3}/2)$
    *   $\mathbf{n}_c = (0, -\sqrt{2}/\sqrt{3}, 1/\sqrt{3})$
    *   $\mathbf{n}_d = (0.5, \sqrt{2}/\sqrt{3}, \sqrt{3}/6)$
    *   $\mathbf{n}_e = (0.5, -\sqrt{2}/\sqrt{3}, -\sqrt{3}/6)$
4.  Return the maximum of these distances: $d = \max(d_a, d_b, d_c, d_d, d_e)$.
    *   Note: This is an approximation; it is not exact at solid vertices but saves computation time [S1, unofficial].

**Step 3: Normal Calculation**
Compute the surface normal using central differences with step size `epsilon`.
$$ \mathbf{n} = \frac{1}{2\epsilon} \begin{bmatrix} SDF(\mathbf{p} + \epsilon\mathbf{x}) - SDF(\mathbf{p} - \epsilon\mathbf{x}) \\ SDF(\mathbf{p} + \epsilon\mathbf{y}) - SDF(\mathbf{p} - \epsilon\mathbf{y}) \\ SDF(\mathbf{p} + \epsilon\mathbf{z}) - SDF(\mathbf{p} - \epsilon\mathbf{z}) \end{bmatrix} $$
Normalize $\mathbf{n}$.

**Step 4: Closest Object Search**
Iterate through all voxels to find the closest one to the current marching position.
1.  Initialize `minDist` to `farPlane`.
2.  For each voxel $i$ from $0$ to `voxelsCount` - 1:
    *   Calculate $d = SDF(\text{voxels}[i], \text{position})$.
    *   If $d < \text{minDist}$, update `minDist` = $d$ and store voxel index.
3.  If `considerCursor` is true, calculate distance to `cursorVoxel`:
    *   $d_{cursor} = SDF(\text{cursorVoxel}, \text{position}) - 0.05$.
    *   The offset $-0.05$ makes the cursor visually larger than other voxels [S1, unofficial].
    *   If $d_{cursor} < \text{minDist}$, update `minDist`, store `cursorVoxel`, and set `isCursorClosest` = true.

**Step 5: Ray Marching Loop**
1.  Initialize `position` to camera origin, `marchedDistance` = 0, `hitScene` = false.
2.  Loop up to 100 times:
    *   Call `GetClosestObject(position, considerCursor)` to get `minDist` and `closestVoxel`.
    *   If `minDist` < `epsilon`:
        *   Hit detected. Set `hitScene` = true.
        *   Set `hitPosition` = `position`.
        *   Set `normal` = `Normal(closestVoxel, position)`.
        *   Set `hitCursor` = `isCursorClosest`.
        *   Break loop.
    *   Advance position: `position` += `rayDirection` * `minDist`.
    *   `marchedDistance` += `minDist`.
    *   If `marchedDistance` > `farPlane`:
        *   Break loop (scene not hit).
3.  If `hitCursor` is true and the ray hit the cursor:
    *   Continue marching from `hitPosition` with `considerCursor` = false to find the background object behind the cursor.
    *   Mix the cursor color with the background hit color using a factor of 0.6 [S1, unofficial].

**Step 6: Lighting and Shading**
1.  Calculate ambient color: $\mathbf{C}_{amb} = \text{Albedo} \times \text{Ambient}$.
2.  For each directional light:
    *   Cast a shadow ray from `hitPosition` - $2 \times \epsilon \times \text{lightDirection}$ towards the light [S1, unofficial]. The offset avoids shadow acne.
    *   If the shadow ray hits a voxel, the point is in shadow.
    *   If not in shadow, add Phong illumination:
        $$ \mathbf{L} = \text{Diffuse} \max(0, \mathbf{n} \cdot -\mathbf{l}) + \text{Specular} \max(0, \mathbf{v} \cdot \mathbf{r})^{\text{Shininess}} $$
        where $\mathbf{l}$ is light direction, $\mathbf{v}$ is view direction ($-\text{rayDirection}$), and $\mathbf{r} = 2(\mathbf{n} \cdot -\mathbf{l})\mathbf{n} + \mathbf{l}$ is the reflection vector.
3.  Combine ambient and diffuse/specular contributions.
4.  Apply contour highlighting: If `minDistToScene` < `CONTOUR_WIDTH` (0.05), mix black with the sky color based on the distance [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
CONTOUR_WIDTH = 0.05
SQRT2 = 1.4142135623
SQRT3 = 1.7320508075

def normalize(v):
    return v / math.sqrt(sum(c*c for c in v))

def dot(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))

def vec3(x, y, z):
    return (x, y, z)

def abs_vec(v):
    return (abs(v[0]), abs(v[1]), abs(v[2]))

def sign(x):
    return 1.0 if x >= 0 else -1.0

def Sdf(voxel_pos, voxel_size, position):
    # Translate
    p = (position[0] - voxel_pos[0], position[1] - voxel_pos[1], position[2] - voxel_pos[2])
    
    # Symmetry
    p = (abs(p[0]), sign(p[2]) * p[1], abs(p[2]))
    
    # Face normals
    n_a = vec3(1.0, 0.0, 0.0)
    n_b = vec3(0.5, 0.0, SQRT3 / 2.0)
    n_c = vec3(0.0, -SQRT2 / SQRT3, 1.0 / SQRT3)
    n_d = vec3(0.5, SQRT2 / SQRT3, SQRT3 / 6.0)
    n_e = vec3(0.5, -SQRT2 / SQRT3, -SQRT3 / 6.0)
    
    # Distances
    d_a = dot(n_a, p) - voxel_size
    d_b = dot(n_b, p) - voxel_size
    d_c = dot(n_c, p) - voxel_size
    d_d = dot(n_d, p) - voxel_size
    d_e = dot(n_e, p) - voxel_size
    
    return max(d_a, d_b, d_c, d_d, d_e)

def Normal(voxel_pos, voxel_size, position, epsilon):
    # Central differences
    dx = Sdf(voxel_pos, voxel_size, (position[0]+epsilon, position[1], position[2])) - Sdf(voxel_pos, voxel_size, (position[0]-epsilon, position[1], position[2]))
    dy = Sdf(voxel_pos, voxel_size, (position[0], position[1]+epsilon, position[2])) - Sdf(voxel_pos, voxel_size, (position[0], position[1]-epsilon, position[2]))
    dz = Sdf(voxel_pos, voxel_size, (position[0], position[1], position[2]+epsilon)) - Sdf(voxel_pos, voxel_size, (position[0], position[1], position[2]-epsilon))
    
    n = normalize((dx, dy, dz))
    return n

def GetClosestObject(marching_pos, voxels, voxels_count, cursor_voxel, cursor_pos, voxel_size, far_plane, consider_cursor):
    min_dist = far_plane
    closest_voxel = None
    is_cursor_closest = False
    
    # Check voxels
    for i in range(voxels_count):
        v = voxels[i]
        dist = Sdf(v['Position'], voxel_size, marching_pos)
        if dist < min_dist:
            min_dist = dist
            closest_voxel = v
            
    # Check cursor
    if consider_cursor:
        # Offset cursor to make it visually larger
        dist_cursor = Sdf(cursor_pos, voxel_size, marching_pos) - 0.05
        if dist_cursor < min_dist:
            min_dist = dist_cursor
            closest_voxel = cursor_voxel
            is_cursor_closest = True
            
    return min_dist, closest_voxel, is_cursor_closest

def RayMarch(marching_pos, ray_dir, marched_dist, voxels, voxels_count, cursor_voxel, cursor_pos, voxel_size, far_plane, epsilon, consider_cursor):
    hit_scene = False
    hit_cursor = False
    hit_voxel = None
    hit_pos = None
    normal = None
    min_dist_to_scene = far_plane
    
    for _ in range(100):
        dist, closest_voxel, is_cursor = GetClosestObject(marching_pos, voxels, voxels_count, cursor_voxel, cursor_pos, voxel_size, far_plane, consider_cursor)
        
        if dist < epsilon:
            hit_scene = True
            hit_cursor = is_cursor
            hit_voxel = closest_voxel
            hit_pos = marching_pos
            normal = Normal(closest_voxel['Position'], voxel_size, marching_pos, epsilon)
            break
            
        marching_pos = (marching_pos[0] + ray_dir[0]*dist, marching_pos[1] + ray_dir[1]*dist, marching_pos[2] + ray_dir[2]*dist)
        marched_dist += dist
        
        if marched_dist > far_plane:
            break
            
    return hit_scene, hit_cursor, hit_voxel, hit_pos, normal, min_dist_to_scene, marched_dist

def SampleScene(frag_coord, camera_rot, camera_pos, focal_len, screen_w, screen_h, voxels, voxels_count, cursor_voxel, cursor_pos, voxel_size, far_plane, epsilon, materials, directional_light, secondary_directional_light):
    # Ray Generation
    x = 2 * frag_coord[0] - 1.0
    y = 2 * frag_coord[1] - 1.0
    
    if screen_w > screen_h:
        x *= screen_w / screen_h
    elif screen_h > screen_w:
        y *= screen_h / screen_w
        
    z = focal_len
    ray = (x, y, z)
    
    # Apply camera rotation (simplified matrix-vector mult)
    # Assuming camera_rot is a 3x3 matrix stored as list of lists or similar
    # For this pseudocode, we assume a function apply_rotation exists or inline it
    # Here we just denote the transformation
    ray = apply_rotation(camera_rot, ray)
    ray_dir = normalize(ray)
    
    # Initial March
    hit_scene, hit_cursor, hit_voxel, hit_pos, normal, min_dist, marched_dist = RayMarch(
        camera_pos, ray_dir, 0.0, voxels, voxels_count, cursor_voxel, cursor_pos, voxel_size, far_plane, epsilon, True
    )
    
    if not hit_scene:
        # Sky color calculation
        sky_color = (0.0, 0.0, 0.0) # Placeholder for sky logic
        return sky_color
        
    # Lighting
    mat = materials[hit_voxel['MaterialIndex']]
    color = (mat['Albedo'][0]*mat['Ambient'], mat['Albedo'][1]*mat['Ambient'], mat['Albedo'][2]*mat['Ambient'])
    
    # Shadows
    use_shadows = True
    shadowed_by_light1 = False
    shadowed_by_light2 = False
    
    if use_shadows:
        # Shadow ray for directional light
        start_pos = (hit_pos[0] - 2*epsilon*directional_light[0], hit_pos[1] - 2*epsilon*directional_light[1], hit_pos[2] - 2*epsilon*directional_light[2])
        h1, _, _, _, _, _, _ = RayMarch(start_pos, (-directional_light[0], -directional_light[1], -directional_light[2]), marched_dist, voxels, voxels_count, cursor_voxel, cursor_pos, voxel_size, far_plane, epsilon, False)
        if h1: shadowed_by_light1 = True
        
        # Shadow ray for secondary light
        start_pos2 = (hit_pos[0] - 2*epsilon*secondary_directional_light[0], hit_pos[1] - 2*epsilon*secondary_directional_light[1], hit_pos[2] - 2*epsilon*secondary_directional_light[2])
        h2, _, _, _, _, _, _ = RayMarch(start_pos2, (-secondary_directional_light[0], -secondary_directional_light[1], -secondary_directional_light[2]), marched_dist, voxels, voxels_count, cursor_voxel, cursor_pos, voxel_size, far_plane, epsilon, False)
        if h2: shadowed_by_light2 = True
        
    # Phong Illumination
    view_dir = (-ray_dir[0], -ray_dir[1], -ray_dir[2])
    
    if not use_shadows or not shadowed_by_light1:
        l = directional_light
        r = (2*dot(normal, (-l[0], -l[1], -l[2]))*normal[0] + l[0], 2*dot(normal, (-l[0], -l[1], -l[2]))*normal[1] + l[1], 2*dot(normal, (-l[0], -l[1], -l[2]))*normal[2] + l[2])
        diff = max(0, dot(normal, (-l[0], -l[1], -l[2])))
        spec = max(0, dot(view_dir, r)) ** mat['Shininess']
        color = (color[0] + mat['Diffuse']*diff + mat['Specular']*spec, color[1] + mat['Diffuse']*diff + mat['Specular']*spec, color[2] + mat['Diffuse']*diff + mat['Specular']*spec)
        
    if not use_shadows or not shadowed_by_light2:
        l = secondary_directional_light
        r = (2*dot(normal, (-l[0], -l[1], -l[2]))*normal[0] + l[0], 2*dot(normal, (-l[0], -l[1], -l[2]))*normal[1] + l[1], 2*dot(normal, (-l[0], -l[1], -l[2]))*normal[2] + l[2])
        diff = max(0, dot(normal, (-l[0], -l[1], -l[2])))
        spec = max(0, dot(view_dir, r)) ** mat['Shininess']
        color = (color[0] + mat['Diffuse']*diff + mat['Specular']*spec, color[1] + mat['Diffuse']*diff + mat['Specular']*spec, color[2] + mat['Diffuse']*diff + mat['Specular']*spec)
        
    # Cursor Transparency
    if hit_cursor:
        # Continue marching behind cursor
        h_bg, _, hit_bg_voxel, hit_bg_pos, _, _, _ = RayMarch(hit_pos, ray_dir, marched_dist, voxels, voxels_count, cursor_voxel, cursor_pos, voxel_size, far_plane, epsilon, False)
        if h_bg:
            bg_mat = materials[hit_bg_voxel['MaterialIndex']]
            # Simplified background color calculation (reusing logic or assuming sky)
            bg_color = (bg_mat['Albedo'][0]*bg_mat['Ambient'], bg_mat['Albedo'][1]*bg_mat['Ambient'], bg_mat['Albedo'][2]*bg_mat['Ambient'])
            # Mix with factor 0.6
            color = (0.6*color[0] + 0.4*bg_color[0], 0.6*color[1] + 0.4*bg_color[1], 0.6*color[2] + 0.4*bg_color[2])
            
    # Contour Highlighting
    if min_dist < CONTOUR_WIDTH:
        # Mix black with sky color (assuming sky color is derived from ray direction)
        sky_color = (0.0, 0.0, 0.0) # Placeholder
        # Implementation detail: mix black with sky based on distance
        # This part is vague in source, assuming simple blend
        pass 
        
    return color
```

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of voxels (max 100 in the source) and $M$ is the number of ray march steps (100). Since $N$ is small and fixed, it is effectively $O(M)$.
*   **Memory Complexity:** $O(N)$ for storing voxel data.
*   **Performance:** The source notes that the approximate SDF saves computation time compared to an exact distance calculation at vertices [S1, unofficial].
*   **Strengths:** Perfect space tessellation with rhombic dodecahedrons; simple implementation in shaders; supports cursor interaction.
*   **Limitations:** Limited to small scenes (max 100 voxels in the example); approximate SDF is not exact at vertices; no spatial acceleration structure (brute-force search over all voxels).

## Background
This method originates from an unofficial shader-based voxel rendering engine by selimbat, published on GitHub [S1, unofficial]. It demonstrates the use of rhombic dodecahedrons as voxels because they tessellate 3D space perfectly, unlike cubes which leave gaps if not aligned, or other shapes that don't fill space. The implementation is designed for real-time rendering via fragment shaders.

## Sources
[S1] selimbat/r_dodeca_vox_builder, https://github.com/selimbat/r_dodeca_vox_builder, fetched 2026-11-05 (unofficial)
