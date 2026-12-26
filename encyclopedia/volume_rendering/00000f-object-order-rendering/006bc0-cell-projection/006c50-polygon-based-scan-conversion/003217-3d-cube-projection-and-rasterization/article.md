# 3D Cube Projection and Rasterization

Also called: 3D Box Rasterization, 3D Cube Face Projection and Rasterization, Perspective Cube Drawing, Software 3D Cube Face Projection & Rasterization

## Overview
3D Cube Projection and Rasterization is a software rendering technique that transforms the vertices of a 3D voxel cube into 2D screen coordinates using perspective projection and rasterizes the visible faces as filled polygons [S1, unofficial]. It solves the problem of displaying volumetric data by decomposing the volume into individual cube primitives and projecting their planar faces onto the screen [S1, unofficial]. It differs from hardware rasterization by performing all transformation and projection in software, and from standard raycasting by rasterizing explicit polygonal faces of blocks rather than casting rays per pixel [S1, unofficial].

## How it works
**Inputs:**
- Cube center position $(x, y, z)$ in world space [S1, unofficial].
- Cube dimensions: `width`, `height`, `depth` [S1, unofficial].
- Rotation angles in radians: $x\_rad, y\_rad, z\_rad$ (camera/view rotation) and $x\_rad\_translate, y\_rad\_translate, z\_rad\_translate$ (object orientation) [S1, unofficial].
- Screen dimensions: `window_width`, `window_height` [S1, unofficial].
- Field of View scale factor: $FOV$ [S1, unofficial].
- Face color [S1, unofficial].

**Outputs:**
- 2D screen coordinates for the four vertices of each visible face [S1, unofficial].
- Rasterized filled polygon on the screen buffer [S1, unofficial].

**Data Structures:**
- Vertices: List of 4 tuples $(x_i, y_i, z_i)$ representing the transformed world-space coordinates of the face corners [S1, unofficial].
- Screen Points: List of 2 tuples $(sx_i, sy_i)$ representing the projected screen coordinates [S1, unofficial].

**Steps:**
1. **Define Local Vertices:** For the target face, define the 4 corner vertices in local object space relative to the cube center [S1, unofficial]. The coordinates depend on the face orientation and are combinations of $\pm width/2, \pm height/2, \pm depth/2$ [S1, unofficial].
2. **Transform Vertices:** For each of the 4 vertices, apply a sequence of transformations to convert from local space to screen space [S1, unofficial]. The transformation order is:
    a. Translate by half-dimensions to center the cube at the origin [S1, unofficial].
    b. Rotate around Z by $z\_rad\_translate$ [S1, unofficial].
    c. Rotate around Y by $y\_rad\_translate$ [S1, unofficial].
    d. Rotate around X by $x\_rad\_translate$ [S1, unofficial].
    e. Translate by the cube's world position $(x, y, z)$ [S1, unofficial].
    f. Rotate around Z by $z\_rad$ [S1, unofficial].
    g. Rotate around Y by $y\_rad$ [S1, unofficial].
    h. Rotate around X by $x\_rad$ [S1, unofficial].
    Extract the resulting $(x_i, y_i, z_i)$ for each vertex $i=1..4$ [S1, unofficial].
3. **Distance Culling:** If the cube's position $(x,y,z)$ exceeds a predefined far distance threshold, skip drawing the cube entirely [S1, unofficial].
4. **Visibility Check (Culling):** Check if all 4 vertices are in front of the camera [S1, unofficial]. If $z_i \le 0$ for any vertex, the face is behind or on the camera plane and is culled (not drawn) [S1, unofficial].
5. **Perspective Projection:** Project each visible vertex to 2D screen coordinates using:
   $$sx_i = \frac{x_i}{z_i} \cdot FOV + \frac{window\_width}{2}$$
   $$sy_i = \frac{y_i}{z_i} \cdot FOV + \frac{window\_height}{2}$$
   [S1, unofficial].
6. **Rasterization:** Draw the projected quadrilateral as a filled polygon using the specified color [S1, unofficial].

**Formulas:**
- **Rotation Matrices:**
  $$R_z(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix}$$
  $$R_y(\theta) = \begin{bmatrix} \cos\theta & 0 & \sin\theta \\ 0 & 1 & 0 \\ -\sin\theta & 0 & \cos\theta \end{bmatrix}$$
  $$R_x(\theta) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\theta & -\sin\theta \\ 0 & \sin\theta & \cos\theta \end{bmatrix}$$
  [S1, unofficial].
- **Composite Transformation:** The total transformation for a vertex $\mathbf{v}$ is applied sequentially as described in Step 2 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rotate_z(v, theta):
    c, s = math.cos(theta), math.sin(theta)
    return (v[0]*c - v[1]*s, v[0]*s + v[1]*c, v[2])

def rotate_y(v, theta):
    c, s = math.cos(theta), math.sin(theta)
    return (v[0]*c + v[2]*s, v[1], -v[0]*s + v[2]*c)

def rotate_x(v, theta):
    c, s = math.cos(theta), math.sin(theta)
    return (v[0], v[1]*c - v[2]*s, v[1]*s + v[2]*c)

def transform_vertex(v_local, x, y, z, x_rad, y_rad, z_rad, x_rad_translate, y_rad_translate, z_rad_translate):
    v = v_local
    v = rotate_z(v, z_rad_translate)
    v = rotate_y(v, y_rad_translate)
    v = rotate_x(v, x_rad_translate)
    v = (v[0] + x, v[1] + y, v[2] + z)
    v = rotate_z(v, z_rad)
    v = rotate_y(v, y_rad)
    v = rotate_x(v, x_rad)
    return v

def project_vertex(v_world, FOV, window_width, window_height):
    x, y, z = v_world
    if z <= 0:
        return None
    sx = (x / z) * FOV + (window_width / 2)
    sy = (y / z) * FOV + (window_height / 2)
    return (sx, sy)

def fill_convex_polygon(points, color):
    # Standard scan-line fill for a convex quadrilateral [G]
    if len(points) != 4:
        return
    points = sorted(points, key=lambda p: p[1])
    y_min, y_max = points[0][1], points[3][1]
    for y_scan in range(int(y_min), int(y_max) + 1):
        intersections = []
        for i in range(4):
            p1 = points[i]
            p2 = points[(i + 1) % 4]
            if (p1[1] <= y_scan < p2[1]) or (p2[1] <= y_scan < p1[1]):
                x_int = p1[0] + (y_scan - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1])
                intersections.append(x_int)
        intersections.sort()
        for j in range(0, len(intersections) - 1, 2):
            for x in range(int(intersections[j]), int(intersections[j+1]) + 1):
                # Pixel write operation [G]
                pass

def draw_cube_face(face_vertices_local, x, y, z, width, height, depth, x_rad, y_rad, z_rad, 
                   x_rad_translate, y_rad_translate, z_rad_translate, FOV, window_width, window_height, color):
    screen_points = []
    for v_local in face_vertices_local:
        v_world = transform_vertex(v_local, x, y, z, x_rad, y_rad, z_rad, x_rad_translate, y_rad_translate, z_rad_translate)
        sp = project_vertex(v_world, FOV, window_width, window_height)
        if sp is None:
            return
        screen_points.append(sp)
    if len(screen_points) == 4:
        fill_convex_polygon(screen_points, color)
```

## Subtopics

### [2D Raycasting with Z-Buffering](8233-2d-raycasting-with-z-buffering.md)
A software rendering method that projects 3D voxel block surfaces onto a 2D screen using perspective projection and resolves depth using a per-pixel Z-buffer. It differs from standard raycasting by rasterizing explicit polygonal faces of blocks rather than casting rays per pixel, and from hardware rasterization by performing all depth testing and pixel writing in software.

### [Cube Map Rendering](16527-cube-map-rendering.md)
Cube Map Rendering projects a 3D scene onto the six faces of a surrounding cube to render environment maps or volumetric data. It decouples scene projection from screen-space rasterization by leveraging the GPU's native cube map sampling hardware [G].

### [Front-Face Webcam Projection](18799-front-face-webcam-projection.md)
A method to project a 2D webcam video feed onto the front face of an 8x8x8 volumetric LED cube by averaging pixel colors in grid squares.

### [Cube Projection](20616-cube-projection.md)
Cube projection is a rasterization technique used in neural scene rendering to represent 3D point cloud regions corresponding to neural descriptors, contrasting with direct plane projection methods like NPBG. It solves the problem of invalid values (holes) in neural descriptors caused by sparse point clouds by mapping a 3D world point to a cube region rather than a single 2D projection. This approach is distinct from its siblings [2D Raycasting with Z-Buffering](8233-2d-raycasting-with-z-buffering.md), [Cube Map Rendering](16527-cube-map-rendering.md), and [Front-Face Webcam Projection](18799-front-face-webcam-projection.md) by explicitly modeling the spatial extent of a point as a volumetric cube in the descriptor space to mitigate sparsity artifacts.

## Operating characteristics
- **Time Complexity:** Proportional to the number of polygons (faces) remaining after culling [S1, unofficial].
- **Memory Complexity:** Low, as it processes one face at a time and does not require a global Z-buffer for the entire volume [S1, unofficial].
- **Strengths:** Simple implementation, suitable for software rendering environments without hardware acceleration [S1, unofficial].
- **Limitations:** No depth sorting between overlapping cubes is mentioned in the basic implementation, which may lead to incorrect rendering if cubes overlap [S1, unofficial].

## Background
This method is derived from a Python-based voxel rendering engine implementation [S1, unofficial]. It is used in software rendering contexts where explicit control over the projection and rasterization of voxel cubes is required [S1, unofficial].

## Sources
[S1] anb2473/Python-Voxel-Rendering-Engine, https://github.com/anb2473/Python-Voxel-Rendering-Engine, fetched 2026-10-27 (unofficial)
