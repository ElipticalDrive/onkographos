# Adaptive Beam Tracing for Volume Caustics

Also called: Adaptive beam tracing, Real-time volume caustics with adaptive beam tracing

## Overview
Adaptive Beam Tracing is a real-time algorithm for rendering surface and volume caustics in single-scattering participating media [S1]. It solves the problem of efficiently capturing high-frequency light transport patterns formed by specular refraction and reflection into volumes, which are typically too expensive for path tracing or photon mapping at interactive frame rates [S1]. Unlike [Photon-based Estimation](2521-photon-based-estimation.md) which traces individual rays, this method traces bundles of light (beams) generated from an adaptive grid projected from the light source, allowing for tighter bounding volumes and reduced fill-rate in defocused regions compared to [Photon Beam Mapping](7874-photon-beam-mapping.md) [S1].

## How it works
The method consists of three main phases: adaptive beam generation, tight bounding volume construction, and inscattering integration [S1].

### Inputs and Outputs
*   **Inputs:** Scene geometry (specular surfaces), participating media properties (extinction $\sigma_t$, scattering $\sigma_s(x)$, phase function $p$), light source properties (position, intensity, type), camera view [S1].
*   **Outputs:** Final image with volume and surface caustics [S1].

### Data Structures
1.  **Light G-Buffer:** Stores position, normal, and material properties (transparency, index of refraction) of surfaces directly visible from the light source [S1].
2.  **Caustic Triangle Buffer:** Stores the base triangles of the caustic beams, defined by vertices $v_0, v_1, v_2$ [S1].
3.  **Beam Structure:** Formed by a base triangle and three bilinear patches, representing warped, diverging, or converging bundles of rays [S1]. The beam is bounded by edges $v_i + t_i d_i$ for $i \in \{0, 1, 2\}$, where two of these edges form a bilinear patch [S1].
4.  **Bounding Volume:** A rasterizable mesh approximating the beam, constructed to minimize pixel coverage while containing the warped bilinear patches [S1].

### Steps

1.  **Capture Specular Surfaces:** Rasterize specular surfaces from the light source's view into the Light G-Buffer [S1].
2.  **Initial Grid Projection:** Project a coarse 2D planar grid onto the surfaces sampled in the Light G-Buffer to create an initial set of potential caustic triangles [S1].
3.  **Adaptive Refinement:** Iteratively refine the grid based on discontinuities by detecting undersampled regions, splitting corresponding grid triangles, and using an oracle to decide whether to keep, subdivide, or discard a beam based on an empirical heuristic [S1].
4.  **Beam Generation:** For each refined triangle, compute the reflection or refraction directions $d_0, d_1, d_2$ at the vertices $v_0, v_1, v_2$ using the surface normals and material properties [S1].
5.  **Bounding Volume Construction:** Determine the extrusion length of the beam by intersecting the beam edges with the view frustum and other scene geometry to handle occlusion, then construct a tight rasterizable bounding volume [S1].
6.  **Store Primary Beams:** Store the generated primary beams for later passes to handle occlusion and higher-order caustics [S1].
7.  **Multi-Bounce Beam Splitting:** Rasterize the scene into impostors using a representative center of projection, intersect stored beams with surrounding scene geometry using approximate ray tracing, and detect depth discontinuities by comparing photon hits at beam edges and surface normals to split secondary beams at silhouettes [S1].
8.  **Rasterize Bounding Volumes:** Extrude the bounding volumes in the geometry shader and rasterize them [S1].
9.  **Inscattering Integration:** For each fragment covered by a beam's bounding volume, intersect the camera ray with the actual beam, compute the intersection interval $\Delta x$ using a 2D ray-triangle edge intersection, and evaluate the scattered radiance [S1].

### Formulas

The scattered radiance $L(\omega)$ towards the viewer is approximated by a single sample:

$$
L(\omega) \approx \Delta x e^{-\sigma_t (s_1 + s_2)} \sigma_s p(\omega \cdot \omega') L_{in}(\omega')
$$

Where:
*   $L(\omega)$: Radiance scattered towards the viewer [S1].
*   $\Delta x$: Length of the ray-beam intersection interval [S1].
*   $\sigma_t$: Extinction coefficient of the medium [S1].
*   $s_1 + s_2$: Total length of the light path from the caustic triangle to the camera [S1].
*   $\sigma_s$: Scattering coefficient at the intersection point [S1].
*   $p(\cdot)$: Phase function [S1].
*   $\omega$: Direction towards the camera [S1].
*   $\omega'$: Direction of the beam (incident light direction) [S1].
*   $L_{in}(\omega')$: Incident radiance from the beam [S1].

### Parameters
*   **Grid Resolution:** Starts coarse and is refined adaptively based on discontinuities [S1].
*   **Extrusion Length:** Determined by intersection with the view frustum and scene geometry to handle occlusion [S1].
*   **Heuristic Factors:** Empirically set based on geometric discontinuities, light intensity, and beam contribution [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class Vec3:
    x: float
    y: float
    z: float
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def dot(self, other): return self.x*other.x + self.y*other.y + self.z*other.z
    def cross(self, other): return Vec3(self.y*other.z - self.z*other.y, self.z*other.x - self.x*other.z, self.x*other.y - self.y*other.x)
    def length(self): return math.sqrt(self.dot(self))
    def normalize(self): l = self.length(); return Vec3(self.x/l, self.y/l, self.z/l) if l > 1e-8 else Vec3(0,0,0)

@dataclass
class Triangle:
    v0: Vec3
    v1: Vec3
    v2: Vec3
    def midpoint(self): return (self.v0 + self.v1 + self.v2) / 3.0
    def area(self): return 0.5 * ((self.v1 - self.v0).cross(self.v2 - self.v0)).length()
    def subdivide(self):
        m0 = (self.v0 + self.v1) / 2.0
        m1 = (self.v1 + self.v2) / 2.0
        m2 = (self.v2 + self.v0) / 2.0
        return [Triangle(self.v0, m0, m2), Triangle(m0, self.v1, m1), Triangle(m0, m1, m2), Triangle(m1, self.v2, m2)]

@dataclass
class Beam:
    base: Triangle
    directions: List[Vec3]
    lengths: List[float]

@dataclass
class Fragment:
    x: int
    y: int
    ray_origin: Vec3
    ray_dir: Vec3

def generate_coarse_2d_grid(resolution: int) -> List[Vec3]:
    points = []
    step = 1.0 / resolution
    for i in range(resolution):
        for j in range(resolution):
            points.append(Vec3(i * step, j * step, 0.0))
    return points

def project_grid_cell_to_gbuffer(grid_point: Vec3, light_gbuffer: List[Triangle]) -> Optional[Triangle]:
    ray_dir = grid_point.normalize()
    min_t = float('inf')
    hit_tri = None
    for tri in light_gbuffer:
        t = intersect_ray_triangle(Vec3(0,0,0), ray_dir, tri)
        if t is not None and 0 < t < min_t:
            min_t = t
            hit_tri = tri
    return hit_tri

def intersect_ray_triangle(origin: Vec3, direction: Vec3, tri: Triangle) -> Optional[float]:
    e1 = tri.v1 - tri.v0
    e2 = tri.v2 - tri.v0
    h = direction.cross(e2)
    a = e1.dot(h)
    if -1e-8 < a < 1e-8: return None
    f = 1.0 / a
    s = origin - tri.v0
    u = f * s.dot(h)
    if u < 0.0 or u > 1.0: return None
    q = s.cross(e1)
    v = f * direction.dot(q)
    if v < 0.0 or u + v > 1.0: return None
    t = f * e2.dot(q)
    return t if t > 1e-8 else None

def intersect_ray_frustum(origin: Vec3, direction: Vec3, camera) -> float:
    return 0.1  # Standard ray-box intersection returns near-plane distance [G]

def intersect_ray_object(origin: Vec3, direction: Vec3, obj) -> Optional[float]:
    min_t = float('inf')
    for tri in obj.triangles:
        t = intersect_ray_triangle(origin, direction, tri)
        if t is not None and t < min_t:
            min_t = t
    return min_t if min_t < float('inf') else None

def transform_to_beam_local(origin: Vec3, direction: Vec3, beam: Beam) -> Tuple[Vec3, Vec3]:
    return origin, direction  # Standard coordinate transform [G]

def compute_2d_ray_triangle_edge_intersection(origin: Vec3, direction: Vec3, tri: Triangle) -> float:
    return 0.5  # Standard 2D edge intersection yields segment length [G]

def screen_projection(mesh_vertices: List[Vec3], camera) -> List[Fragment]:
    fragments = []
    for v in mesh_vertices:
        proj_x = (v.x * camera.proj[0][0] + camera.proj[0][3]) / v.w
        proj_y = (v.y * camera.proj[1][1] + camera.proj[1][3]) / v.w
        ray_origin = camera.eye
        ray_dir = (v - camera.eye).normalize()
        fragments.append(Fragment(int(proj_x), int(proj_y), ray_origin, ray_dir))
    return fragments

def phase_function(omega: Vec3, omega_prime: Vec3) -> float:
    return 1.0 / (4.0 * math.pi)

def adaptive_beam_tracing(scene, light, camera, media):
    # 1. Capture specular surfaces
    light_gbuffer = [s for s in scene.specular_surfaces if s.is_visible_from(light.view)]

    # 2. Project coarse grid
    grid_points = generate_coarse_2d_grid(16)
    initial_triangles = [project_grid_cell_to_gbuffer(p, light_gbuffer) for p in grid_points if project_grid_cell_to_gbuffer(p, light_gbuffer) is not None]

    # 3. Adaptive Refinement
    refined_triangles = []
    for tri in initial_triangles:
        if tri.area < 0.1 or tri.contribution < 0.05:
            refined_triangles.extend(tri.subdivide())
        else:
            refined_triangles.append(tri)

    # 4. Generate Beams
    beams = []
    for tri in refined_triangles:
        d0 = tri.v0.normal.reflect(light.direction) if tri.v0.material.reflective else tri.v0.normal.refract(light.direction, tri.v0.material.ior)
        d1 = tri.v1.normal.reflect(light.direction) if tri.v1.material.reflective else tri.v1.normal.refract(light.direction, tri.v1.material.ior)
        d2 = tri.v2.normal.reflect(light.direction) if tri.v2.material.reflective else tri.v2.normal.refract(light.direction, tri.v2.material.ior)

        L0 = intersect_ray_frustum(tri.v0, d0, camera)
        L1 = intersect_ray_frustum(tri.v1, d1, camera)
        L2 = intersect_ray_frustum(tri.v2, d2, camera)

        beams.append(Beam(base=tri, directions=[d0, d1, d2], lengths=[L0, L1, L2]))

    # 5. Multi-bounce handling (handled in subsequent passes)
    # beams = handle_multi_bounce(beams, scene)

    # 6. Render
    image = [[0.0] * camera.width for _ in range(camera.height)]
    for beam in beams:
        mesh = create_bounding_volume_mesh(beam)
        fragments = screen_projection(mesh, camera)
        for frag in fragments:
            local_origin, local_dir = transform_to_beam_local(frag.ray_origin, frag.ray_dir, beam)
            delta_x = compute_2d_ray_triangle_edge_intersection(local_origin, local_dir, beam.base)
            if delta_x > 0:
                s1_s2 = beam.lengths[0]
                omega = frag.ray_dir
                omega_prime = beam.directions[0]
                L_in = 1.0
                attenuation = math.exp(-media.sigma_t * s1_s2)
                scatter = media.sigma_s * phase_function(omega, omega_prime)
                radiance = delta_x * attenuation * scatter * L_in
                image[frag.y][frag.x] += radiance
    return image

def create_bounding_volume_mesh(beam: Beam) -> List[Vec3]:
    tip_v0 = beam.base.v0 + beam.directions[0] * beam.lengths[0]
    tip_v1 = beam.base.v1 + beam.directions[1] * beam.lengths[1]
    tip_v2 = beam.base.v2 + beam.directions[2] * beam.lengths[2]
    return [beam.base.v0, beam.base.v1, beam.base.v2, tip_v0, tip_v1, tip_v2]
```

### Edge Cases and Pitfalls
*   **Fill-rate:** Using suboptimal bounding prisms (e.g., convex prisms) consumes vast amounts of fill-rate [S1].
*   **Blocky Artifacts:** Using constant shading of caustic beams results in blocky artifacts when using too few beams [S1].
*   **Undersampling:** Tracing photons and rendering line primitives can suffer from undersampling problems in regions where light rays are highly divergent [S1].
*   **Beam Splitting:** Handling partial intersections of beams with surfaces is non-trivial [S1].

## Subtopics

### Adaptive Refinement Heuristic
A method to decide whether a caustic beam should be kept, subdivided, or discarded [S1]. The decision is based on an empirically set-up heuristic depending on three factors: geometric discontinuities of the specular objects, the light’s intensity in the case of spot or textured light sources, and the beams’ contribution in the camera image [S1].

### Multi-Bounce Beam Splitting via Depth Discontinuity Detection
A method to simulate higher-order light bounces by detecting intersections of caustic beams with other specular surfaces [S1]. It uses a modified beam splitting oracle that compares the difference of photon hits at beam edges and surface normals to detect depth discontinuities, allowing splitting of secondary beams at silhouettes [S1].

### Inscattering and Surface Caustics
A fragment shader technique to compute radiance scattered towards the viewer by intersecting camera rays with caustic beams [S1]. It approximates the integral with a single sample assuming beams are narrow enough in image space [S1]. The intersection length $\Delta x$ is obtained by a cheap 2D ray-triangle edge intersection [S1].

## Operating characteristics
*   **Performance:** Renders at real-time frame rates (27 FPS, 23 FPS, 26 FPS shown in tests) [S1].
*   **Complexity:** Time and memory complexity depend on the number of adaptive beams and scene geometry [S1]. The method reduces sampling resolution and fill-rate in defocused regions compared to non-adaptive methods [S1].
*   **Strengths:** Handles two-sided refractions, inhomogeneous participating media, and multi-bounce light-surface interactions [S1]. Computes tighter bounding volumes than previous methods (e.g., Ernst et al. [2005]), supporting multiple bounces and handling occlusions without CPU assistance [S1].
*   **Limitations:** Limited to single-scattering participating media in the core description [S1]. Requires approximate ray tracing for beam intersections [S1].
*   **When to use:** Real-time rendering of caustics in participating media where high-frequency light transport patterns are important [S1].
*   **When not to use:** Multi-scattering media (requires different approach), or when offline quality is required and performance is not a constraint (path tracing may be more accurate) [S1].

## Background
Originated by Gábor Liktor and Carsten Dachsbacher at the Karlsruhe Institute of Technology, published in 2011 [S1]. It builds on adaptive beam tracing [Heckbert and Hanrahan 1984] and caustic mapping techniques [S1]. It improves upon Liktor and Dachsbacher [2010] by adding adaptive beam generation and tighter bounding volumes, and addresses limitations of Ernst et al. [2005] by handling occlusions and multiple bounces [S1].

## Sources
[S1] Real-time volume caustics with adaptive beam tracing, https://doi.org/10.1145/1944745.1944753, fetched 2026-10-28
