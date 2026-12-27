# NeuMesh Rendering Pipeline


## Overview
NeuMesh represents scenes using a deformable mesh scaffold to decouple geometry and texture, enabling efficient ray marching with high-frequency detail synthesis [S1]. The method pre-computes near-far bounds from ray-to-mesh intersections to guide sampling and maintains rendering quality through a mesh-based representation [S1].

## How it works
The method renders a scene by marching rays through a neural implicit field defined on a mesh, disassociating geometry and texture into separate learnable codes associated with mesh vertices that are interpolated during ray marching [S1].

### Inputs and Outputs
*   **Inputs**: Camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$), a triangular mesh scaffold (vertices $\mathbf{V}$, faces $\mathbf{F}$), and pre-trained neural network parameters [S1].
*   **Outputs**: Final pixel color $\hat{C}(\mathbf{r})$ [S1].

### Data Structures
The model architecture consists of two main components: the Geometry Code and the Texture Code, stored per vertex or interpolated [S1].
1.  **Geometry Code** $\mathbf{l}_g(\mathbf{x})$: A vector of dimension 32 [S1].
2.  **Texture Code** $\mathbf{l}_t(\mathbf{x})$: A vector of dimension 32 [S1].
3.  **Sign Distance** $h(\mathbf{x})$: A scalar value of dimension 1 [S1].
4.  **Interpolated Items**: During ray marching, these are computed for each sample point $\mathbf{x}$:
    *   $\mathbf{l}_t(\mathbf{x})$: Texture code, dimension 32 [S1].
    *   $|\nabla_{\mathbf{x}} s|$: Gradient of the SDF feature, dimension 256 [S1].
    *   $s$: SDF feature vector, dimension 256 [S1].
    *   $\gamma^{(i)}$: Frequency components, dimension 256 or 32 [S1].
    *   $h(\mathbf{x})$: Sign distance, dimension 1 [S1].
    *   $\mathbf{d}$: Auxiliary vector, dimension 160 [S1].
5.  **Decoders**:
    *   **Geometry Decoder**: Multi-Layer Perceptron (MLP) with 3 hidden layers, size 256, using SoftPlus activation [S1]. Outputs SDF-related features [S1].
    *   **Radiance Decoder**: MLP with 4 hidden layers, size 256, using ReLU activation [S1]. Outputs radiance (color) with dimension 3 [S1].

### Algorithm Steps
1.  **Pre-computation of Bounds**: For each ray $\mathbf{r}$, compute the near and far bounds by finding the minimum and maximum distances of ray-to-mesh intersections [S1].
2.  **Coarse Sampling**: Sample 64 coarse points along the ray within the pre-computed bounds [S1].
3.  **Fine Sampling (Progressive Up-sampling)**: Use a progressive up-sampling strategy to guide the sampling of 64 fine points [S1]. This results in a total of 128 samples per ray (64 coarse + 64 fine) [S1].
4.  **Neural Field Evaluation**: For each sample point $\mathbf{p}$ on the ray:
    *   Interpolate the Geometry Code $\mathbf{l}_g$, Texture Code $\mathbf{l}_t$, and Sign Distance $h$ at the sample point [S1].
    *   Compute the SDF value $s$ and its gradient $|\nabla_{\mathbf{x}} s|$ using the Geometry Decoder [S1].
    *   Compute the radiance (color) using the Radiance Decoder [S1].
5.  **Volume Rendering**: Accumulate color and transmittance using standard volume rendering integration over the 128 samples [S1].

### Formulas
*   **Distillation Loss**: Supervised with output from the teacher model (NeuS) for queried color and SDF value [S1].
*   **Background Supervision**: Binary cross-entropy loss using foreground masks for unbounded backgrounds [S1].
*   **Geometry Editing Consistency**: When deforming the mesh, the local consistency of learnable signed distances is maintained by compensating the rotation of surface normals to the learnable signed indicator: $\tilde{h}'(\mathbf{x}) = \tilde{h}(\mathbf{x}) + \delta h_{\mathbf{x}}$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))

def sub(a, b):
    return [a[i] - b[i] for i in range(len(a))]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def render_ray(ray_origin, ray_direction, mesh, geometry_decoder, radiance_decoder,
               geometry_codes, texture_codes, sign_distances):
    t_min, t_max = compute_ray_mesh_bounds(ray_origin, ray_direction, mesh)
    if t_min > t_max:
        return [0.0, 0.0, 0.0]

    coarse_ts = [t_min + i * (t_max - t_min) / 63.0 for i in range(64)]
    coarse_samples = [ray_origin + [ray_direction[i] * t for i in range(3)] for t in coarse_ts]

    fine_ts = progressive_upsample(coarse_samples, ray_origin, ray_direction, geometry_decoder, geometry_codes, texture_codes, sign_distances, mesh)
    fine_samples = [ray_origin + [ray_direction[i] * t for i in range(3)] for t in fine_ts]

    all_samples = coarse_samples + fine_samples

    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_transmittance = 1.0
    beta = 100.0

    for p in all_samples:
        l_g = interpolate_geometry_code(p, mesh, geometry_codes)
        l_t = interpolate_texture_code(p, mesh, texture_codes)
        h = interpolate_sign_distance(p, mesh, sign_distances)

        s, grad_s = geometry_decoder(l_g, l_t, h)
        c = radiance_decoder(l_g, l_t, h, grad_s)

        alpha = 1.0 - math.exp(-beta * max(0.0, s))
        weight = accumulated_transmittance * alpha
        accumulated_color = [accumulated_color[i] + weight * c[i] for i in range(3)]
        accumulated_transmittance *= (1.0 - alpha)

        if accumulated_transmittance < 1e-4:
            break

    return accumulated_color

def compute_ray_mesh_bounds(origin, direction, mesh):
    t_vals = []
    for face in mesh.faces:
        v0, v1, v2 = mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]]
        t = ray_triangle_intersect(origin, direction, v0, v1, v2)
        if t is not None:
            t_vals.append(t)
    return (min(t_vals), max(t_vals)) if t_vals else (0.0, float('inf'))

def ray_triangle_intersect(origin, direction, v0, v1, v2):
    EPSILON = 1e-8
    edge1 = sub(v1, v0)
    edge2 = sub(v2, v0)
    h = cross(direction, edge2)
    a = dot(edge1, h)
    if -EPSILON < a < EPSILON:
        return None
    f = 1.0 / a
    s = sub(origin, v0)
    u = f * dot(s, h)
    if u < 0.0 or u > 1.0:
        return None
    q = cross(s, edge1)
    v = f * dot(direction, q)
    if v < 0.0 or u + v > 1.0:
        return None
    t = f * dot(edge2, q)
    return t if t > EPSILON else None

def progressive_upsample(coarse_samples, ray_origin, ray_direction, geometry_decoder, geometry_codes, texture_codes, sign_distances, mesh):
    fine_ts = []
    for p in coarse_samples:
        l_g = interpolate_geometry_code(p, mesh, geometry_codes)
        l_t = interpolate_texture_code(p, mesh, texture_codes)
        h = interpolate_sign_distance(p, mesh, sign_distances)
        s, _ = geometry_decoder(l_g, l_t, h)
        # Progressive up-sampling strategy from Wang et al. [55] [G]
        # Refines sampling near the surface where SDF is small
        t_p = dot(sub(p, ray_origin), ray_direction) / dot(ray_direction, ray_direction)
        if abs(s) < 0.5:
            fine_ts.append(t_p - 0.01)
            fine_ts.append(t_p + 0.01)
        else:
            fine_ts.append(t_p)
    # Ensure exactly 64 fine samples as per evidence [S1]
    while len(fine_ts) < 64:
        fine_ts.append(dot(sub(ray_origin, ray_origin), ray_direction) / dot(ray_direction, ray_direction) + 0.5)
    return sorted(fine_ts)[:64]

def interpolate_geometry_code(point, mesh, codes):
    face = find_containing_face(point, mesh)
    weights = compute_barycentric_weights(point, mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]])
    return [sum(weights[i] * codes[face[i]][j] for i in range(3)) for j in range(len(codes[0]))]

def interpolate_texture_code(point, mesh, codes):
    face = find_containing_face(point, mesh)
    weights = compute_barycentric_weights(point, mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]])
    return [sum(weights[i] * codes[face[i]][j] for i in range(3)) for j in range(len(codes[0]))]

def interpolate_sign_distance(point, mesh, distances):
    face = find_containing_face(point, mesh)
    weights = compute_barycentric_weights(point, mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]])
    return sum(weights[i] * distances[face[i]] for i in range(3))

def find_containing_face(point, mesh):
    for face in mesh.faces:
        v0, v1, v2 = mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]]
        w = compute_barycentric_weights(point, v0, v1, v2)
        if all(0.0 <= wi <= 1.0 for wi in w):
            return face
    return mesh.faces[0]

def compute_barycentric_weights(point, v0, v1, v2):
    v0v1 = sub(v1, v0)
    v0v2 = sub(v2, v0)
    p0 = sub(point, v0)
    d00 = dot(v0v1, v0v1)
    d01 = dot(v0v1, v0v2)
    d11 = dot(v0v2, v0v2)
    d20 = dot(p0, v0v1)
    d21 = dot(p0, v0v2)
    denom = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return [u, v, w]
```

### Parameters
*   **Batch Size**: 512 rays [S1].
*   **Optimizer**: Adam [S1].
*   **Learning Rate**: Initial 0.0005 [S1].
*   **Scheduler**: Cosine annealing with 5000 warm-up steps [S1].
*   **Hardware**: Single Nvidia RTX3090-24G GPU [S1].
*   **Training Time**: Approximately 16 hours per model [S1].

### Edge Cases and Pitfalls
*   **Unbounded Backgrounds**: Standard NeuMesh assumes bounded scenes. For unbounded backgrounds, foreground masks must be used with binary cross-entropy loss during training to prevent background artifacts [S1].
*   **Geometry Editing Consistency**: When deforming the mesh, the local consistency of learnable signed distances must be maintained. Rotations of surface normals must be compensated in the learnable signed indicator $h(\mathbf{x})$ to ensure the interpolated SDF remains consistent [S1].

## Subtopics

### Mixed Neural-Traditional Rendering Pipeline
A pipeline that integrates neural objects with traditional mesh rendering to support dynamic shadow casting across both in a single scene [S2]. Uses shared camera and light settings to generate rendering buffers, integrates scenes via depth-based composition, and applies shadow mapping for the final result [S2].

## Operating characteristics
*   **Time Complexity**: Rendering involves 128 samples per ray (64 coarse + 64 fine) [S1]. Pre-computing ray-mesh bounds accelerates the marching loop [S1].
*   **Memory Complexity**: Stores geometry codes (dim 32), texture codes (dim 32), and sign distances per vertex, plus the MLP parameters for the decoders (3-4 layers, 256 hidden units) [S1].
*   **Performance**: Trains in ~16 hours on a single RTX3090 [S1]. Rendering quality shows better appearance details than NeuS and NeuTex on DTU and NeRF Synthetic datasets [S1].
*   **Strengths**: Explicit mesh scaffold allows for geometry editing; disentangled codes improve high-frequency detail synthesis; efficient ray marching via pre-computed bounds [S1].
*   **Limitations**: Requires a pre-existing mesh scaffold; unbounded scenes require hybrid background modeling [S1].

## Background
NeuMesh was introduced to address the limitations of neural implicit fields in supporting geometry editing and efficient rendering [S1]. It builds on the principles of neural SDFs (like NeuS) but introduces a mesh-based representation to decouple geometry and texture [S1]. The method supports geometry editing by deforming the mesh scaffold while maintaining local consistency of learnable signed distances [S1].

## Sources
[S1] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26
[S2] A General Implicit Framework for Fast NeRF Composition and Rendering, https://doi.org/10.1609/aaai.v38i3.27952, fetched 2026-10-29
