# Neural Proxy

Also called: Neural Proxy Model

## Overview
Neural Proxy is a neural rendering method that represents photo-realistic targets as animatable proxies to enable the rendering of unseen animations without temporal learning [S1, unofficial]. It combines neural volume rendering with neural texture techniques, injecting a proxy into a scene such that each proxy represents its photo-realistic counterpart, mimicking the typical CG pipeline of a 3D mesh for placement and a texture for appearance [S1, unofficial]. Unlike NeRF, which ties content to continuous Cartesian coordinates making animation difficult, Neural Proxy uses an animatable mesh proxy allowing particles to move with the animation [S1, unofficial]. Unlike Neural Texture, which requires animated training samples to render unseen animations, Neural Proxy renders unseen animations without temporal learning by animating the proxy geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Reference geometry (mesh $\bar{M}$), UV coordinates for the mesh, offset parameters for shell extrusion ($\epsilon_{\rightarrow}, \epsilon_{\leftarrow}$), and a neural texture $\Omega_{Tex}$ [S1, unofficial].
*   **Outputs:** Rendered image $I$ for a given camera pose and animation state [S1, unofficial].

**Data Structures:**
1.  **Coarse Geometry ($\bar{M}$):** A mesh defined by vertices $\mathbf{v}_i$ and smoothed normals $\mathbf{n}_i$ for $i=1 \dots N_v$ [S1, unofficial].
2.  **Proxy Shell:** A volume enclosing the target, constructed by extruding $\bar{M}$ along normals [S1, unofficial]. It consists of an outward surface $M_{\rightarrow}$ and an inward surface $M_{\leftarrow}$ [S1, unofficial].
    *   Outward vertices: $\overrightarrow{\mathbf{v}}_i = \mathbf{v}_i + \mathbf{n}_i \cdot \epsilon_{\rightarrow}$ [S1, unofficial].
    *   Inward vertices: $\overleftarrow{\mathbf{v}}_i = \mathbf{v}_i - \mathbf{n}_i \cdot \epsilon_{\leftarrow}$ [S1, unofficial].
    *   Constraints: $\epsilon_{\rightarrow}, \epsilon_{\leftarrow} \ge 0$ and $\epsilon_{\rightarrow} + \epsilon_{\leftarrow} > 0$ [S1, unofficial].
3.  **UV Coordinates:**
    *   Original mesh: $\mathbf{u}_{2D}$ for each vertex [S1, unofficial].
    *   Extruded surfaces: Lifted to 3D with a depth component $w$ [S1, unofficial].
        *   Outward: $\overrightarrow{\mathbf{u}}_i = (\mathbf{u}_{2D}, \overrightarrow{w})$ where $\overrightarrow{w}=1$ [S1, unofficial].
        *   Inward: $\overleftarrow{\mathbf{u}}_i = (\mathbf{u}_{2D}, \overleftarrow{w})$ where $\overleftarrow{w}=0$ [S1, unofficial].
    *   The proxy volume includes vertices from both surfaces: $\{\overrightarrow{\mathbf{v}}_i\} \cup \{\overleftarrow{\mathbf{v}}_i\}$ [S1, unofficial].
4.  **Neural Texture ($\Omega_{Tex}$):** A learnable feature map wrapped around the proxy [S1, unofficial].

**Steps:**
1.  **Proxy Construction:** Retrieve reference geometry $\bar{M}$ (e.g., via COLMAP or manual low-res mesh) [S1, unofficial].
2.  **Shell Extrusion:** Compute outward and inward surfaces $M_{\rightarrow}$ and $M_{\leftarrow}$ using the offset parameters [S1, unofficial].
3.  **UV Lifting:** Assign 3D UV coordinates to the shell vertices using the depth labels $w=1$ (outward) and $w=0$ (inward) [S1, unofficial].
4.  **Tetrahedralization:** Break the prisms formed by the extrusion of triangles into three tetrahedra using the method from [PBFJ05] to enable Barycentric coordinate sampling [S1, unofficial].
5.  **Neural Texture Wrapping:** Wrap the neural texture $\Omega_{Tex}$ around the proxy shell [S1, unofficial].
6.  **Particle Sampling:**
    *   For a ray $r$, determine intersection with the proxy shell [S1, unofficial].
    *   Convert the Cartesian intersection point $\mathbf{x}$ to Barycentric coordinates within the tetrahedra [S1, unofficial].
    *   Map Barycentric coordinates to UV coordinates on the neural texture [S1, unofficial].
    *   Use a bilinear sampler $f_{Bi}$ to sample features from $\Omega_{Tex}$ based on UV coordinates [S1, unofficial].
    *   Feed sampled features into a neural proxy sampler $S_p$ to produce color $\mathbf{c}$ and density $\sigma$ [S1, unofficial]. Note: The view direction $\mathbf{d}$ is dropped for simplicity in the proxy sampler definition, or handled implicitly by the texture [S1, unofficial].
    *   Formula: $(\mathbf{c}, \sigma) = S_p(\mathbf{x})$ where the input to $S_p$ is derived from the texture sample [S1, unofficial].
7.  **Rendering:**
    *   Use a mixture of a neural proxy sampler (for animatable targets) and a static sampler (for static surroundings) for particle sampling [S1, unofficial].
    *   Render the image using standard volume rendering integration over the sampled particles [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_proxy_shell(mesh_verts, mesh_norms, mesh_uvs, eps_out, eps_in):
    """Constructs the proxy shell from coarse geometry."""
    N_v = len(mesh_verts)
    outward_verts = [mesh_verts[i] + mesh_norms[i] * eps_out for i in range(N_v)]
    inward_verts = [mesh_verts[i] - mesh_norms[i] * eps_in for i in range(N_v)]
    
    # Lift UVs to 3D: (u, v, w) with w=1 for outward, w=0 for inward
    outward_uvs = [(u[0], u[1], 1.0) for u in mesh_uvs]
    inward_uvs = [(u[0], u[1], 0.0) for u in mesh_uvs]
    
    # Decompose extruded prisms into tetrahedra for Barycentric sampling [PBFJ05]
    tetrahedra = decompose_prisms_into_tetrahedra(mesh_verts, outward_verts, inward_verts)
    
    return {'verts': outward_verts + inward_verts, 'uvs': outward_uvs + inward_uvs, 'tets': tetrahedra}

def decompose_prisms_into_tetrahedra(base_verts, out_verts, in_verts):
    """Standard decomposition of extruded triangles into 3 tetrahedra each."""
    tets = []
    for i in range(0, len(base_verts), 3):
        v0, v1, v2 = base_verts[i:i+3]
        v0p, v1p, v2p = out_verts[i:i+3]
        v0n, v1n, v2n = in_verts[i:i+3]
        tets.append([v0, v1, v2, v0p])
        tets.append([v1, v1p, v2, v2p])
        tets.append([v2, v1p, v2p, v0p])
    return tets

def ray_tetrahedron_intersection(origin, direction, tetrahedra):
    """Standard ray-tetrahedron intersection query."""
    for tet in tetrahedra:
        hit_pt, bary = intersect_ray_tet(origin, direction, tet)
        if hit_pt is not None:
            return hit_pt, bary, tet
    return None, None, None

def barycentric_to_uv(bary, tet_indices, uv_map):
    """Interpolate UVs using Barycentric coordinates."""
    uv0, uv1, uv2, uv3 = [uv_map[idx] for idx in tet_indices]
    return (bary[0]*uv0[0] + bary[1]*uv1[0] + bary[2]*uv2[0] + bary[3]*uv3[0],
            bary[0]*uv0[1] + bary[1]*uv1[1] + bary[2]*uv2[1] + bary[3]*uv3[1],
            bary[0]*uv0[2] + bary[1]*uv1[2] + bary[2]*uv2[2] + bary[3]*uv3[2])

def bilinear_sample(texture_grid, uv):
    """Standard bilinear interpolation on a 2D grid."""
    u, v = uv[0], uv[1]
    u0, v0 = int(u), int(v)
    u1, v1 = u0 + 1, v0 + 1
    du, dv = u - u0, v - v0
    top = (1-du)*texture_grid[u0, v0] + du*texture_grid[u1, v0]
    bot = (1-du)*texture_grid[u0, v1] + du*texture_grid[u1, v1]
    return (1-dv)*top + dv*bot

def neural_proxy_sampler(features):
    """Standard neural network forward pass producing color c and density sigma.
    View direction d is dropped for simplicity [S1, unofficial]."""
    # Standard MLP forward pass
    return features.net_forward()

def render_neural_proxy(ray_origin, ray_direction, proxy_shell, neural_texture, static_sampler):
    """Renders a single ray using the Neural Proxy method."""
    intersection, bary, tet = ray_tetrahedron_intersection(ray_origin, ray_direction, proxy_shell['tets'])
    
    if intersection is not None:
        uv_coords = barycentric_to_uv(bary, tet, proxy_shell['uvs'])
        features = bilinear_sample(neural_texture, uv_coords)
        color, density = neural_proxy_sampler(features)
        return color, density
    else:
        return static_sampler(ray_origin, ray_direction)
```

**Parameters:**
*   $\epsilon_{\rightarrow}, \epsilon_{\leftarrow}$: Offset parameters for shell extrusion. Must be non-negative and sum to $>0$. Set such that the shell encloses the target object [S1, unofficial].
*   $w$: Depth component for UV lifting. $\overrightarrow{w}=1$ for outward, $\overleftarrow{w}=0$ for inward [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on accurate intersection detection with the proxy shell.
*   **Boundaries:** The shell must fully enclose the photo-realistic target to ensure relevant particles are contained [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The proposed model significantly outperforms current neural rendering works in rendering unseen animations [S1, unofficial].
*   **Strengths:** Enables animation of neural rendering targets without temporal learning; combines the localization of neural texture with the volumetric nature of NeRF [S1, unofficial].
*   **Limitations:** Requires a reference geometry proxy; limited to animatable targets that can be represented by a mesh proxy [S1, unofficial].

## Background
Neural Proxy was proposed to address the lack of discussion on enabling neural rendering for synthesizing frames for unseen animations [S1, unofficial]. It builds on Neural Volume Rendering [LSS*19] and Neural Radiance Fields (NeRF) [MST*20], while incorporating ideas from Neural Texture [TZN19]. The method mimics the typical computer graphics pipeline by using a 3D mesh for placement and a texture for appearance [S1, unofficial].

## Sources
[S1] Neural Proxy: Empowering Neural Volume Rendering for Animation, https://doi.org/10.2312/pg.20211384, fetched 2026-10-26 (unofficial)
