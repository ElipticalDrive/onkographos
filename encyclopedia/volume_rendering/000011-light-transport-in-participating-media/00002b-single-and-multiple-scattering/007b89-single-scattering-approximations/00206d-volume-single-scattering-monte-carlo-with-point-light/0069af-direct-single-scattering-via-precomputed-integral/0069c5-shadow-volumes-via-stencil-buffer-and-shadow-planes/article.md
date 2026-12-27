# Shadow Volumes via Stencil Buffer and Shadow Planes

Also called: Hard shadows on view rays, Shadow planes rendering

## Overview
This method computes hard shadows on view rays for direct single scattering (DSS) in participating media by splitting the integration ray into lit and shadowed segments using shadow volumes generated from object silhouettes [S1, unofficial]. It differs from sibling methods by explicitly handling occlusion along the view ray through hardware-accelerated stencil buffer operations on infinite shadow planes, rather than relying solely on depth maps or ray marching for shadow determination [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A scene containing closed triangular meshes (2-manifold) for shadow casters, a light source position (which may move), and the precomputed 2D integral function $\Gamma$ from [Direct Single Scattering via Precomputed Integral](20414-direct-single-scattering-via-precomputed-integral.md) [S1, unofficial].
*   **Outputs:** The direct single scattering radiance $L_{dss}$ for points on view rays, correctly accounting for partial occlusion [S1, unofficial].

**Data Structures:**
*   **Shadow Planes:** Infinite quads defined by a silhouette edge and the light position [S1, unofficial]. Each plane is constituted by two edge vertices ($V_1, V_2$) and two points projected to infinity in the direction $(L - V)$, where $L$ is the light position [S1, unofficial].
*   **Silhouette Edges:** Edges common to one front-facing triangle and one back-facing triangle relative to the light position [S1, unofficial].

**Parameters:**
*   $\gamma_P, \gamma_B, \gamma_A, \gamma_O$: Angles corresponding to the endpoints of the lit/shadowed segments on the view ray, used as arguments to the $\Gamma$ function [S1, unofficial].
*   $k_t$: Extinction coefficient [S1, unofficial].
*   $t$: Distance along the view ray [S1, unofficial].
*   $h$: Height parameter in $\Gamma$ [S1, unofficial].
*   $\Omega_{IS}$: Solid angle of the light source [S1, unofficial].

**Numbered Steps:**
1.  **(CPU) Compute Silhouettes:** For each moving shadow caster, identify silhouette edges by finding edges common to a front-facing triangle and a back-facing triangle relative to the light position [S1, unofficial]. Link these edges into loop lists [S1, unofficial]. This requires well-designed closed triangular meshes with connectivity information [S1, unofficial].
2.  **(GPU) Render Scene for Lit Areas:** Render the scene using conventional polygonal rendering to obtain direct illumination and indirect single scattering [S1, unofficial]. The stencil buffer is initialized to contain lit areas of the scene [S1, unofficial].
3.  **(CPU) Generate Shadow Planes:** For each silhouette edge, generate a shadow plane formed by the two edge vertices and two points projected to infinity in the direction from the vertex to the light [S1, unofficial].
4.  **(CPU) Sort Shadow Planes:** Sort the generated shadow planes in back-to-front order relative to the camera [S1, unofficial].
5.  **(GPU) Render Shadow Planes:** Render the sorted shadow planes [S1, unofficial]. Set the depth test to accept only planes closer to the camera [S1, unofficial]. Set the stencil function to allow fragments if the stencil value equals 1 for front-facing planes and 0 for back-facing planes [S1, unofficial]. Front-facing planes decrement the stencil buffer and add their contribution to the radiance; back-facing planes increment the stencil buffer and subtract their contribution [S1, unofficial]. This stencil logic prevents shadow planes that are themselves in shadow from being rendered [S1, unofficial].

**Formula:**
The direct single scattering radiance $L_{dss}$ for a view ray split into lit and shadowed parts is given by [S1, unofficial]:
$$
L_{dss}(d, \phi) = \frac{k_t^2 \Omega_{IS}}{4\pi} e^{-k_t t} \left[ \Gamma(k_t h, \gamma_P) - \Gamma(k_t h, \gamma_B) + \Gamma(k_t h, \gamma_A) - \Gamma(k_t h, \gamma_O) \right]
$$
Where $\gamma_P, \gamma_B, \gamma_A, \gamma_O$ are the angles corresponding to the endpoints of the segments on the view ray [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_silhouettes(mesh, light_pos):
    silhouette_edges = []
    for edge in mesh.edges:
        tri1, tri2 = edge.neighbors
        v1, v2 = edge.vertices
        is_front1 = math.dot(tri1.normal, light_pos - tri1.centroid) > 0
        is_front2 = math.dot(tri2.normal, light_pos - tri2.centroid) > 0
        if is_front1 != is_front2:
            silhouette_edges.append(edge)
    # Sources do not specify the exact loop-linking algorithm [G]
    silhouette_loops = link_edges_into_loops(silhouette_edges, mesh.connectivity)
    return silhouette_loops

def generate_and_sort_shadow_planes(silhouette_loops, light_pos, camera_pos):
    shadow_planes = []
    for loop in silhouette_loops:
        for edge in loop:
            v1, v2 = edge.vertices
            dir1 = normalize(light_pos - v1)
            dir2 = normalize(light_pos - v2)
            p1_inf = v1 + dir1 * float('inf')
            p2_inf = v2 + dir2 * float('inf')
            shadow_planes.append({'v1': v1, 'v2': v2, 'p1': p1_inf, 'p2': p2_inf})
    shadow_planes.sort(key=lambda p: distance(p['v1'], camera_pos), reverse=True)
    return shadow_planes

def render_shadow_planes(shadow_planes, camera_pos, gamma_func, kt, h, t, Omega_IS):
    for plane in shadow_planes:
        normal = math.cross(plane['p2'] - plane['v1'], plane['p1'] - plane['v1'])
        is_front = math.dot(normal, camera_pos - plane['v1']) > 0
        stencil_ref = 1 if is_front else 0
        stencil_op = 'DECREMENT' if is_front else 'INCREMENT'
        blend_op = 'ADD' if is_front else 'SUBTRACT'
        # GPU sets depth test to LESS_EQUAL, stencil func to EQUAL, and applies operations [G]
        # Radiance contribution is computed using the formula and blended accordingly [S1, unofficial]
        pass
```

**Edge Cases and Pitfalls:**
*   **Shadow-in-Shadow Artifacts:** Shadow planes themselves can be in shadow, creating artifacts [S1, unofficial]. This is handled by the stencil buffer logic in Step 5 [S1, unofficial].
*   **Mesh Requirements:** Requires well-designed closed triangular meshes (2-manifold) with connectivity information for silhouette computation [S1, unofficial].
*   **Moving Lights:** If the light source is moving, silhouettes and shadow planes must be recomputed every frame [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method is presented in the context of real-time single scattering effects in participating media [S1, unofficial]. It builds on shadow plane algorithms for surface shadows [S1, unofficial]. It is used in graphics applications requiring realistic volumetric lighting with hard shadows [S1, unofficial].

## Sources
[S1] Real Time Single Scattering Effects, https://hal.science/hal-00622215v1, fetched 2026-10-26 (unofficial)
