# Real Time Single Scattering Effects

Also called: Biri's method, Single scattering with volumetric shadows

## Overview
This method provides a real-time algorithm for rendering participating media by computing direct single scattering, indirect single scattering, and volumetric shadows using shadow volumes and spatial coherence [S1, unofficial]. It solves the problem of efficiently rendering light beams and volumetric shadows in dynamic scenes without the high memory cost of voxel-based methods or the sampling artifacts of shadow maps [S1, unofficial]. Unlike its siblings, it integrates all three single-scattering components into a hardware-accelerated pipeline using precomputed 2D lookup tables and stencil buffers [S1, unofficial].

## How it works
**Inputs and Outputs**
The method takes scene geometry, camera position, a point light source position (assumed isotropic), participating medium properties (extinction coefficient $k_t$, albedo $\Omega$, phase function $p$), and object silhouettes relative to the light as inputs [S1, unofficial]. It outputs the final image with volumetric lighting effects, including light shafts and shadows cast by objects within the medium [S1, unofficial].

**Data Structures**
Precomputed 2D tables are stored in textures to hold the angular formulation of the radiative transfer equation, enabling direct lookup of scattering contributions based on geometric parameters [S1, unofficial]. A stencil buffer is used to accumulate volumetric shadows by rendering shadow planes in back-to-front order to correctly handle overlapping occluders [S1, unofficial].

**Parameters**
$k_t$ is the extinction coefficient, defined as the sum of the absorption coefficient and the diffusion coefficient of the participating medium [S1, unofficial]. $\Omega$ is the albedo, defined as the fraction between the diffuse coefficient and the extinction coefficient of the medium [S1, unofficial]. $p$ is the phase function, expressing for any incoming direction the ratio of light following the ray direction [S1, unofficial]. $I_S$ is the directional intensity of the source computed relatively to a reference direction [S1, unofficial].

**Method Steps**
1. Precompute 2D lookup tables by computing the angular formulation of the radiative transfer equation and storing it in 2D textures [S1, unofficial].
2. Determine the silhouette of scene objects relative to the light source, which defines the boundaries of the volumetric shadows [S1, unofficial].
3. Render volumetric shadows by rendering shadow planes in back-to-front order using spatial coherence and intensive use of the stencil buffer to obtain correct volumetric shadows [S1, unofficial].
4. Compute direct single scattering ($L_{dss}$) for each pixel using the precomputed 2D table and the geometric parameters of the view ray relative to the light source [S1, unofficial].
5. Compute indirect single scattering ($L_{oiss}$ and $L_{iss}$) by evaluating the scattering along illumination rays from the light source to the object points [S1, unofficial].
6. Composite the final radiance by combining the computed terms [S1, unofficial].

**Formulas**
The observed radiance $L_{\vec{u_P}}$ along a view ray from point $P$ is given by [S1, unofficial]:
$$ L_{\vec{u_P}} = L_{dss}(\vec{u_P}) + e^{-k_t OP} L(P) + L_a e^{-k_t OP} + L_{oiss}(\vec{u_P}) $$
Where $L_{dss}(\vec{u_P})$ is the direct single scattering contribution, $L(P)$ is the radiance of point $P$ attenuated by absorption and out-scattering, $OP$ is the distance from the camera origin $O$ to point $P$, $k_t$ is the extinction coefficient, $L_a$ is a constant ambient radiance representing emission and multiple scattering, and $L_{oiss}(\vec{u_P})$ is the object indirect single scattering contribution [S1, unofficial].

The radiance of point $P$, $L(P)$, is defined as [S1, unofficial]:
$$ L(P) = L_{iss}(P) + e^{-k_t SP} L_d(P) + L_a e^{-k_t SP} $$
Where $L_{iss}(P)$ is the indirect single scattering received on point $P$, $L_d(P)$ is the usual direct illumination (e.g., Phong model) at point $P$, and $SP$ is the distance from the light source to point $P$ [S1, unofficial].

The in-scattering radiance $L_{ss}$ (used to compute $L_{dss}$ and $L_{iss}$) using the angular formulation is [S1, unofficial]:
$$ L_{ss}(\theta, d, l) = \int_{\gamma_0}^{\pi/2} \frac{k_t \Omega e^{-k_t t} \gamma_d}{4\pi h} I_S(\alpha+\beta) p(\alpha+\beta) e^{-k_t h \cos(\alpha)} d\alpha $$
This integral is simplified using the variable change $x = t + h \cdot \tan(\alpha)$, where $t$ and $h$ are constant along the ray [S1, unofficial]. The geometric terms are defined in the source as $\gamma_0 = \text{atan}(-t/h)$ and $\gamma_d = \text{atan}((d-t)/h)$ [S1, unofficial]. The variables $\alpha$ is the integration variable (angle), $\beta$ is the angle between the light direction and the view direction, $\phi$ is the angle of the view ray, and $d, l, h, t$ are geometric factors derived from the scene configuration [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def precompute_scattering_tables(resolution, k_t, omega, phase_function, light_intensity):
    """
    Precompute 2D textures for the angular formulation of the radiative transfer equation.
    Maps geometric parameters to integrated scattering values for real-time lookup.
    """
    table = [[0.0 for _ in range(resolution)] for _ in range(resolution)]
    for i in range(resolution):
        for j in range(resolution):
            alpha = (i / resolution) * math.pi
            beta = (j / resolution) * math.pi
            # Geometric factors t, h, d, l, phi depend on camera/light setup
            t, h, d, l, phi = 1.0, 1.0, 1.0, 1.0, math.pi / 4.0
            gamma_0 = math.atan(-t / h)
            gamma_d = math.atan((d - t) / h)
            # Numerical integration of the angular formulation
            integral_value = 0.0
            num_steps = 100
            step = (math.pi / 2 - gamma_0) / num_steps
            for step_idx in range(num_steps):
                a = gamma_0 + step_idx * step
                mid = a + step / 2
                integrand = (k_t * omega * math.exp(-k_t * t) * gamma_d / (4 * math.pi * h)) * \
                            light_intensity(mid + beta) * phase_function(mid + beta) * \
                            math.exp(-k_t * h * math.cos(mid))
                integral_value += integrand * step
            table[i][j] = integral_value
    return table

def compute_silhouettes(objects, light_position):
    """
    Determine the silhouette of scene objects relative to the light source.
    This is the only step not done in hardware.
    """
    silhouettes = []
    for obj in objects:
        silhouette_edges = []
        for edge in obj.edges:
            if edge.normal.dot(light_position - edge.center) < 0:
                silhouette_edges.append(edge)
        silhouettes.append(silhouette_edges)
    return silhouettes

def render_volumetric_shadows(silhouettes, light_position, far_plane, stencil_buffer):
    """
    Render shadow planes in back-to-front order using spatial coherence and stencil buffer.
    """
    shadow_planes = []
    for edges in silhouettes:
        for edge in edges:
            direction = light_position - edge.center
            v1, v2 = edge.start, edge.end
            v3, v4 = v1 + direction * far_plane, v2 + direction * far_plane
            shadow_planes.append([v1, v2, v4, v3])
    # Sort planes by distance to camera for correct stencil accumulation
    shadow_planes.sort(key=lambda plane: sum(p.distance_to(camera.origin) for p in plane) / 4.0)
    for plane in shadow_planes:
        stencil_buffer.mark_inside(plane)

def render_scene(scene, camera, light, scattering_table, stencil_buffer):
    """
    Render the scene using simple shaders that sample precomputed tables and stencil data.
    """
    final_image = [[0.0 for _ in range(scene.width)] for _ in range(scene.height)]
    for y in range(scene.height):
        for x in range(scene.width):
            ray_origin = camera.origin
            ray_direction = camera.get_ray_direction(x, y)
            hit_point = scene.ray_intersect(ray_origin, ray_direction)
            if hit_point is None:
                continue
            op = hit_point.distance_to(ray_origin)
            sp = hit_point.distance_to(light.position)
            # Sample precomputed table for direct single scattering
            alpha_idx = int(ray_direction.angle_to(light.direction) * scattering_table.width)
            beta_idx = int(ray_direction.angle_to(camera.direction) * scattering_table.height)
            l_dss = scattering_table[alpha_idx][beta_idx]
            # Compute point radiance L(P)
            l_d = light.compute_phong(hit_point)
            l_iss = scattering_table[alpha_idx][beta_idx] # Simplified lookup for indirect
            l_p = l_iss + math.exp(-scene.k_t * sp) * l_d + scene.l_a * math.exp(-scene.k_t * sp)
            # Apply stencil buffer for volumetric shadows
            shadow_factor = 1.0 if stencil_buffer.is_marked(x, y) else 0.0
            l_oiss = l_dss * shadow_factor
            # Composite final radiance L_uP
            final_image[y][x] = l_dss + math.exp(-scene.k_t * op) * l_p + scene.l_a * math.exp(-scene.k_t * op) + l_oiss
    return final_image
```

**Edge Cases and Pitfalls**
Volume rendering methods using voxels or textured slices are not suitable for shafts of light with sharp edges, but this method addresses this by using shadow volumes [S1, unofficial]. Unlike methods that precompute shadow maps (e.g., Dobashi et al.), this method supports moving lights and animated objects as it does not rely on light-specific precomputation [S1, unofficial]. The method assumes homogeneous participating media defined all over the scene [S1, unofficial].

## Operating characteristics
*Time Complexity:* Real-time performance is achieved by replacing expensive runtime integration with texture lookups from precomputed 2D tables [S1, unofficial]. The complexity is dominated by the rendering of shadow volumes and the final shading pass, which are hardware-accelerated [S1, unofficial].
*Memory Complexity:* Requires very little additional texture memory compared to voxel-based methods, as only 2D lookup tables are stored [S1, unofficial].
*Strengths:* Supports dynamic scenes with moving lights and objects [S1, unofficial]. Avoids aliasing artifacts associated with shadow maps by using shadow volumes [S1, unofficial]. Integrates direct single scattering, indirect single scattering, and volumetric shadows [S1, unofficial]. Simple shader implementation suitable for integration into existing graphics engines [S1, unofficial].
*Limitations:* Assumes homogeneous media [S1, unofficial]. Assumes point light sources that are isotropic [S1, unofficial]. Requires computation of object silhouettes relative to the light [S1, unofficial].
*When to Use:* Suitable for real-time hardware rendering in computer games and graphics engines where realistic light beams and volumetric shadows are desired for dynamic scenes [S1, unofficial].
*When Not to Use:* Not suitable for scenes with heterogeneous media, complex light sources (e.g., area lights), or when multiple scattering effects are required [S1, unofficial].

## Background
The method was introduced by Venceslas Biri in 2006 at the 9th International Conference on Computer Games (CGAMES’06) [S1, unofficial]. It builds upon earlier work on single scattering, such as Blinn (1982) and Sun et al. [S1, unofficial]. While Sun et al. considered indirect single scattering, they ignored shadows [S1, unofficial]. Biri's method is the first to integrate direct single scattering, indirect single scattering, and volumetric shadows in a real-time hardware implementation [S1, unofficial]. It addresses the limitations of previous methods, such as the high memory cost of voxel-based approaches and the static-light limitation of shadow map-based methods [S1, unofficial].

## Sources
[S1] Real Time Single Scattering Effects, https://hal.science/hal-00622215v1, fetched 2026-10-26 (unofficial)
