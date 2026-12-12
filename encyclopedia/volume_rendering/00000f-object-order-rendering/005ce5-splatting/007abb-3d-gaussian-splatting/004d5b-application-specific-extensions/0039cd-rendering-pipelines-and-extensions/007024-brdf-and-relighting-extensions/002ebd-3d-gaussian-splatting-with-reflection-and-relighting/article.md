# 3D Gaussian Splatting with Reflection and Relighting

Also called: Gaussian-Shader, 3DGS-DR, IRGS, Relightable 3D Gaussians, GS-IR

## Overview
This method extends 3D Gaussian Splatting (3DGS) by incorporating classical physically based rendering (PBR) concepts to address limitations with highly reflective surfaces and enable relighting under novel illumination [S1][S2, unofficial]. Unlike standard 3DGS, which bakes lighting into spherical harmonics via an emission-absorption model, this approach decomposes geometry, material, and lighting, allowing for dynamic specular shading synthesis [S1, S3]. It distinguishes itself from NeRF-based PBR methods by leveraging the Gaussian kernel’s natural normal estimation, avoiding the time-consuming training and slow rendering speeds associated with gradient-based normal estimation in volumetric representations [S3].

## How it works
**Inputs:**
*   Optimized 3D Gaussian primitives (position, covariance, opacity, view-dependent color) [G].
*   Scene environment map (lighting) [S1][S2, unofficial].
*   Camera parameters [G].

**Outputs:**
*   Relit image with accurate specular reflections and interreflections [S1][S2, unofficial].

**Data Structures:**
Each Gaussian $i$ is augmented with the following fields:
1.  **Albedo** ($\rho_i$): Per-Gaussian diffuse albedo [S2, unofficial].
2.  **Roughness** ($\alpha_i$): Per-Gaussian surface roughness [S2, unofficial].
3.  **Metallic** ($m_i$): Per-Gaussian metallic factor [S2, unofficial].
4.  **Normal** ($\mathbf{n}_i$): Per-Gaussian surface normal [S2, unofficial].
5.  **Scene Lighting** ($L_e$): Environment map or learned lighting field [S2, unofficial].

**Normal Estimation:**
The normal $\mathbf{n}_i$ is derived from the Gaussian kernel's shape, specifically corresponding to the shortest axis of the Gaussian covariance ellipsoid [S3]. This provides a robust normal estimate without additional differentiable surface reconstruction or expensive gradient computations [S3].

**Rendering Steps:**
1.  **Primary Ray Casting:** For each pixel, cast a primary ray from the camera [G].
2.  **Gaussian Splatting:** Project Gaussians onto the image plane and compute their contribution based on opacity and projected covariance [G].
3.  **BRDF Evaluation:** At the intersection point or centroid of the Gaussian, evaluate the BRDF using the stored albedo, roughness, metallic, and normal [S2, unofficial].
4.  **Lighting Integration:** Sample the environment map for direct illumination [S1]. Model indirect lighting using spherical harmonics or additional environment map samples [S1].
5.  **Secondary Rays:** Integrate secondary rays (reflections and refractions) spawned upon primary ray interactions with Gaussians using ray tracing techniques to model interreflections [S1].
6.  **Compositing:** Alpha-composite the contributions of all splatted Gaussians along the ray to produce the final pixel color [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_relit_gaussians(camera, gaussians, env_map):
    H, W = camera.resolution
    image = [[0.0, 0.0, 0.0] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            ray_origin = camera.position
            ray_direction = camera.get_ray_direction(x, y)
            contributing = [g for g in gaussians if dot(g.pos - ray_origin, ray_direction) > 0]
            contributing.sort(key=lambda g: dot(g.pos - ray_origin, ray_direction))
            acc_color = [0.0, 0.0, 0.0]
            acc_opacity = 0.0
            for g in contributing:
                proj_mean = project_position(g.pos, camera)
                proj_cov = project_covariance(g.cov, camera, g.pos)
                dx, dy = x - proj_mean[0], y - proj_mean[1]
                dist_sq = dx*dx*proj_cov[0][0] + 2*dx*dy*proj_cov[0][1] + dy*dy*proj_cov[1][1]
                weight = exp(-0.5 * dist_sq) * g.opacity
                if acc_opacity + weight * (1 - acc_opacity) >= 1.0:
                    break
                normal = get_shortest_axis(g.cov)
                reflected_dir = reflect(ray_direction, normal)
                direct_light = env_map(reflected_dir)
                F0 = mix(vec3(0.04), g.albedo, g.metallic)
                F = fresnel_schlick(max(dot(ray_direction, normal), 0.0), F0)
                diffuse = g.albedo * (1 - F) * (1 - g.metallic)
                specular = F * sample_specular(env_map, reflected_dir, g.roughness)
                color = (diffuse + specular) * direct_light
                alpha = weight * (1 - acc_opacity)
                acc_color = [acc_color[i] + alpha * color[i] for i in range(3)]
                acc_opacity += alpha
            image[y][x] = acc_color
    return image

def project_position(pos, camera):
    return camera.project_point(pos)

def project_covariance(cov, camera, pos):
    J = camera.jacobian(pos)
    W = camera.world_to_view_matrix()
    T = W @ J
    cov_view = T @ cov @ T.T
    return cov_view[:2, :2]

def get_shortest_axis(cov):
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    return eigenvectors[:, np.argmin(eigenvalues)]

def fresnel_schlick(cos_theta, F0):
    return F0 + (1.0 - F0) * pow(1.0 - cos_theta, 5.0)

def sample_specular(env_map, dir, roughness):
    return env_map(dir)
```

**Edge Cases and Pitfalls:**
*   **Normal Degeneracy:** If a Gaussian is highly anisotropic or degenerate, the shortest axis may be unstable [G]. Training uses an anisotropy loss to cap the stretching ratio and mitigate artifacts from rotational deformation [S3].
*   **Interreflection Complexity:** Modeling secondary rays with Gaussians requires efficient ray-Gaussian intersection tests and increases computational cost [S1].
*   **Precision:** High dynamic range lighting and metallic materials require careful handling of numerical precision in BRDF evaluation [G].

## Operating characteristics
*   **Time Complexity:** Rendering is dominated by Gaussian splatting, which is $O(N)$ per pixel where $N$ is the number of contributing Gaussians [G]. BRDF evaluation and environment map sampling add constant overhead per Gaussian [G]. Secondary ray tracing adds additional cost proportional to the number of bounces and intersected Gaussians [S1].
*   **Memory Complexity:** Storage increases by a constant factor per Gaussian to store albedo, roughness, metallic, and normal [S2, unofficial].
*   **Performance:** Offers faster training and rendering compared to NeRF-based PBR methods due to the explicit nature of Gaussians and efficient normal estimation [S3].
*   **Strengths:** High-quality specular reflections, support for relighting, efficient normal estimation, and compatibility with existing 3DGS pipelines [S1, S3].
*   **Limitations:** Relies on the assumption that Gaussians approximate surface geometry well for normal estimation [S3].

## Background
The method originates from the need to extend 3D Gaussian Splatting beyond diffuse, baked-lighting scenes to support physically based rendering and relighting [S1]. Early 3DGS used an emission-absorption model, limiting its ability to render reflective surfaces [S1]. Subsequent works like Gaussian-Shader, 3DGS-DR, and IRGS introduced BRDF parameters and environment lighting to enable dynamic specular shading [S1, S3]. The key insight was leveraging the Gaussian kernel's covariance to derive normals, avoiding the computational overhead of NeRF-based normal estimation [S3]. This approach has been applied in various contexts, including fluid simulation and solid object rendering, demonstrating its versatility [S3].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
