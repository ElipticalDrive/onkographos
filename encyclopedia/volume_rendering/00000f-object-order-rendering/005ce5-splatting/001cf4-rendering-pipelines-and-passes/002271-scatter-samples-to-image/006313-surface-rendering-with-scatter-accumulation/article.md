# Surface Rendering with Scatter Accumulation
Also called: Scatter Accumulation for Surface Properties

## Overview
This method is a rendering pass that queries surface properties (albedo, BRDF, normals) at hit points and scatters them into per-ray maps using a scatter operation, handling optional noise jittering and relighting outputs [S1, unofficial]. It operates on discrete surface intersections to extract material properties and visibility masks for downstream relighting or metric evaluation [S1, unofficial].

## How it works
**Inputs:**
- Ray hit data: positions, normals, intersection masks (`intersect_mask`), and ray indices [S1, unofficial].
- Model parameters: `noise_std`, `albedo_scales`, `render_cfg` flags (`relight_olat`, `relight_probes`, `relight_env_map`, `white_bkgd`) [S1, unofficial].
- Hit properties: raw albedo, BRDF parameters, and normals queried at hit points [S1, unofficial].

**Outputs:**
- Per-ray maps: `rgb`, `lvis` (light visibility), `normals`, `albedo`, `brdfprop` [S1, unofficial].
- Optional relighting maps: `olat` (object-local albedo), `probe` (probe contributions), `env` (environment map contributions) [S1, unofficial].
- Accumulation mask: `acc_map` indicating valid hits [S1, unofficial].

**Data Structures:**
- Maps are stored as tensors with shape `(B, N_rays, ...)` where `B` is batch size and `N_rays` is the number of rays [S1, unofficial].
- `rgb`: `(B, N_rays, 3)` [S1, unofficial].
- `lvis`: `(B, N_rays, 1)` or `(B, N_rays, 3)` depending on implementation [S1, unofficial].
- `normals`: `(B, N_rays, 3)` [S1, unofficial].
- `albedo`: `(B, N_rays, 3)` [S1, unofficial].
- `brdfprop`: `(B, N_rays, N_brdf_params)` [S1, unofficial].
- `olat`: `(B, N_rays, 512, 3)` if enabled [S1, unofficial].
- `probe`: `(B, N_rays, N_probes, 3)` if enabled [S1, unofficial].
- `env`: `(B, N_rays, N_env_coeffs, 3)` if enabled [S1, unofficial].
- `acc_map`: `(B, N_rays)` boolean or float mask [S1, unofficial].

**Steps:**
1. **Query Properties:** Use `batchify_query` to retrieve albedo, BRDF, and normals at hit points [S1, unofficial]. If `model.noise_std > 0`, also query jittered versions: `albedo_jitter` and `brdf_z_jitter` [S1, unofficial].
2. **Scale Albedo:** If `albedo_scales` is provided, apply scaling: `albedo = albedo_scales.reshape(1, 3) * albedo` [S1, unofficial].
3. **Squeeze Dimensions:** Remove batch/ray dimensions from hit properties to prepare for rendering: `albedo_hit = albedo.squeeze(-2).squeeze(0)` [S1, unofficial].
4. **Render Surface Points:** Call `model.render_surf_pts` with hit positions, albedo, BRDF props, and normals to compute RGB, `olat`, `probe`, `env`, and `lvis` [S1, unofficial].
5. **Identify Hits:** Determine valid hit indices using `torch.where(intersect_mask)[0]` [S1, unofficial].
6. **Scatter Hit Properties:** Use `scatter_nd` to scatter hit properties into full ray maps: `rgb`, `lvis`, `normals`, `albedo`, and `brdfprop` [S1, unofficial].
7. **Scatter Jittered Maps:** If noise is enabled, scatter `albedo_jitter` and `brdf_z_jitter` into their respective maps [S1, unofficial].
8. **Conditionally Scatter Relighting Maps:** Based on `render_cfg` flags, scatter `olat`, `probe`, and `env` maps if `relight_olat`, `relight_probes`, or `relight_env_map` are true [S1, unofficial].
9. **Initialize Non-Hit Rays:** For rays with no intersection, initialize all maps to zeros with appropriate shapes (e.g., `olat_map` shape `(B, N_rays, 512, 3)` if enabled) [S1, unofficial].
10. **Accumulation and Background Compensation:** Compute `acc_map` from `intersect_mask` [S1, unofficial]. If `white_bkgd` is true, apply white background compensation: `rgb_map = rgb_map + (1.0 - acc_map[..., None])` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def surface_render_with_scatter_accumulation(
    intersect_mask, hit_albedo, hit_brdf, hit_normals, hit_positions,
    model, render_cfg, albedo_scales=None, noise_std=0.0, B=1, N_rays=1,
    N_brdf=0, N_probe=0, N_env=0
):
    # Step 1: Query properties
    albedo = hit_albedo.clone()
    brdf = hit_brdf.clone()
    normals = hit_normals.clone()
    albedo_jitter, brdf_z_jitter = None, None
    if noise_std > 0:
        # query_jittered_versions applies noise jittering to albedo and BRDF [S1, unofficial]
        albedo_jitter = albedo + noise_std * torch.randn_like(albedo)
        brdf_z_jitter = brdf + noise_std * torch.randn_like(brdf)

    # Step 2: Scale albedo
    if albedo_scales is not None:
        albedo = albedo_scales.reshape(1, 3) * albedo

    # Step 3: Squeeze dimensions
    albedo_hit = albedo.squeeze(-2).squeeze(0)
    normals_hit = normals.squeeze(-2).squeeze(0)
    brdf_hit = brdf.squeeze(-2).squeeze(0)

    # Step 4: Render surface points
    rgb, olat, probe, env, lvis = model.render_surf_pts(
        hit_positions, albedo_hit, brdf_hit, normals_hit
    )

    # Step 5: Identify hits
    hit_indices = torch.where(intersect_mask)[0]

    # Step 6: Scatter hit properties
    rgb_map = torch.zeros((B, N_rays, 3))
    lvis_map = torch.zeros((B, N_rays, 1))
    normals_map = torch.zeros((B, N_rays, 3))
    albedo_map = torch.zeros((B, N_rays, 3))
    brdfprop_map = torch.zeros((B, N_rays, N_brdf))

    # scatter_nd: scatter values into the map at hit_indices [S1, unofficial]
    rgb_map[hit_indices] = rgb
    lvis_map[hit_indices] = lvis
    normals_map[hit_indices] = normals_hit
    albedo_map[hit_indices] = albedo_hit
    brdfprop_map[hit_indices] = brdf_hit

    # Step 7: Scatter jittered maps
    albedo_jitter_map = torch.zeros((B, N_rays, 3))
    brdf_z_jitter_map = torch.zeros((B, N_rays, N_brdf))
    if noise_std > 0:
        albedo_jitter_map[hit_indices] = albedo_jitter
        brdf_z_jitter_map[hit_indices] = brdf_z_jitter

    # Step 8: Conditionally scatter relighting maps
    olat_map, probe_map, env_map = None, None, None
    if render_cfg.relight_olat:
        olat_map = torch.zeros((B, N_rays, 512, 3))
        olat_map[hit_indices] = olat
    if render_cfg.relight_probes:
        probe_map = torch.zeros((B, N_rays, N_probe, 3))
        probe_map[hit_indices] = probe
    if render_cfg.relight_env_map:
        env_map = torch.zeros((B, N_rays, N_env, 3))
        env_map[hit_indices] = env

    # Step 9: Accumulation and background compensation
    acc_map = intersect_mask.float()
    if render_cfg.white_bkgd:
        rgb_map = rgb_map + (1.0 - acc_map[..., None])

    return {
        'rgb': rgb_map, 'lvis': lvis_map, 'normals': normals_map,
        'albedo': albedo_map, 'brdfprop': brdfprop_map,
        'olat': olat_map, 'probe': probe_map, 'env': env_map,
        'acc_map': acc_map
    }
```

**Edge Cases and Pitfalls:**
- **Boundaries:** Ensure that `scatter_nd` handles boundary conditions correctly, especially when hit indices are out of bounds [S1, unofficial].
- **Degenerate Input:** Handle cases where `intersect_mask` is all False (no hits) by initializing maps to zeros and skipping scattering steps [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Not given in the sources [S1, unofficial].
- **Strengths:** Direct extraction of surface properties, support for noise jittering, and flexible relighting options [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to Use:** Not given in the sources [S1, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
This method originates from the L-Tracing framework, which focuses on surface-based rendering and property extraction [S1, unofficial]. It is used in research contexts for evaluating novel view synthesis, material estimation, and relighting techniques [S1, unofficial].

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
