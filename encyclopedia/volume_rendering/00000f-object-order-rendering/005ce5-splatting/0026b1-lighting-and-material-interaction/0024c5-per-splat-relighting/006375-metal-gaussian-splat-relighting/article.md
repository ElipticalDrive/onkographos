# Metal Gaussian Splat Relighting

Also called: MetalSplatter, Ref-Gaussian Relighting

## Overview
Metal Gaussian Splat Relighting adds physically based rendering (PBR) materials and dynamic indirect lighting to Gaussian Splatting [S1, unofficial]. It solves the limitation of standard 3D Gaussian Splatting, which relies on spherical harmonics (SH) for view-dependent color but lacks material definitions for realistic light interaction [S1, unofficial]. By integrating PBR shading and Ambient Sphere Gaussians (ASG) for indirect illumination, this method enables dynamic relighting of splat clouds [S1, unofficial]. It distinguishes itself from sibling methods like [Soft-Lit Sphere Sprite Generator](21588-soft-lit-sphere-sprite-generator.md) by using explicit material properties and environment maps rather than pre-computed sprite lighting [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:** Splat data containing position, 2DGS surfel geometry or covariance, SH coefficients, and optional PBR material properties [S1, unofficial]. Lighting data includes a prefiltered environment map for indirect lighting, an irradiance environment map, a BRDF LUT, and the camera position [S1, unofficial]. Relighting configuration provides flags for enabling/disabling relighting, the SH degree, and material buffer availability [S1, unofficial].
**Outputs:** A linear HDR RGB color buffer with alpha, ready for presentation where tonemapping and exposure are handled in a separate post-process pass [S1, unofficial].

### Data Structures
**ChunkedSplatIndex** identifies a specific splat within a chunk [S1, unofficial]. It is 8 bytes total: `chunkIndex` is a `UInt16` (2 bytes), `_padding` is a `UInt16` (2 bytes), and `splatIndex` is a `UInt32` (4 bytes) [S1, unofficial].
**SplatChunk** contains batches of splats and their associated data [S1, unofficial]. It holds a `splats` array, an optional `materials` pointer (if `nullptr`, standard 3DGS SH color is used), a `shCoefficients` buffer, an `shDegree` integer, an `enabled` boolean flag, and a `splatCount` integer [S1, unofficial].
**SplatMaterial** defines PBR properties for a splat [S1, unofficial]. It contains `albedo` (`float3`), `roughness` (`float`), `metallic` (`float`), and `normal` (`float3`) [S1, unofficial].
**Splat** holds basic geometric and radiometric data [S1, unofficial]. It contains `position` (`float3`), `shCoefficients` (array), and `color` (`float4` RGBA for base color and opacity when SH degree is 0) [S1, unofficial].

### Numbered Steps
1. **Vertex Shader: Splat Identification and Validation** Calculate `splatID` from `instanceID`, `uniforms.indexedSplatCount`, and `vertexID` [S1, unofficial]. If `splatID >= uniforms.splatCount`, return a fragment with position `(1, 1, 0, 1)` to discard [S1, unofficial]. Retrieve `ChunkedSplatIndex` from `splatIndexArray` using `splatID` [S1, unofficial]. If `idx.chunkIndex >= uniforms.chunkCount`, return a discard position [S1, unofficial]. Retrieve `ChunkInfo` for `idx.chunkIndex` [S1, unofficial]. If `idx.splatIndex >= chunk.splatCount`, return a discard position [S1, unofficial]. If `chunk.enabled` is false, return a discard position [S1, unofficial].
2. **Vertex Shader: Data Retrieval and SH Evaluation** Retrieve the `Splat` from `chunk.splats[idx.splatIndex]` [S1, unofficial]. Call `splatVertex` with the splat, uniforms, `vertexID % 4`, `chunk.shCoefficients`, `chunk.shDegree`, and `idx.splatIndex` to compute `FragmentIn` [S1, unofficial].
3. **Vertex Shader: PBR Relighting (Conditional)** If `relight.enabled != 0` and `chunk.materials != nullptr`, retrieve `SplatMaterial` from `chunk.materials[idx.splatIndex]` [S1, unofficial]. Call `shadePBR` with `out.color.rgb`, `material`, `splat.position`, `uniforms.cameraPosition`, `relight`, `prefilteredEnv`, `irradianceEnv`, `brdfLUT`, and `iblSampler` to update `out.color.rgb` [S1, unofficial].
4. **Fragment Shader: Alpha Compositing** Calculate `alpha` using `splatFragmentAlpha` with `in.relativePosition` and `in.color.a` [S1, unofficial]. Return `half4(alpha * in.color.rgb, alpha)` [S1, unofficial].

### Formulas and Parameters
**Spherical Harmonics (SH) Coefficients** The number of coefficients depends on the SH degree, stored as `Float16` [S1, unofficial]. SH Degree 1 uses 9 Float16 values per splat (3 coefficients × 3 RGB) [S1, unofficial]. SH Degree 2 uses 24 Float16 values per splat (8 coefficients × 3 RGB, cumulative) [S1, unofficial]. SH Degree 3 uses 45 Float16 values per splat (15 coefficients × 3 RGB, cumulative) [S1, unofficial].
**ASG Coefficients** Use 160 Float16 values per splat (32 lobes × 5 channels, lobe-major), consuming approximately 320 bytes per splat [S1, unofficial].
**Normal Orientation for 2DGS/Ref-Gaussian** For 2DGS surfels, normals are sign-ambiguous because disks are two-sided [S1, unofficial]. To prevent shading noise, compute the centroid of all splat positions in the chunk [S1, unofficial]. For each splat, calculate $d = \mathbf{n} \cdot (\mathbf{p} - \mathbf{c})$ where $\mathbf{n}$ is the normal, $\mathbf{p}$ is the splat position, and $\mathbf{c}$ is the centroid [S1, unofficial]. If $d < 0$, flip the normal sign: $\mathbf{n} = -\mathbf{n}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Metal Gaussian Splat Relighting - Vertex and Fragment Shader Logic

def vertex_shader(instance_id, vertex_id, uniforms, splat_index_array, chunk_array):
    # Step 1: Splat Identification and Validation
    splat_id = instance_id % uniforms.indexed_splat_count
    if splat_id >= uniforms.splat_count:
        return discard_fragment(position=(1.0, 1.0, 0.0, 1.0))

    chunked_idx = splat_index_array[splat_id]
    if chunked_idx.chunk_index >= uniforms.chunk_count:
        return discard_fragment()

    chunk = chunk_array[chunked_idx.chunk_index]
    if chunked_idx.splat_index >= chunk.splat_count:
        return discard_fragment()
    if not chunk.enabled:
        return discard_fragment()

    # Step 2: Data Retrieval and SH Evaluation
    splat = chunk.splats[chunked_idx.splat_index]
    fragment_in = splat_vertex(
        splat=splat,
        uniforms=uniforms,
        vertex_offset=vertex_id % 4,
        sh_coefficients=chunk.sh_coefficients,
        sh_degree=chunk.sh_degree,
        splat_index=chunked_idx.splat_index
    )

    # Step 3: PBR Relighting (Conditional)
    if uniforms.relight_enabled and chunk.materials is not None:
        material = chunk.materials[chunked_idx.splat_index]
        # Ensure normal is oriented outward for 2DGS/Ref-Gaussian
        if chunk.sh_degree > 0:
            material.normal = orient_normal(material.normal, splat.position, chunk.centroid)

        shade_pbr(
            out_color=fragment_in.color.rgb,
            material=material,
            splat_position=splat.position,
            camera_position=uniforms.camera_position,
            relight=uniforms.relight,
            prefiltered_env=uniforms.prefiltered_env,
            irradiance_env=uniforms.irradiance_env,
            brdf_lut=uniforms.brdf_lut,
            ibl_sampler=uniforms.ibl_sampler
        )

    return fragment_in

def fragment_shader(fragment_in):
    # Step 4: Alpha Compositing
    alpha = splat_fragment_alpha(fragment_in.relative_position, fragment_in.color.a)
    return half4(alpha * fragment_in.color.rgb, alpha)

def orient_normal(normal, position, centroid):
    """Orient normal outward from the cloud centroid."""
    to_centroid = centroid - position
    if dot(normal, to_centroid) < 0:
        return -normal
    return normal

def shade_pbr(out_color, material, position, camera_position, relight, prefiltered_env, irradiance_env, brdf_lut, ibl_sampler):
    """Computes PBR shading with indirect lighting. Exact PBR math not given in sources."""
    # Indirect lighting uses prefiltered_env and irradiance_env
    # Direct lighting and BRDF evaluation are handled here
    pass

def splat_vertex(splat, uniforms, vertex_offset, sh_coefficients, sh_degree, splat_index):
    """Evaluates SH coefficients to determine base color and opacity."""
    pass

def splat_fragment_alpha(relative_position, base_alpha):
    """Calculates alpha based on relative position and base alpha."""
    pass

def discard_fragment(position=None):
    """Returns a discard signal with optional clip position."""
    pass

def half4(r, g, b, a):
    """Simple vector container for RGBA."""
    return (r, g, b, a)
```

### Edge Cases and Pitfalls
**2DGS Normal Ambiguity** 2DGS surfels have sign-ambiguous normals because disks are two-sided [S1, unofficial]. If not corrected, normals point randomly inward or outward, causing noise in shading [S1, unofficial]. The solution is to orient normals consistently outward from the cloud centroid [S1, unofficial].
**Missing ASG Coefficients** Missing ASG coefficients in a chunk can cause unbounded reflections in the shader (e.g., `exp(ep - 3)`) [S1, unofficial]. The solution is to fill missing ASG data with zeros [S1, unofficial].
**Precision** SH coefficients are stored as `Float16` [S1, unofficial]. For high dynamic range scenes, ensure that the accumulation of SH terms does not lose precision [G].

## Operating characteristics
**Time Complexity** $O(N)$ where $N$ is the number of splats, with each splat processed in constant time per fragment [S1, unofficial]. Shading cost depends on the complexity of the PBR evaluation and environment map sampling [G].
**Memory Complexity** $O(N)$ for splat data, with additional memory for PBR materials and ASG coefficients [S1, unofficial]. ASG coefficients add approximately 320 bytes per splat [S1, unofficial].
**Measured Performance** Not given in the sources.
**Scaling** Scales linearly with the number of splats, and chunking allows for efficient culling and batch processing [S1, unofficial].
**Strengths** Enables dynamic relighting with PBR materials and supports indirect lighting via ASG [S1, unofficial]. Runs in real-time on mobile GPUs using the Metal API [S1, unofficial].
**Limitations** Requires additional memory for materials and ASG coefficients, and 2DGS normal orientation requires a centroid calculation pass [S1, unofficial].
**When to use** When realistic material appearance and dynamic lighting are required for Gaussian Splatting scenes [S1, unofficial].
**When not to use** When memory is constrained and ASG coefficients cannot be afforded, or when static lighting is sufficient and SH-only rendering is preferred [S1, unofficial].

## Background
Metal Gaussian Splat Relighting is an implementation of PBR relighting for Gaussian Splatting, specifically designed for the Metal API [S1, unofficial]. It is associated with the "MetalSplatter" and "Ref-Gaussian" projects [S1, unofficial]. The method extends standard 3D Gaussian Splatting by adding PBR materials and ASG for indirect lighting, enabling dynamic relighting [S1, unofficial]. It is used in real-time rendering applications, particularly on Apple devices, where Metal is the primary graphics API [S1, unofficial].

## Sources
[S1] john-rocky/MetalGaussianSplatRelighting, https://github.com/john-rocky/MetalGaussianSplatRelighting, fetched 2026-10-27 (unofficial)
