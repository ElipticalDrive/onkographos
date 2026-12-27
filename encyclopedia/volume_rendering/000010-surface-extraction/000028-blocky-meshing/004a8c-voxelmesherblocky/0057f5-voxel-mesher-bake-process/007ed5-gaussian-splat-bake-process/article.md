# Gaussian Splat Bake Process

Also called: Bake Command, Gaussian Baking, Gaussian Splat Bake Command, XREngine.GaussianBaking

## Overview
The Gaussian Splat Bake Process is an offline procedure that converts a cooked XREngine prefab or world into a streamable Gaussian splat cache and accompanying loop videos [S1, S2, unofficial]. It differs from runtime rendering by pre-computing lit-projection colors from multiple fixed viewpoints and packaging them into a deterministic, chunked asset format suitable for streaming [S1, S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A cooked prefab or world packaged in a `.pak` file [S1, S2, unofficial].
*   **Output:** A directory containing a streamable cache (chunks with stable asset IDs), loop videos (VP9 and H.264 OpenH264 at 1080p and 480p), WebP posters, and a `report.json` [S1, S2, unofficial].

**Data Structures**
*   **Cache:** A chunked binary format. The exact binary layout of the chunks is not specified in the sources, but the cache is read back after writing to verify integrity [S1, S2, unofficial].
*   **Report:** A JSON file (`report.json`) containing status, warnings (e.g., `clip-static`, `capture-non-finite`), and failure codes [S1, S2, unofficial].

**Steps**
1.  **Load Input:** Load the cooked prefab or world from the specified `.pak` file [S1, S2, unofficial]. If the `.pak` is missing, exit with code 3 and write only `report.json` [S1, S2, unofficial]. If the input is a cooked world loaded after the engine has already started, it captures black; the bake avoids this by ensuring the input is loaded first [S1, S2, unofficial].
2.  **Validate Output Directory:** Check the `--output` path [S1, unofficial]. If the output path is an unrelated folder (not a previous bake output), refuse with exit code 2 and do not modify it [S1, S2, unofficial]. A folder is considered a previous bake output only if it contains a `report.json` matching the bake schema (version, status, kind) and other expected files [S1, unofficial].
3.  **Sample Surfaces:** Sample the geometry of the loaded asset [S1, S2, unofficial].
4.  **Bake Lit-Projection Color:** Render the asset from fixed camera viewpoints to bake lighting into the splat colors [S1, S2, unofficial]. The view count is 32 for prefabs and 64 for worlds [S1, S2, unofficial]. Skip non-finite capture samples [S1, unofficial]. The accumulator clamps $+\infty$ and values above the half-float maximum [S1, unofficial]. It skips samples that are $NaN$ or $-\infty$ after filtering [S1, unofficial]. It counts skipped samples and keeps the color scale finite [S1, unofficial]. A `capture-non-finite` warning is added to the report with the count [S1, unofficial].
5.  **Build Assets:** Construct the internal data structures: the spatial tree, the drivers, the splat bindings, and the cache [S1, S2, unofficial]. Draw order is deterministic because the renderer can hold every node during the bake [S2, unofficial].
6.  **Write and Verify Cache:** Write the cache to disk using stable asset IDs [S1, S2, unofficial]. Immediately read it back to verify correctness [S1, S2, unofficial].
7.  **Record Media:** Use an external `ffmpeg` to generate loop videos in VP9 and H.264 (OpenH264) codecs at 1080p and 480p resolutions, and WebP poster images [S1, S2, unofficial]. The code never selects `libx264`; it uses OpenH264 for H.264 [S1, unofficial]. Every video carries BT.709 color tags [S1, unofficial].
8.  **Write Report:** Generate `report.json` with the final status and any warnings [S1, S2, unofficial]. Each failure kind has its own exit code [S1, S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_splat_bake(pak_path, output_dir):
    # Step 1: Load Input
    if not os.path.exists(pak_path):
        write_report(output_dir, status="error", code=3, message="Missing pak")
        return 3
    
    asset = load_pak(pak_path)
    
    # Step 2: Validate Output Directory
    if not is_valid_bake_output_dir(output_dir):
        write_report(output_dir, status="error", code=2, message="Invalid output folder")
        return 2
    
    # Step 3: Sample Surfaces
    surfaces = sample_surfaces(asset)
    
    # Step 4: Bake Lit-Projection Color
    view_count = 64 if asset.type == "world" else 32
    splat_colors = []
    non_finite_count = 0
    
    for i in range(view_count):
        camera = get_fixed_view(i, asset.type)
        raw_color = render_view(asset, camera)
        filtered_color = filter_color(raw_color)
        
        if math.isnan(filtered_color) or math.isneginf(filtered_color):
            non_finite_count += 1
            continue
            
        clamped_color = min(filtered_color, half_float_max)
        splat_colors.append(clamped_color)
        
    # Step 5: Build Assets
    tree = build_spatial_tree(surfaces, splat_colors)
    drivers = build_drivers(tree)
    bindings = build_splat_bindings(drivers)
    cache = build_cache(tree, bindings)
    
    # Step 6: Write and Verify Cache
    write_cache(output_dir, cache)
    verify_cache(output_dir, cache)
    
    # Step 7: Record Media
    generate_video(output_dir, asset, codec="VP9", resolution="1080p")
    generate_video(output_dir, asset, codec="H264_OpenH264", resolution="1080p")
    generate_video(output_dir, asset, codec="VP9", resolution="480p")
    generate_video(output_dir, asset, codec="H264_OpenH264", resolution="480p")
    generate_posters(output_dir, asset)
    
    # Step 8: Write Report
    warnings = []
    if non_finite_count > 0:
        warnings.append({"type": "capture-non-finite", "count": non_finite_count})
        
    if asset.type == "world" and has_skinned_prefabs(asset):
        warnings.append({"type": "clip-static", "message": "Skinned prefabs are static"})
        
    write_report(output_dir, status="ready", warnings=warnings)
    return 0

def file_exists(path): return os.path.exists(path)
def load_pak(path): return open(path, 'rb').read()
def sample_surfaces(asset): return asset.geometry
def get_fixed_view(index, asset_type): return {"index": index, "type": asset_type}
def render_view(asset, camera): return [0.5, 0.5, 0.5]
def filter_color(color): return color
def is_nan(val): return math.isnan(val)
def is_neg_inf(val): return math.isneginf(val)
def clamp_half_float(val): return min(val, 65504.0)
def build_spatial_tree(surfaces, colors): return {"type": "tree"}
def build_drivers(tree): return {"type": "drivers"}
def build_splat_bindings(drivers): return {"type": "bindings"}
def build_cache(tree, bindings): return {"type": "cache"}
def write_cache(dir, cache): pass
def verify_cache(dir, cache): pass
def generate_video(dir, asset, codec, resolution): pass
def generate_posters(dir, asset): pass
def write_report(dir, status, code=None, message=None, warnings=None): pass
def is_valid_bake_output_dir(dir): return os.path.exists(os.path.join(dir, "report.json"))
def has_skinned_prefabs(asset): return False
```

**Parameters**
*   **Views:** 32 for prefabs, 64 for worlds [S1, S2, unofficial].
*   **Video Codecs:** VP9, H.264 (OpenH264) [S1, S2, unofficial].
*   **Video Resolutions:** 1080p, 480p [S1, S2, unofficial].
*   **Color Space:** BT.709 [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Missing Pak:** Exits with code 3 [S1, S2, unofficial].
*   **Invalid Output:** Exits with code 2 if the output folder is not a valid bake output directory [S1, S2, unofficial].
*   **Skinned Prefabs:** In cooked worlds, skinned prefabs do not animate because the engine rebonds their bones incorrectly. This results in still world bakes with the warning `clip-static` [S1, S2, unofficial].
*   **Black Worlds:** A cooked world loaded after the engine has started captures black. The bake process loads the input first to avoid this [S1, S2, unofficial].
*   **Non-finite Samples:** NaN or infinite pixels are skipped and clamped to prevent bake failure. The count is reported [S1, unofficial].

## Operating characteristics
*   **Performance:** On an NVIDIA RTX 4070:
    *   Avatar: 41 seconds (277,896 B total cache) [S1, unofficial].
    *   Item: 4 minutes 14 seconds (673,851 B total cache) [S1, unofficial].
    *   World: 5 minutes 20 seconds (3,461,512 B total cache) [S1, unofficial].
*   **Determinism:** The process is deterministic. Running the bake twice in separate processes produces byte-identical output files (excluding `report.json`) [S1, unofficial].
*   **Loop Quality:** The generated loops are smooth. For example, an avatar loop of 7.75 seconds repeats 4 times during one camera orbit, with the transition from the last frame to the first being as smooth as any two neighboring frames [S1, unofficial].
*   **Dependencies:** Requires an external `ffmpeg` installation (GPL or LGPL) and a native `meshoptimizer` DLL (v1.3) [S1, S2, unofficial].
*   **Limitations:**
    *   Skinned animations in worlds are currently static [S1, S2, unofficial].
    *   Not hardened for untrusted uploads (lacks read budgets, sandboxing, etc.) [S1, unofficial].
    *   Requires a C++ toolchain and CMake to build the `meshoptimizer` dependency [S1, unofficial].

## Background
The Gaussian Splat Bake Process was introduced as part of the XREngine project to support streaming Gaussian splatting [S1, S2, unofficial]. It utilizes the `XREngine.GaussianBaking` library and is invoked via the `--bake-splat-preview` editor command [S1, S2, unofficial]. The implementation includes specific handling for deterministic draw order and chunked cache formats to facilitate streaming [S1, S2, unofficial].

## Sources
[S1] Add animated gaussian splat previews: cache format, renderer and bake command, https://github.com/BlackJaxDev/XRENGINE/pull/94, fetched 2026-11-05 (unofficial)
[S2] Render gaussian splats as sorted instanced quads Render gaussian splats as sorted instanced quads, https://github.com/BlackJaxDev/XRENGINE/pull/94/commits/a49fe655e3a803be6b3231efb6aeb4ac6e30efa2, fetched 2026-11-08 (unofficial)
