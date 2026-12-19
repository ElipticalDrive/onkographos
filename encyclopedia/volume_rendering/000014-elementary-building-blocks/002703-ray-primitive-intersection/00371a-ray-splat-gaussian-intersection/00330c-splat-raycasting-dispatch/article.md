# Splat Raycasting Dispatch
## Overview
Splat Raycasting Dispatch determines which 3D Gaussian splats intersect a given ray and at what depth [S1, unofficial]. It solves the ray-primitive intersection problem for ellipsoidal splats, returning sorted distances and indices for subsequent shading [S1, unofficial]. It differs from [Exact Rational Ray-Surfel Evaluation](2915-exact-rational-ray-surfel-evaluation.md) by using floating-point arithmetic for speed, and from [Ray-splat Intersection with Numerical Stabilization](9972-ray-splat-intersection-with-numerical-stabilization.md) by relying on standard quadratic formula solutions without explicit stabilization guards [G].

## How it works
**Inputs:**
- `origin`: Ray origin $(O_x, O_y, O_z)$ as `f32` [S1, unofficial].
- `dir`: Ray direction $(D_x, D_y, D_z)$ as `f32` [S1, unofficial].
- `min_opacity`: Minimum opacity threshold for inclusion [S1, unofficial].
- `splats`: Array of splat data, packed as `u32` [S1, unofficial].
- `count`: Number of splats to process [S1, unofficial].

**Outputs:**
- `distances`: Array of `f32` intersection distances, sorted ascending [S1, unofficial].
- `indices`: Array of `u32` corresponding original splat indices [S1, unofficial].

**Data Structures:**
The implementation uses a fixed-capacity buffer structure `RaycastBuffers` [S1, unofficial]:
- `RAYCAST_BUFFER_COUNT`: Constant capacity, set to $65536$ [S1, unofficial].
- `splats`: `Vec<u32>` of size `RAYCAST_BUFFER_COUNT * 4` [S1, unofficial].
- `splats2`: `Vec<u32>` of size `RAYCAST_BUFFER_COUNT * 4` [S1, unofficial].
- `distances`: `Vec<f32>` of size `RAYCAST_BUFFER_COUNT` [S1, unofficial].
- `indices`: `Vec<u32>` with capacity `RAYCAST_BUFFER_COUNT` [S1, unofficial].
- `tables`: `RaycastTables` [S1, unofficial].

**Algorithm Steps:**
1. **Buffer Initialization**: Clear the `distances` and `indices` buffers to zero/empty state [S1, unofficial].
2. **Validation**: Ensure `count` (as `usize`) does not exceed `RAYCAST_BUFFER_COUNT`; if it does, an error is thrown [S1, unofficial].
3. **Buffer Extraction**: Extract subbuffers from the main splat arrays:
   - `subbuffer` corresponds to `splats[0..(4 * count)]` [S1, unofficial].
   - `subbuffer2` corresponds to `splats2[0..(4 * count)]` [S1, unofficial].
   These subbuffers contain the packed parameters for the splats to be tested [S1, unofficial].
4. **Dispatch**: Call the core intersection routine with the following arguments:
   - `subbuffer`, `subbuffer2`: The splat data [S1, unofficial].
   - `distances`, `indices`: Output arrays [S1, unofficial].
   - `origin`: $(O_x, O_y, O_z)$ [S1, unofficial].
   - `dir`: $(D_x, D_y, D_z)$ [S1, unofficial].
   - `min_opacity`: The opacity threshold [S1, unofficial].
   - `tables`: The lookup tables [S1, unofficial].
   - `near`, `far`: Clipping plane distances (inherited from parent context) [S1, unofficial].
5. **Return**: Return the `distances` array as a `Float32Array` view [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
RAYCAST_BUFFER_COUNT = 65536

def raycast_splat_dispatch(splats, splats2, count, origin, direction, min_opacity, tables, near, far):
    # 1. Validate count against buffer capacity
    if count > RAYCAST_BUFFER_COUNT:
        raise ValueError("Count exceeds buffer capacity")

    # 2. Initialize output buffers
    distances = [0.0] * RAYCAST_BUFFER_COUNT
    indices = [0] * RAYCAST_BUFFER_COUNT

    # 3. Extract subbuffers
    subbuffer = splats[0 : 4 * count]
    subbuffer2 = splats2[0 : 4 * count]

    # 4. Call the core intersection kernel
    # Core kernel performs ray-splat intersection and sorting; sources do not provide the internal implementation [S1, unofficial]
    # raycast_splat_ellipsoids(subbuffer, subbuffer2, distances, indices, origin, direction, min_opacity, tables, near, far)

    # 5. Return distances view
    return distances
```

## Subtopics

### Splat Raycasting Implementation
This variant describes the higher-level integration layer, typically used in JavaScript/WebAssembly contexts [S1, unofficial]. It handles coordinate transformation and batching [S1, unofficial].
- **Transformation**: Transforms ray origin and direction from world space to mesh space using the inverse of `matrixWorld` [S1, unofficial].
- **Batching**: Iterates over splat ranges via `splats.forEachRaycastRange`. It copies splat records into the buffer using `splats.copySplatRecords`, mapping original indices to `raycastVisibleIndices` [S1, unofficial].
- **Flush**: When buffer capacity is reached, it flushes to WASM by calling `raycast_splat_buffers` with the current batch [S1, unofficial].
- **Result Processing**: For each hit returned from WASM, it computes the world point via `ray.at(distance)` and stores distance, point, object, and original splat index in the `intersects` list [S1, unofficial].
- **Visible Indices**: Uses a `raycastVisibleIndices` `Uint32Array` to map buffer slot indices to original splat indices, sized to `buffer.length / 4` [S1, unofficial].
- **Parameter**: `minRaycastOpacity` defaults to $0.1$ and must be strictly less than $1.0$ [S1, unofficial].

## Operating characteristics
- **Complexity**: $O(N)$ for intersection testing where $N$ is the number of splats, plus sorting overhead [G]. The fixed buffer size ($65536$) limits batch size, potentially requiring multiple dispatches for larger scenes [S1, unofficial].
- **Performance**: Optimized for SIMD via WebAssembly using the `+simd128` target feature [S1, unofficial].
- **Limitations**: Fixed buffer capacity requires careful management of large scenes [S1, unofficial]. Precision relies on `f32` arithmetic, which may suffer from numerical instability in degenerate cases compared to rational methods [G].

## Background
Originating from the Gaussian-Splat-Lite project, this method provides a fast, WebAssembly-accelerated raycasting dispatch for 3D Gaussian Splatting rendering in web environments [S1, unofficial]. It leverages Rust's performance and WASM's portability to enable real-time rendering in browsers [S1, unofficial].

## Sources
[S1] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)
