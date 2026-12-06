# Progressive Ray Tracing
Also called: Progressive Path Tracing with Preview Scaling, Progressive Refinement Ray Casting

## Overview
Progressive ray tracing is a technique for producing lower quality images which are then improved with time [S2, unofficial]. It addresses interactive volume rendering by computing only a subset of rays during user interaction and progressively filling in the remaining pixels when interaction stops [S3, book]. Unlike its parent [Checkerboard Progressive Rendering](4836-checkerboard-progressive-rendering.md), which reduces per-frame compute by tracing only half the pixels each frame while blending results over time, progressive ray tracing typically uses spatial subsampling (computing every $n$-th ray) combined with interpolation during interaction, followed by full-resolution refinement [S3, book].

## How it works
**Inputs and Outputs:**
- **Inputs:** Image resolution, preview scaling factor (`pratio`), total sample count (`samples`), and exposure value [S1, unofficial]. Scene geometry, density, emission, and camera parameters are standard inputs [G].
- **Outputs:** Tonemapped pixel buffers stored in `app->display` [S1, unofficial].

**Data Structures:**
- `app->render`: 2D array/vector indexed by `{i, j}` (x, y) storing pixel values before tonemapping [S1, unofficial].
- `app->display`: 2D array/vector indexed by `{i, j}` storing tonemapped pixel values for display [S1, unofficial].
- `pprms`: Preview state structure containing `resolution` and `samples` [S1, unofficial].
- `pstate`: Temporary render state for preview tracing [S1, unofficial].
- `app->render_state`: Full-resolution render state for progressive refinement [S1, unofficial].

**Parameters:**
- `pratio`: Integer preview scaling factor. Preview resolution is divided by this value. Range: 1 to 64 [S1, unofficial].
- `exposure`: Float tonemapping exposure value. Range: -5 to 5 [S1, unofficial].
- `samples`: Integer total sample count for progressive rendering. Range: 16 to 4096 [S1, unofficial].

**Steps:**
1. **Initialize Preview State:** Set the preview resolution by dividing the application resolution by `pratio` and set preview samples to 1 [S1, unofficial].
2. **Trace Preview Samples:** During user interaction, trace rays into the temporary preview state using the reduced resolution [S1, unofficial].
3. **Subsample During Interaction:** Compute only every $n$-th ray along each image dimension and use interpolation to fill in the remaining pixels [S3, book].
4. **Downsample Preview to Full Resolution:** Iterate over full image coordinates `(i, j)`, map to preview coordinates `(pi, pj)` using clamped division, copy to the render buffer, and apply tonemapping [S1, unofficial].
5. **Launch Asynchronous Worker Loop:** Start a background loop to progressively render full-resolution samples, updating a progress fraction, tracing with a stop flag, and copying/tonemapping the result each iteration [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def progressive_ray_tracing(app, pratio, samples, exposure):
    # 1. Initialize preview state
    pprms_resolution = app.resolution // pratio
    pprms_samples = 1

    # 2. Trace preview samples during interaction
    trace_samples(pstate, app.scene, app.camera, pprms_resolution, pprms_samples)

    # 3. Subsample during interaction: compute every n-th ray, interpolate rest [S3, book]

    # 4. Downsample preview to full resolution and display
    for i in range(app.resolution.x):
        for j in range(app.resolution.y):
            pi = clamp(i // pratio, 0, pstate.render.size.x - 1)
            pj = clamp(j // pratio, 0, pstate.render.size.y - 1)
            app.render[i, j] = pstate.render[pi, pj]
            app.display[i, j] = tonemap(app.render[i, j], exposure)

    # 5. Asynchronous worker loop for progressive refinement
    for sample in range(samples):
        app.progress = sample / samples
        trace_samples(app.render_state, app.scene, app.camera, app.params, app.render_stop)
        if app.render_stop:
            return
        for i in range(app.resolution.x):
            for j in range(app.resolution.y):
                app.render[i, j] = app.render_state.render[i, j]
                app.display[i, j] = tonemap(app.render[i, j], exposure)
```

**Edge Cases and Pitfalls:**
- **Precision:** Clamping indices during downsampling prevents out-of-bounds access but may introduce aliasing if `pratio` is large [S1, unofficial].
- **Boundaries:** Ensure `pratio` is within [1, 64] to avoid excessive blur or performance issues [S1, unofficial].
- **Degenerate Input:** If `samples` is 1, no progressive refinement occurs, and the preview is displayed directly [S1, unofficial].

## Subtopics

### [FBSlabs](16350-fbslabs.md)
FBSlabs is a progressive ray casting technique that refines a low-resolution volume rendering into high resolution by splitting each ray into segments of fixed length (slabs) and rendering them in front-to-back order over subsequent frames. It addresses the problem of interactive volume rendering on mobile and low-performance devices by distributing the computational workload of high-resolution ray casting across multiple frames, ensuring a constant frame rate during user interaction. Unlike sibling methods such as [STiles](9724-stiles.md), which sort screen-space tiles by cost, FBSlabs distributes work uniformly across all pixels per frame, making it suitable for hardware lacking compute shaders.

## Operating characteristics
- **Time Complexity:** Computing only every $n$-th ray along each image dimension reduces interaction compute by a factor of $n^2$, yielding a four-times speed-up for $n=2$ [S3, book].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Computing only every $n$-th ray during interaction results in a four-times speed-up without noticeable decrease in image quality [S3, book]. Further speed-ups can be achieved with larger reductions, but at the cost of blurry, less detailed images [S3, book].
- **Strengths:** Improves image quality over time [S2, unofficial].
- **Limitations:** High-frequency details tend to get lost [S2, unofficial].
- **When to Use:** Interactive volume rendering where immediate feedback is prioritized over final image quality [S3, book].

## Background
Progressive ray tracing was introduced as a technique for producing lower quality images which are then improved with time [S2, unofficial]. It is part of the broader field of adaptive sampling and resolution in volume rendering, aiming to balance interactivity and image quality [S3, book].

## Sources
[S1] RickyMexx/yocto-gl-vpt, https://github.com/RickyMexx/yocto-gl-vpt, fetched 2026-10-26 (unofficial)
[S2] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S3] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
