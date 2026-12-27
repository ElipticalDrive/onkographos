# VolumeSource

Also called: yt VolumeSource

## Overview
`VolumeSource` is a rendering primitive in the `yt` visualization library that decomposes arbitrary volumetric data sources (such as AMR datasets, spheres, or cylinders) into traversable bricks for volume rendering [S1]. It relies on the `embree` ray-tracing engine for intersection calculations [S1].

## How it works
**Inputs and Outputs:**
- `data_source`: An `AMR3DData` object or a `Dataset` instance representing the volumetric data [S1].
- `field`: A string specifying the name of the scalar field to render [S1].
- `camera`: A `Camera` instance defining the view parameters [S1].
- Output: An `ImageArray` instance containing the rendered image [S1].

**Data Structures:**
The `VolumeSource` maintains an abstract volume object (`self.volume`) which is an `AMRKDTree` [S1]. This tree efficiently accesses data using a KDTree structure [S1]. The source decomposes the data into bricks for traversal [S1].

**Numbered Steps:**
1. **Initialization**: Instantiate the `VolumeSource` with the `data_source` and `field` [S1]. Associate the underlying `AMRKDTree` volume object via `set_volume` [S1].
2. **Configuration**: Set the transfer function using `set_transfer_function` [S1]. Configure sampling behavior using `set_sampler(camera, interpolated=True)` [S1]. For volume rendering, interpolation is mandatory [S1]. For projections, `interpolated=True` interpolates data to cell vertices then tri-linearly interpolates to ray sampling positions, while `interpolated=False` accumulates cell-centered data directly along the ray [S1]. Optionally enable `use_ghost_zones` to estimate vertex-centered data at grid boundaries and eliminate seams, defaulting to `False` for performance [S1]. Optionally set `log_field` to render in log space for large dynamic ranges or linear space otherwise [S1]. Optionally set `weight_field` for use with `ProjectionTransferFunction` [S1].
3. **Rendering**: Call `render(camera, zbuffer=None)` [S1]. The source traverses the decomposed bricks [S1]. The `embree` engine (via `pyembree`) performs ray-element intersection calculations [S1]. If `zbuffer` is provided, it determines depth ordering for opaque sources [S1].
4. **Finalization**: The resulting image is returned as an `ImageArray` [S1].

**Parameters:**
- `log_field` (boolean): If `True`, the volume rendering will be done in log space, and if `False` will be done in linear space. Generally volume renderings of data whose values span a large dynamic range should be done on log space and volume renderings of data with small dynamic range should be done in linear space [S1].
- `use_ghost_zones` (boolean): If `True`, the `AMRKDTree` estimates vertex centered data using ghost zones, which can eliminate seams in the resulting volume rendering. Defaults to `False` for performance reasons [S1].
- `weight_field` (field name): Currently this is only used for off-axis projections and renderings using the `ProjectionTransferFunction` [S1].
- `interpolated` (boolean, sampler-specific): The ‘interpolated’ argument is only meaningful for projections. If `True`, the data is first interpolated to the cell vertices, and then tri-linearly interpolated to the ray sampling positions. If `False`, then the cell-centered data is simply accumulated along the ray. Interpolation is always performed for volume renderings [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume_source(data_source, field, camera, transfer_function, log_field=False, use_ghost_zones=False, interpolated=True, weight_field=None):
    # 1. Initialization: Associate AMRKDTree volume object
    volume = AMRKDTree(data_source)  # [G] Conceptual initialization of the KDTree volume structure
    
    # 2. Configuration: Apply parameters
    if log_field:
        field_values = apply_log_transform(volume.get_field(field))
    else:
        field_values = volume.get_field(field)
    
    if use_ghost_zones:
        field_values = estimate_vertex_centered_data_with_ghost_zones(field_values)  # [G] Handles boundary seams
    
    # 3. Sampling & Rendering
    image = create_empty_image(camera.resolution)
    for ray in camera.generate_rays():
        color = [0.0, 0.0, 0.0, 0.0]
        # Traverse decomposed bricks
        for brick in volume.decompose_into_bricks():
            # Ray-trace through brick using embree/pyembree equivalent
            intersections = ray_trace_brick(ray, brick)
            for entry, exit in intersections:
                sample_pos = interpolate_to_ray_position(ray, entry, exit, interpolated)
                value = field_values[sample_pos]
                # Apply transfer function
                optical_props = transfer_function(value, weight_field)
                color = composite_color(color, optical_props)
        image[ray.pixel] = color
    return image
```

**Edge Cases and Pitfalls:**
- **Seams**: Without `use_ghost_zones=True`, seams may appear at grid boundaries in AMR data [S1].
- **Dynamic Range**: Linear rendering (`log_field=False`) may fail to visualize features in data with large dynamic ranges [S1].
- **Dependencies**: Requires `embree` and `pyembree` to be installed [S1].

## Subtopics

### [Opaque Render Source](22285-opaque-render-source.md)
Renders opaque geometric structures (lines, points, boxes) for annotations. Chosen when high-contrast overlays are needed rather than semi-transparent volumetric data.

## Operating characteristics
- **Performance**: Relies on the `embree` ray-tracing engine for intersection calculations [S1].
- **Memory**: Decomposes data into bricks for traversal [S1].
- **Strengths**: High-level abstraction for `yt` data objects; handles AMR decomposition automatically [S1].
- **Limitations**: Requires specific dependencies (`embree`); limited to `yt` data structures [S1].

## Background
`VolumeSource` is part of the `yt` visualization library's volume rendering API [S1]. It provides the framework to decompose arbitrary `yt` data sources into bricks that can be traversed and volume rendered [S1].

## Sources
[S1] RenderSource yt.visualization.volume_rendering.render_source.RenderSource, https://yt-project.org/doc/reference/api/yt.visualization.volume_rendering.render_source.html, fetched 2026-10-29
