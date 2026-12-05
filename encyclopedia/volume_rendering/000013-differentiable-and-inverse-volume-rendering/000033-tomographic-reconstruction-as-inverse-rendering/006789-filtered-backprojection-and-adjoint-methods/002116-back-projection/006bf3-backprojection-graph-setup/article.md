# Backprojection Graph Setup

Also called: backproject node configuration, task graph construction

## Overview
Constructs a processing graph node for backprojection, configuring its parameters from command-line arguments and connecting it to source and sink nodes [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs**: Command-line argument namespace (`args`) containing geometry, processing, and I/O settings; an existing task graph object (`graph`); optional existing source node; optional processing node (`gpu`) [S1, unofficial].
*   **Outputs**: A configured backprojection task node; the updated task graph with connected edges; references to the final sink node for pipeline continuation [S1, unofficial].

### Data Structures
The configuration is derived from a flat argument namespace [S1, unofficial]. Key fields include: `parameter`, `burst`, `z`, `region`, `x_region`, `y_region`, `center_position_x`, `center_position_z`, `source_position_x/y/z`, `detector_position_x/y/z`, `detector_angle_x/y/z`, `axis_angle_x/y/z`, `volume_angle_x/y/z`, `num_projections`, `compute_type`, `result_type`, `store_type`, `overall_angle`, `addressing_mode`, `gray_map_min`, `gray_map_max` [S1, unofficial]. Additional CLI arguments include `roll_angle` (default 0.0, deg, positive clockwise), `slices_per_device`, `only_bp`, `lamino_padding_mode` (default 'clamp', choices: 'none', 'clamp', 'clamp_to_edge', 'repeat', 'mirrored_repeat'), `crop_width`, `projection_crop_after` (default 'backprojection', choices: 'filter', 'backprojection'), `oversampling`, `num_iterations` (default 10), `relaxation_factor` (default 0.25), `lambda` (default 0.1), `mu` (default 0.5), `enable_cropping`, `show_2d`, `num_flats` (default 0), `estimate_method` (default 'correlation'), `num_runs` (default 3), `width_range`, `height_range`, `num_projection_range`, `transpose_input` [S1, unofficial].

### Steps
1.  Create backproject node: `backproject = get_task('general-backproject', processing_node=gpu)` [S1, unofficial].
2.  Configure backproject properties: Set `parameter`, `burst`, `z`, `region`, `x_region`, `y_region`, `center_position_x`, `center_position_z`, `source_position_x/y/z`, `detector_position_x/y/z`, `detector_angle_x/y/z`, `axis_angle_x/y/z`, `volume_angle_x/y/z`, `num_projections`, `compute_type`, `result_type`, `store_type`, `overall_angle`, `addressing_mode`, `gray_map_min`, `gray_map_max` from `args` [S1, unofficial].
3.  Connect source: Create preprocessing pipeline `source = create_preprocessing_pipeline(args, graph, source=source, processing_node=gpu, cone_beam_weight=not args.disable_cone_beam_weight, make_reader=make_reader)` [S1, unofficial]. If source exists, `graph.connect_nodes(source, backproject)`, else `source = backproject` [S1, unofficial].
4.  Handle output: If `do_output`, create a sink [S1, unofficial]. If `args.dry_run`, sink is 'null' with download [S1, unofficial]. Else, create `get_writer(args)` with filename pattern `'{}-{:>03}-%04i.tif'.format(args.output, index)` [S1, unofficial].
5.  Connect sink: If `do_output`, `graph.connect_nodes(backproject, sink)` and `last = sink` [S1, unofficial]. Else, `last = backproject` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_backprojection_graph(args, graph, source=None, gpu=None):
    # Step 1: Create backproject node
    backproject = get_task('general-backproject', processing_node=gpu)

    # Step 2: Configure backproject properties from args
    backproject.parameter = args.parameter
    backproject.burst = args.burst
    backproject.z = args.z
    backproject.region = args.region
    backproject.x_region = args.x_region
    backproject.y_region = args.y_region
    backproject.center_position_x = args.center_position_x
    backproject.center_position_z = args.center_position_z
    backproject.source_position_x = args.source_position_x
    backproject.source_position_y = args.source_position_y
    backproject.source_position_z = args.source_position_z
    backproject.detector_position_x = args.detector_position_x
    backproject.detector_position_y = args.detector_position_y
    backproject.detector_position_z = args.detector_position_z
    backproject.detector_angle_x = args.detector_angle_x
    backproject.detector_angle_y = args.detector_angle_y
    backproject.detector_angle_z = args.detector_angle_z
    backproject.axis_angle_x = args.axis_angle_x
    backproject.axis_angle_y = args.axis_angle_y
    backproject.axis_angle_z = args.axis_angle_z
    backproject.volume_angle_x = args.volume_angle_x
    backproject.volume_angle_y = args.volume_angle_y
    backproject.volume_angle_z = args.volume_angle_z
    backproject.num_projections = args.num_projections
    backproject.compute_type = args.compute_type
    backproject.result_type = args.result_type
    backproject.store_type = args.store_type
    backproject.overall_angle = args.overall_angle
    backproject.addressing_mode = args.addressing_mode
    backproject.gray_map_min = args.gray_map_min
    backproject.gray_map_max = args.gray_map_max

    # Step 3: Connect source
    source = create_preprocessing_pipeline(args, graph, source=source, processing_node=gpu, cone_beam_weight=not args.disable_cone_beam_weight, make_reader=make_reader)
    if source is not None:
        graph.connect_nodes(source, backproject)
    else:
        source = backproject

    # Step 4 & 5: Handle output and connect sink
    sink = None
    if args.do_output:
        if args.dry_run:
            sink = get_task('null', download=True)
        else:
            sink = get_writer(args)
            sink.filename_pattern = '{}-{:>03}-%04i.tif'.format(args.output, index)
        graph.connect_nodes(backproject, sink)
        last = sink
    else:
        last = backproject

    return backproject, source, sink, last

# Framework-specific calls: get_task, create_preprocessing_pipeline, get_writer are defined in the host framework [S1, unofficial].
```

### Edge Cases and Pitfalls
*   **Truncation Artifacts**: If `projection-crop-after` is set to 'filter', cropping projections before backprojection can cause truncation artifacts [S1, unofficial].
*   **Padding Mode**: The `lamino-padding-mode` affects how filtered projections are padded. Default is 'clamp' [S1, unofficial].
*   **Cone-Beam Weighting**: Disabling cone-beam weighting (`disable_cone_beam_weight`) passes `cone_beam_weight=False` to the preprocessing pipeline [S1, unofficial].
*   **Dry Run**: In dry run mode, the sink is 'null' with download, meaning no files are written [S1, unofficial].

## Subtopics

### [Fourier-space Projection Operations](6356-fourier-space-projection-operations.md)
Uses Fourier domain for projection/backprojection; faster for large datasets but requires more memory.

### [Gradient w.r.t Source/Detector Geometry](8258-gradient-w-r-t-source-detector-geometry.md)
Computes gradients for inverse problems; essential for differentiable reconstruction.

### [Explicit Radon Matrix Construction](9109-explicit-radon-matrix-construction.md)
Builds the full Radon matrix; memory-intensive but allows iterative solvers.

### [Dirac Pixel Kernel](14354-dirac-pixel-kernel.md)
Assumes point-sampled projections; simpler but less accurate for large pixels.

### [Cone-beam Backprojection](17464-cone-beam-backprojection.md)
Specific to cone-beam geometry; requires weighting for accuracy.

### [Cone-Beam Projection/Backprojection via B-Spline Homographies](18791-cone-beam-projection-backprojection-via-b-spline-homographie.md)
Uses B-splines for interpolation; smoother results but computationally heavier.

### [Hardware Acceleration (GPU/OpenCL)](21075-hardware-acceleration-gpu-opencl.md)
Offloads computation to GPU; significant speedup but requires compatible hardware.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] ufo-kit/tofu, https://github.com/ufo-kit/tofu, fetched 2026-10-26 (unofficial)
