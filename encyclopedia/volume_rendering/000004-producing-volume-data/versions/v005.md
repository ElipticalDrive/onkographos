# Producing volume data
## Overview
This family covers methods that generate volumetric data from various sources before rendering [G]. It precedes [Image-order rendering](16-image-order-rendering.md) and [Object-order rendering](22-object-order-rendering.md) by focusing on data creation rather than pixel computation, differs from [Surface extraction](29-surface-extraction.md) by producing field data rather than meshes, and from [Visualization mapping](37-visualization-mapping.md) by generating raw values rather than color/opacity mappings [G].
## Shared principles
All methods in this family map a conceptual or physical source into a discrete or analytic volumetric representation suitable for rendering [G]. The core mechanism involves three steps [G]:
1. **Domain Definition**: Establishing a spatial domain, typically a 3D grid with resolution $(N_x, N_y, N_z)$ and bounding box, or an infinite analytic space [G].
2. **Value Assignment**: Determining the value (density, distance, color) for each point in the domain based on the source method (geometric intersection, function evaluation, or physical state) [G].
3. **Storage/Access**: Either storing the result in a discrete array (voxelization, simulation) or providing an interface to compute it on-the-fly (procedural) [G].
## Subtopics

### [Voxelization](12-voxelization.md)
Voxelization is the process of mapping a continuous conceptual or physical source (such as a triangle mesh, point cloud, or implicit function) into a discrete volumetric representation suitable for rendering or processing [G]. It solves the problem of converting arbitrary geometric primitives or simulation data into a fixed-size array of grid cells (voxels) that can be efficiently accessed by ray marchers, simulators, or compression algorithms [G]. It differs from [Procedural and implicit volumes](13-procedural-and-implicit-volumes.md) by producing a discrete, stored grid rather than an analytic function, and from [Acquisition](14-acquisition.md) by being a deterministic conversion of known geometry rather than a reconstruction from sensor noise [G].

### [Procedural and implicit volumes](13-procedural-and-implicit-volumes.md)
Procedural and implicit volumes generate volumetric data algorithmically using mathematical functions, noise fields, or geometric primitives rather than relying on scanned physical data, pre-simulated grids, or explicit mesh topology. This family solves the problem of creating complex, organic, or physically plausible volume structures (such as clouds, terrain, and smoke) with low memory footprints. It sets itself apart from [Voxelization](12-voxelization.md) by avoiding the discretization of existing geometry into dense grids, and from [Acquisition](14-acquisition.md) by generating data from scratch rather than capturing it from the real world [G].

### [Acquisition](14-acquisition.md)
Acquisition methods generate volumetric data by capturing physical phenomena using sensors such as CT, MRI, microscopy, seismic equipment, or scanners [G]. These methods reconstruct volume data from indirect measurements or direct scans, dealing with issues like sensor noise, resolution limits, and reconstruction artifacts [G].

### [Simulation output](15-simulation-output.md)
Simulation output methods generate volumetric data by numerically integrating physical laws or kinematic models over time, producing fields (velocity, density, temperature) that serve as the source for volume rendering [G]. Unlike procedural methods that rely on analytic noise functions or acquisition methods that sample physical sensors, simulation methods derive values from dynamic state evolution [G]. This family is distinguished from [Voxelization](12-voxelization.md) by generating data from physics rather than geometry, and from [Procedural and implicit volumes](13-procedural-and-implicit-volumes.md) by relying on temporal integration of differential equations or particle trajectories rather than static spatial functions [G].

## Background
Not given in the sources [G].

## Sources
