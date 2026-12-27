# Hierarchical Data Loading and Abstraction

Also called: AMRHierarchy, GridPatch, StaticOutput, yt Data Loading and Hierarchy Construction

## Overview
Hierarchical Data Loading and Abstraction is a software architecture pattern for managing Adaptive Mesh Refinement (AMR) simulation data, specifically implemented in the `yt` toolkit [S1]. It solves the problem of efficiently accessing and abstracting complex, multi-file, multi-resolution datasets by separating lightweight metadata from expensive geometric structure construction [S1]. Unlike general-purpose visualization tools like VisIt or ParaView, this approach provides a domain-specific, lightweight interface that allows astrophysical data from different simulation codes to be compared in memory without requiring specialized scripts for each code [S1]. It builds on [Hierarchical and Block-Based Data Structures](4392-hierarchical-and-block-based-data-structures.md) by providing the software mechanism to load and traverse those structures [S1].

## How it works
The method operates through a lazy-loading architecture involving three primary classes: `StaticOutput`, `AMRHierarchy`, and `GridPatch`, mediated by `DataContainers` for access [S1].

**Inputs and Outputs:**
*   **Input:** A path to a simulation dataset on disk [S1].
*   **Output:** A Python object providing a consistent interface to query fields (e.g., density, temperature) over arbitrary geometric regions [S1].

**Data Structures:**
1.  **StaticOutput:** A lightweight class instance [S1].
    *   *Fields:* `current_time`, `current_redshift`, `domain_size`, `unit_conversion_mechanisms`, `file_locations` [S1].
    *   *Role:* Stores metadata scanned from parameter files [S1]. Stores only metadata; geometric hierarchy is deferred to `AMRHierarchy` [S1].
2.  **AMRHierarchy:** An expensive-to-construct object [S1].
    *   *Fields:* A hierarchy of `GridPatch` objects [S1].
    *   *Role:* Manages the spatial orientation of grids, parentage information, and mapping of grids to disk locations [S1]. Mediates all data access [S1].
3.  **GridPatch:** Objects contained within the hierarchy [S1].
    *   *Fields:* Spatial information (position, extent), parentage information, mapping to disk location [S1].
    *   *Role:* Represents a single block of AMR data [S1].
4.  **DataContainer:** Python objects (subclasses of `AMRData`) [S1].
    *   *Fields:* Geometric definition (e.g., sphere center/radius), reference to `AMRHierarchy` [S1].
    *   *Role:* Defines a region of interest [S1]. Provides a consistent interface to return data arrays [S1].

**Numbered Steps:**
1.  **Initialization:** The user calls `load(path)` to create a `StaticOutput` instance [S1]. This scans the parameter file for metadata (time, redshift, domain info, file locations) but does not load geometric data [S1].
2.  **Hierarchy Construction (Lazy):** When the user accesses the `.hierarchy` (or `.h`) attribute, the `AMRHierarchy` object is instantiated [S1]. This is the point where `GridPatch` objects are created, oriented in space, and mapped to disk locations [S1]. This step is computationally expensive [S1].
3.  **Region Definition:** The user defines a `DataContainer` (e.g., a sphere) using the hierarchy [S1]. This step is negligible in cost and memory overhead [S1].
4.  **Data Query:** When a field is requested from the container (e.g., `sphere["Density"]`):
    a. The hierarchy selects appropriate `GridPatch` objects that intersect the region [S1].
    b. The system identifies the most highly refined patches in overlapping regions [S1].
    c. Data is read from disk [S1].
    d. Regions covered by higher-resolution data are masked out from lower-resolution patches [S1].
    e. A one-dimensional array of values is returned [S1].

**Parameters:**
*   `path`: String path to the dataset directory [S1].
*   Geometric parameters (e.g., `center`, `radius`) are passed directly to the container constructor and are not stored as global attributes [S1].

**Edge Cases and Pitfalls:**
*   **Construction Cost:** `AMRHierarchy` construction is expensive [S1]. It is lazy-loaded; it does not happen at `load()` time but only when `.hierarchy` is accessed [S1].
*   **Memory Overhead:** Creating a data container (e.g., a box covering the entire region) has negligible memory overhead until data is actually accessed [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load(path):
    """Creates a StaticOutput instance scanning parameter files."""
    return StaticOutput(path)

class StaticOutput:
    def __init__(self, path):
        self.path = path
        self._hierarchy = None
        self.current_time = 0.0
        self.current_redshift = 0.0
        self.domain_size = None
        self.file_locations = []

    @property
    def hierarchy(self):
        if self._hierarchy is None:
            self._hierarchy = AMRHierarchy(self)
        return self._hierarchy

class AMRHierarchy:
    def __init__(self, dataset):
        # Expensive: instantiates GridPatch objects, orients in space, maps to disk
        self.grid_patches = []

    def sphere(self, center, radius):
        return DataContainer(self, "sphere", center, radius)

class DataContainer:
    def __init__(self, hierarchy, shape, center, radius):
        self.hierarchy = hierarchy
        self.shape = shape
        self.center = center
        self.radius = radius

    def __getitem__(self, field):
        # 1. Select patches intersecting the region
        patches = []
        for p in self.hierarchy.grid_patches:
            if self._aabb_intersects(p.bbox, self.center, self.radius):
                patches.append(p)
        # 2. Mask out regions where higher resolution data is available
        patches = self._mask_higher_resolution(patches)
        # 3. Read from disk and flatten to 1D array
        data = []
        for p in patches:
            data.extend(p.read(field))
        return data

    def _aabb_intersects(self, bbox, center, radius):
        # Axis-aligned bounding box vs sphere intersection check
        dx = max(bbox.min[0] - center[0], 0, center[0] - bbox.max[0])
        dy = max(bbox.min[1] - center[1], 0, center[1] - bbox.max[1])
        dz = max(bbox.min[2] - center[2], 0, center[2] - bbox.max[2])
        return dx*dx + dy*dy + dz*dz <= radius*radius

    def _mask_higher_resolution(self, patches):
        # Sort by refinement level descending; lower resolution patches overlapping
        # higher resolution ones are filtered out during the read phase
        return sorted(patches, key=lambda p: p.refinement_level, reverse=True)

# 1. Load metadata only
dataset = load("path/to/dataset")

# 2. Access hierarchy triggers expensive construction
hierarchy = dataset.hierarchy

# 3. Define a region (negligible cost)
sphere = hierarchy.sphere(
    center=[0.0, 0.0, 0.0],
    radius=100.0 / dataset["pc"]
)

# 4. Query data
density_data = sphere["Density"]
```

## Subtopics

### Data Containers
Data containers are Python objects that provide a consistent interface to a region of selected data, abstracting the underlying simulation structure (grid patches, files) [S1]. They allow data to be loaded on demand with negligible memory overhead until accessed [S1]. Implemented containers include spheres, rectangular prisms, cylinders (disks), arbitrary regions based on logical operations, topologically-connected sets of cells, axis-orthogonal and arbitrary-angle rays, and both axis-orthogonal and arbitrary-angle slices [S1]. When queried, they select appropriate grid patches, read them from disk, mask out regions where higher resolution data is available, and return a one-dimensional array of values [S1].

## Operating characteristics
*   **Time Complexity:** `load()` is fast (metadata scan only) [S1]. `AMRHierarchy` construction is expensive as it instantiates and orients all `GridPatch` objects [S1]. Data queries involve disk I/O and masking logic, the cost of which depends on the number of intersecting patches and the depth of refinement [S1].
*   **Memory Complexity:** `StaticOutput` is lightweight [S1]. `AMRHierarchy` consumes significant memory due to the hierarchy of `GridPatch` objects [S1]. Data containers themselves have negligible memory overhead until data is accessed [S1].
*   **Strengths:** Lightweight, domain-specific approach for astrophysical data; allows cross-comparison of datasets from different codes in memory; transparent parallelization of spatially decomposable operations [S1].
*   **Limitations:** `AMRHierarchy` construction is expensive; tightly coupled to specific simulation code frontends (though abstracted via `yt.frontends`) [S1].
*   **When to use:** When analyzing AMR astrophysical simulation data in Python and requiring efficient, lazy-loaded access to multi-resolution grids [S1].
*   **When not to use:** When general-purpose, multi-code visualization is required (use VisIt/ParaView) or when real-time, non-lazy loading of all geometry is strictly required at initialization [S1].

## Background
The method originates from the `yt` project, a multi-code analysis toolkit for astrophysical simulation data written primarily in Python with core routines in C [S1]. It was developed to address the lack of domain-specific quantitative analysis tools for astrophysical data, which previously led to isolated, unshared specialized scripts [S1]. Unlike general tools like VisIt or ParaView, `yt` provides a lighter weight, complementary approach designed to encourage reproducibility and collaboration among researchers studying disparate phenomena using disparate methods [S1]. The specific architecture of `StaticOutput`, `AMRHierarchy`, and `GridPatch` is detailed in the foundational documentation of the toolkit [S1].

## Sources
[S1] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
