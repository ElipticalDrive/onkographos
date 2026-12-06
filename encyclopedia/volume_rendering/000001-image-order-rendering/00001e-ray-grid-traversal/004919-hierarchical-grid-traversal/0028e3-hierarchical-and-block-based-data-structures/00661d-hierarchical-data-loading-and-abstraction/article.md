# Hierarchical Data Loading and Abstraction

Also called: AMRHierarchy, GridPatch, StaticOutput, yt Data Loading and Hierarchy Construction

## Overview
This method provides a software architecture for abstracting Adaptive Mesh Refinement (AMR) simulation data into physical objects, separating dataset metadata from geometric structure to enable cross-code comparison [S1]. It solves the problem of efficient, on-demand access to hierarchical volumetric data by mediating all I/O through a lazy-loaded hierarchy, ensuring memory overhead remains negligible until specific data regions are queried [S1]. Unlike general-purpose visualization tools like VisIt or ParaView, this approach is a lightweight, domain-specific mechanism designed for astrophysical data analysis, avoiding the reinvention of isolated research scripts [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A path to a simulation dataset directory containing parameter files and binary data files [S1].
*   **Output:** A `StaticOutput` instance containing metadata, and an `AMRHierarchy` instance that mediates access to `GridPatch` objects and `DataContainers` [S1].

**Data Structures:**
1.  **StaticOutput:** A lightweight class instance [S1].
    *   Fields: `current_time` (float), `current_redshift` (float), `domain_size` (vector), `unit_conversion` (mechanism), `file_locations` (list of paths) [S1].
    *   Size: Minimal; contains only metadata required to orient the dataset [S1].
2.  **AMRHierarchy:** The central manager object [S1].
    *   Fields: A tree structure of `GridPatch` objects [S1].
    *   Layout: Contains parentage information and spatial orientation for each patch [S1].
3.  **GridPatch:** Represents a single AMR grid block [S1].
    *   Fields: Spatial coordinates (bounding box), refinement level, parent pointer, child pointers, and mapping to disk location (file path and byte offset) [S1].
4.  **DataContainer:** A query interface object (e.g., Sphere, Box) [S1].
    *   Fields: Geometric definition (center, radius, etc.), reference to the `AMRHierarchy` [S1].

**Numbered Steps:**
1.  **Initialization:** The user calls `load(path)` to create a `StaticOutput` instance [S1].
2.  **Metadata Scan:** `StaticOutput` scans the parameter file to extract simulation time, redshift, domain size, unit conversion factors, and disk file locations [S1]. Geometric data is not loaded at this stage [S1].
3.  **Hierarchy Trigger:** The user accesses the `.hierarchy` (or `.h`) attribute of the `StaticOutput` instance [S1].
4.  **Lazy Construction:** The `AMRHierarchy` object is instantiated [S1]. This is an expensive operation [S1].
5.  **Patch Creation:** `GridPatch` objects are created for all grids defined in the dataset [S1]. They are oriented in space, parent-child relationships are established, and mappings to disk locations are set up [S1].
6.  **Mediation:** All subsequent data access is mediated by the `AMRHierarchy` [S1]. When a `DataContainer` (e.g., a sphere) is queried for a field:
    a. The hierarchy identifies intersecting `GridPatch` objects [S1].
    b. It selects the highest-resolution patches covering the region [S1].
    c. It reads the data from disk [S1].
    d. It masks out regions where higher-resolution data is available (coarser patches are ignored where finer patches exist) [S1].
    e. It returns a one-dimensional array of values [S1].

**Formulas:** Not given in the sources.
**Parameters:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   `AMRHierarchy` construction is computationally expensive and must be triggered explicitly via `.hierarchy` access rather than `load()` [S1].
*   Creating a `DataContainer` has negligible memory overhead; data is only loaded upon field access [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_dataset(path):
    # Scans parameter file for metadata
    metadata = scan_parameter_file(path)
    return StaticOutput(metadata)

def scan_parameter_file(path):
    # Extracts time, redshift, domain size, unit conversion, file locations
    return {
        "current_time": float,
        "current_redshift": float,
        "domain_size": vector,
        "unit_conversion": mechanism,
        "file_locations": list
    }

# 1. Load metadata only
dataset = load_dataset("path/to/dataset")

# 2. Access metadata (cheap)
print(dataset.current_time)

# 3. Trigger lazy loading of geometry (expensive)
# This instantiates AMRHierarchy and GridPatch objects
hierarchy = dataset.hierarchy

# 4. Define a query region (DataContainer)
# Create a sphere of radius 100 pc at origin
sphere = hierarchy.sphere([0.0, 0.0, 0.0], 100.0 / dataset["pc"])

# 5. Query data (mediated by hierarchy)
# The hierarchy:
# - Finds intersecting GridPatches
# - Reads from disk
# - Masks lower-resolution areas
# - Returns 1D array
density_data = sphere["Density"]
```

## Subtopics

### Data Containers
Python objects that provide a consistent interface to a region of selected data, abstracting the underlying simulation structure (grid patches, files) [S1]. They allow data to be loaded on demand with negligible memory overhead until accessed [S1]. When queried, they select appropriate grid patches, read them from disk, mask out regions where higher resolution data is available, and return a one-dimensional array of values [S1]. Implemented types include spheres, rectangular prisms, cylinders (disks), arbitrary regions based on logical operations, topologically-connected sets of cells, axis-orthogonal and arbitrary-angle rays, and slices [S1].

## Operating characteristics
*   **Time Complexity:** `load()` is $O(1)$ relative to data size (only metadata scan) [S1]. `AMRHierarchy` construction is expensive, proportional to the number of grid patches and their complexity [S1]. Data retrieval is $O(N)$ where $N$ is the number of cells in the query region, plus I/O latency [S1].
*   **Memory Complexity:** `StaticOutput` is minimal [S1]. `AMRHierarchy` scales with the number of grid patches [S1]. `DataContainer` memory is negligible until data access, at which point it holds the requested field array [S1].
*   **Strengths:** Enables cross-comparison of datasets from different codes by separating metadata from geometry [S1]. Lazy loading prevents memory exhaustion for large datasets [S1]. Transparent parallelization of spatially decomposable operations [S1].
*   **Limitations:** Hierarchy construction is a bottleneck if done repeatedly [S1]. Domain-specific to astrophysical AMR data; not a general-purpose volume renderer [S1].

## Background
Originating from the `yt` project, this method was developed to address the lack of domain-specific quantitative analysis tools for astrophysical data, which previously led to isolated, unshared scripts within research groups [S1]. It was designed as a lighter-weight alternative to general multi-code tools like VisIt and ParaView, facilitating reproducibility and collaboration in astrophysics [S1]. The core routines are written in C for performance, while the interface is Python-based, utilizing NumPy [S1].

## Sources
[S1] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
