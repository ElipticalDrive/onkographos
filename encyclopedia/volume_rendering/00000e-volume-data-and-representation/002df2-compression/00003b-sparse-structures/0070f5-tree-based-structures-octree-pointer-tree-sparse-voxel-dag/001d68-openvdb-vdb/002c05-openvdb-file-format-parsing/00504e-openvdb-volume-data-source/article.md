# OpenVDB Volume Data Source

Also called: OpenVDB Support for Mitsuba, VdbDataSource

## Overview
The OpenVDB Volume Data Source is a Mitsuba plugin that implements the `VolumeDataSource` interface to enable ray marching through volumetric data stored in the OpenVDB sparse voxel format [S1, unofficial]. It provides scalar field lookups via trilinear interpolation, automatic bounding box calculation, and a global file cache to avoid redundant I/O [S1, unofficial]. It is distinguished from generic import methods by its static grid pooling mechanism and its direct use of OpenVDB's coordinate transforms and metadata for bounding box and step size computation [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** `filename` (string, path to OpenVDB file), `fieldname` (string, name of the grid within the file), `customStepSize` (float, optional override for sampling step size) [S1, unofficial].
*   **Outputs:** Scalar float value at a given 3D point, bounding box of the volume, step size for ray marching, and maximum value in the grid [S1, unofficial].

**Data Structures**
The method relies on a global static cache to avoid reloading files:
1.  `VdbGridSet`: A struct containing `std::map<std::string, openvdb::GridBase::Ptr> m_grids`, mapping grid names to OpenVDB grid pointers [S1, unofficial].
2.  `VdbGridPool`: A struct containing `std::map<std::string, VdbGridSet> m_gridSets`, mapping filenames to their respective `VdbGridSet` [S1, unofficial].
3.  `s_vdbGridPool`: A static global instance of `VdbGridPool` [S1, unofficial].

**Numbered Steps**

1.  **Initialization:** Call `openvdb::initialize()` [S1, unofficial]. Read `filename`, `fieldname`, and `customStepSize` from properties [S1, unofficial]. If `customStepSize` is not provided or is $\le 0.0$, it defaults to $0.0$ [S1, unofficial].
2.  **Cache Check:** Check if `filename` exists in `s_vdbGridPool.m_gridSets` [S1, unofficial].
    *   If not present, call `open()` to load the file and populate the cache [S1, unofficial].
    *   If present, skip file loading and proceed directly to field validation [S1, unofficial].
3.  **Field Validation:** After ensuring the file is loaded, check if `fieldname` exists in the `VdbGridSet` for that filename [S1, unofficial].
    *   If the field is missing, log an `EError` and fail initialization [S1, unofficial].
4.  **File Opening (`open()`):**
    *   Create an `openvdb::io::File` object with `filename` [S1, unofficial].
    *   Call `file->open()` [S1, unofficial].
    *   Read all grid metadata using `file->readAllGridMetadata()` [S1, unofficial].
    *   Iterate through all grids to calculate the global bounding box:
        *   Initialize `bbMin` to $(\infty, \infty, \infty)$ and `bbMax` to $(-\infty, -\infty, -\infty)$ [S1, unofficial].
        *   For each grid, retrieve `META_FILE_BBOX_MIN` and `META_FILE_BBOX_MAX` as `openvdb::Vec3i` [S1, unofficial].
        *   Convert these integer indices to world coordinates using `grid->indexToWorld()` [S1, unofficial].
        *   Update `bbMin` using `minComponent` and `bbMax` using `maxComponent` across all grids [S1, unofficial].
    *   Store the resulting `bbMin` and `bbMax` in the volume's `m_aabb` [S1, unofficial].
    *   Insert the grids into `s_vdbGridPool` under the `filename` key [S1, unofficial].
5.  **Float Lookup (`lookupFloat`):**
    *   Retrieve the grid from the cache using `filename` and `fieldname` [S1, unofficial].
    *   Cast the grid to `openvdb::FloatGrid` [S1, unofficial].
    *   Create a `GridSampler` using the grid's tree and transform, configured with `openvdb::tools::BoxSampler` (trilinear interpolation) [S1, unofficial].
    *   Sample the world-space point $p$ using `interpolator.wsSample(openvdb::math::Vec3d(p.x, p.y, p.z))` [S1, unofficial].
6.  **Step Size Calculation (`getStepSize`):**
    *   Default `stepSize` is $1.0$ [S1, unofficial].
    *   If `m_customStepSize > 0.0`, use `m_customStepSize` [S1, unofficial].
    *   Otherwise, retrieve the voxel size from the grid's transform: `voxelSize = grid->constTransform().voxelSize()` [S1, unofficial].
    *   Calculate `stepSize` as $0.5 \times \min(\text{voxelSize}.x(), \text{voxelSize}.y(), \text{voxelSize}.z())$ [S1, unofficial].
7.  **Max Value Calculation (`getMaximumFloatValue`):**
    *   Default `valMax` is $-1.0$ [S1, unofficial].
    *   If the grid exists, cast to `FloatGrid` and call `evalMinMax(valMin, valMax)` [S1, unofficial].
    *   Return `valMax` [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Global cache structure matching evidence
s_vdbGridPool = {}  # Map: filename -> {grid_name: grid_ptr}

def min_component(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]))

def max_component(a, b):
    return (max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]))

def openvdb_initialize():
    pass  # Initializes OpenVDB library [G]

class VdbDataSource:
    def __init__(self, props):
        openvdb_initialize()
        self.m_filename = props.get("filename", "")
        self.m_fieldname = props.get("fieldname", "")
        self.m_customStepSize = props.get("customStepSize", 0.0)

        if self.m_filename not in s_vdbGridPool:
            self.open()
        
        if self.m_fieldname not in s_vdbGridPool[self.m_filename]:
            raise RuntimeError(f"Can't get field {self.m_fieldname} from {self.m_filename}")

    def open(self):
        # Simulates openvdb::io::File and file->open() [G]
        if not self._simulate_file_open():
            raise RuntimeError(f"Can't open file {self.m_filename}")
        
        s_vdbGridPool[self.m_filename] = {}
        grid_set = s_vdbGridPool[self.m_filename]
        
        bbMin = (math.inf, math.inf, math.inf)
        bbMax = (-math.inf, -math.inf, -math.inf)
        
        # Simulates file->readAllGridMetadata() [G]
        grids = self._get_grid_metadata()
        for grid in grids:
            bbMinI = grid.metaValue("META_FILE_BBOX_MIN")
            bbMaxI = grid.metaValue("META_FILE_BBOX_MAX")
            
            bbMin = min_component(bbMin, grid.indexToWorld(bbMinI))
            bbMax = max_component(bbMax, grid.indexToWorld(bbMaxI))
            
            grid_set[grid.name()] = grid

        self.m_aabb = {"min": bbMin, "max": bbMax}

    def lookupFloat(self, p):
        if self.m_filename not in s_vdbGridPool:
            return 0.0
        
        grid_ptr = s_vdbGridPool[self.m_filename].get(self.m_fieldname)
        if not grid_ptr:
            return 0.0
            
        # Casts to FloatGrid type [G]
        float_grid = grid_ptr
        
        # Creates GridSampler with BoxSampler and calls wsSample [G]
        # The source does not detail the tree traversal or interpolation math.
        return float_grid.transform().wsSample(p)

    def getStepSize(self):
        if self.m_customStepSize > 0.0:
            return self.m_customStepSize
            
        if self.m_filename in s_vdbGridPool:
            grid_ptr = s_vdbGridPool[self.m_filename].get(self.m_fieldname)
            if grid_ptr:
                voxel_size = grid_ptr.constTransform().voxelSize()
                min_voxel = min(voxel_size.x, voxel_size.y, voxel_size.z)
                return 0.5 * min_voxel
        return 1.0

    def getMaximumFloatValue(self):
        valMax = -1.0
        if self.m_filename in s_vdbGridPool:
            grid_ptr = s_vdbGridPool[self.m_filename].get(self.m_fieldname)
            if grid_ptr:
                # Casts to FloatGrid and calls evalMinMax [G]
                float_grid = grid_ptr
                valMin = 0.0
                float_grid.evalMinMax(valMin, valMax)
        return valMax

    def supportsFloatLookups(self):
        return True

    def supportsVectorLookups(self):
        return False

    def _simulate_file_open(self):
        return True  # Placeholder for actual file I/O [G]

    def _get_grid_metadata(self):
        return []  # Placeholder for grid metadata retrieval [G]
```

**Parameters**
*   `filename`: Path to the OpenVDB file [S1, unofficial].
*   `fieldname`: Name of the specific grid/field to render [S1, unofficial].
*   `customStepSize`: Optional float. If $> 0.0$, overrides automatic step size calculation. Default $0.0$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Missing Field:** If `fieldname` does not exist in the loaded file, the plugin logs an `EError` and fails [S1, unofficial].
*   **Missing File:** If the file cannot be opened, the plugin logs an `EError` [S1, unofficial].
*   **Vector Data:** The plugin explicitly returns `false` for `supportsVectorLookups()`, meaning it only supports scalar (float) volume data [S1, unofficial].
*   **Interpolation:** Uses `BoxSampler` (trilinear interpolation). It does not support nearest-neighbor or higher-order splines [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Efficient sparse data handling via OpenVDB; automatic bounding box and step size calculation; caching prevents redundant file I/O [S1, unofficial].
*   **Limitations:** Only supports scalar float data; uses trilinear interpolation which may be insufficient for high-frequency details compared to higher-order methods; no built-in mechanism to unload cached grids [S1, unofficial].
*   **When to use:** When rendering volumetric data stored in OpenVDB format within Mitsuba and scalar interpolation is sufficient [S1, unofficial].
*   **When not to use:** When vector fields are required or when higher-order interpolation is needed [S1, unofficial].

## Background
The OpenVDB Volume Data Source was developed by Bo Zhou and released as part of the `mitsuba-vdb` plugin for the Mitsuba renderer [S1, unofficial]. It requires Boost 1.53, TBB, IlmBase, and OpenVDB to compile [S1, unofficial].

## Sources
[S1] Mitsuba-VDB plugin that can be found on Github, https://github.com/zhoub/mitsuba-vdb, fetched 2026-10-30 (unofficial)
