# VTK Legacy Binary File Writing

Also called: RSM Volume to VTR Export (Inline Binary), VTR Export (Inline Binary)

## Overview
Exports a 3D volume to a portable .vtr file using inline binary data mode (base64-encoded inside element content) to avoid VTK appended data parsing issues in older readers like ParaView 5.9.1 [S1, unofficial]. It builds on [VTK Legacy ASCII File Writing](6698-vtk-legacy-ascii-file-writing.md) by switching from ASCII to binary encoding for efficiency and compatibility [S1, unofficial].

## How it works
**Inputs:**
- `rsm`: A NumPy ndarray of shape `(nx, ny, nz)` containing cell-centered intensity values [S1, unofficial].
- `coords`: A list `[x_coords, y_coords, z_coords]` defining the grid geometry. Each coordinate array must contain either bin edges (length $n+1$) or bin centers (length $n$) [S1, unofficial].
- `compress`: A boolean flag to enable zlib compression of the inline binary data [S1, unofficial].

**Outputs:**
- A `.vtr` XML file containing a `vtkRectilinearGrid` object with inline binary scalar data [S1, unofficial].

**Data Structures:**
The output is an XML document. The root element is `<VTKFile>`. Inside, a `<RectilinearGrid>` element contains:
- `<Piece>` with `NumberOfPoints` set to $(n_x+1)(n_y+1)(n_z+1)$ and `NumberOfCells` set to $n_x n_y n_z$ [G].
- `<Coordinates>` containing three `<DataArray>` elements for X, Y, and Z coordinates (type `Float64`) [G].
- `<PointData>` containing one or more `<DataArray>` elements for scalar fields (type `Float32` or `Float64`, depending on input, with `encoding="base64"` and optional `compress="1"`) [G].

**Steps:**
1. **Coordinate Validation and Edge Computation:**
   Let $N_x, N_y, N_z$ be the dimensions of `rsm` [S1, unofficial].
   Define a helper function `_as_edges(arr)` that converts centers to edges or validates edges:
   - If `len(arr) == n + 1`: Return a copy of `arr` [S1, unofficial].
   - If `len(arr) == n`: Compute edges `e` of length $n+1$:
     - $e[0] = arr[0] - 0.5 \times (arr[1] - arr[0])$ [S1, unofficial].
     - $e[i] = 0.5 \times (arr[i] + arr[i-1])$ for $1 \le i < n$ [S1, unofficial].
     - $e[n] = arr[n-1] + 0.5 \times (arr[n-1] - arr[n-2])$ [S1, unofficial].
     - Return `e` [S1, unofficial].
   Compute `x_edges`, `y_edges`, `z_edges` by applying `_as_edges` to the respective coordinate arrays [S1, unofficial].

2. **Axis Orientation and Monotonicity Check:**
   For each axis (x, y, z):
   - If `edges[1] < edges[0]`:
     - Flip the `edges` array (reverse order) [S1, unofficial].
     - Flip the corresponding axis of `rsm_work` (e.g., `np.flip(rsm_work, axis=0)` for x) [S1, unofficial].
   - Compute bin widths $w_i = edges[i+1] - edges[i]$ [S1, unofficial].
   - If any $w_i \le 0$, raise a `ValueError` [S1, unofficial].

3. **VTK Grid Construction:**
   - Create a `vtkRectilinearGrid` object [S1, unofficial].
   - Set dimensions to $(n_x+1, n_y+1, n_z+1)$ [S1, unofficial].
   - Set extent to $(0, n_x, 0, n_y, 0, n_z)$ [S1, unofficial].
   - Set the coordinate arrays to `x_edges`, `y_edges`, `z_edges` as `Float64` [S1, unofficial].

4. **Scalar Data Encoding:**
   - Flatten `rsm_work` into a 1D array [S1, unofficial].
   - Convert to binary bytes [S1, unofficial].
   - If `compress` is true, apply zlib compression to the bytes [S1, unofficial].
   - Encode the resulting bytes using base64 [S1, unofficial].
   - Add the encoded string as a `<DataArray>` in the `<PointData>` section of the XML [S1, unofficial].

5. **File Writing:**
   - Write the XML structure to a `.vtr` file [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import base64
import zlib
import xml.etree.ElementTree as ET

def _as_edges(arr):
    """Convert centers to edges or return edges if already edges."""
    n = len(arr)
    if n == 0:
        return np.array([])
    if n == 1:
        # Degenerate case: single center, assume unit width or return as-is
        return np.array([arr[0] - 0.5, arr[0] + 0.5])
    if n > 1 and arr[1] < arr[0]:
        # Descending input: flip to ascending for edge calculation
        arr = arr[::-1]
    if n + 1 == len(arr):
        return arr.copy()
    else:
        edges = np.empty(n + 1)
        edges[0] = arr[0] - 0.5 * (arr[1] - arr[0])
        edges[1:-1] = 0.5 * (arr[1:] + arr[:-1])
        edges[-1] = arr[-1] + 0.5 * (arr[-1] - arr[-2])
        return edges

def write_vtk_legacy_binary(rsm, coords, compress=False, filename="output.vtr"):
    nx, ny, nz = rsm.shape
    rsm_work = rsm.copy()
    
    # 1. Process Coordinates
    x_edges = _as_edges(coords[0])
    y_edges = _as_edges(coords[1])
    z_edges = _as_edges(coords[2])
    
    # 2. Ensure Ascending and Flip if Necessary
    axes = [(0, x_edges, rsm_work), (1, y_edges, rsm_work), (2, z_edges, rsm_work)]
    for axis_idx, edges, data in axes:
        if len(edges) > 1 and edges[1] < edges[0]:
            edges[:] = edges[::-1]
            data[:] = np.flip(data, axis=axis_idx)
            
    # 3. Check Bin Widths
    for edges in [x_edges, y_edges, z_edges]:
        diffs = np.diff(edges)
        if np.any(diffs <= 0):
            raise ValueError("Non-positive bin widths detected.")
            
    # 4. Prepare VTK XML Structure
    root = ET.Element("VTKFile", type="RectilinearGrid", version="1.0", byte_order="LittleEndian")
    rect_grid = ET.SubElement(root, "RectilinearGrid", 
                              WholeExtent=f"0 {nx} 0 {ny} 0 {nz}")
    
    piece = ET.SubElement(rect_grid, "Piece", 
                          Extent=f"0 {nx} 0 {ny} 0 {nz}",
                          NumberOfPoints=str((nx+1)*(ny+1)*(nz+1)),
                          NumberOfCells=str(nx*ny*nz))
    
    # Coordinates
    coords_elem = ET.SubElement(piece, "Coordinates")
    ET.SubElement(coords_elem, "DataArray", type="Float64", Name="x", format="ascii")
    ET.SubElement(coords_elem, "DataArray", type="Float64", Name="y", format="ascii")
    ET.SubElement(coords_elem, "DataArray", type="Float64", Name="z", format="ascii")
    
    # Point Data (Scalars)
    point_data = ET.SubElement(piece, "PointData", Scalars="intensity")
    scalar_data = ET.SubElement(point_data, "DataArray", 
                                type="Float32",
                                Name="intensity", 
                                format="binary",
                                encoding="base64")
    
    # 5. Encode Scalars
    scalar_bytes = rsm_work.astype(np.float32).tobytes()
    if compress:
        scalar_bytes = zlib.compress(scalar_bytes)
    scalar_b64 = base64.b64encode(scalar_bytes).decode('ascii')
    scalar_data.text = scalar_b64
    
    # Write Coordinates as ASCII
    coords_elem[0].text = " ".join(map(str, x_edges))
    coords_elem[1].text = " ".join(map(str, y_edges))
    coords_elem[2].text = " ".join(map(str, z_edges))
    
    # 6. Write File
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(filename, xml_declaration=True, encoding="UTF-8")
```

## Subtopics

### VTK Rectilinear Grid (VTR) Export
Transforms raw volume data from HDF5 files into VTK's `vtkRectilinearGrid` format (VTR) for direct visualization without XDMF creation [S2]. For large scalar fields, VTR files are stored as partitions across multiple files due to VTK library reader limitations [S2]. This variant focuses on HDF5 ingestion rather than RSM/NumPy generation [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** High compatibility with legacy VTK readers; portable file format [S1, unofficial].
- **Limitations:** Base64 encoding increases file size compared to raw binary; not suitable for extremely large datasets where memory constraints prevent holding the entire encoded string in RAM [S1, unofficial].

## Background
The method addresses specific compatibility issues with older readers like ParaView 5.9.1, which had bugs in parsing appended binary data in VTK XML files [S1, unofficial]. It is implemented in the `stacy-zhang/voxel` repository [S1, unofficial].

## Sources
[S1] stacy-zhang/voxel, https://github.com/stacy-zhang/voxel, fetched 2026-10-28 (unofficial)
[S2] Immersive Isosurface Visualisation for Engineering Datasets, https://doi.org/10.1109/bdva.2017.8114624, fetched 2026-10-26
