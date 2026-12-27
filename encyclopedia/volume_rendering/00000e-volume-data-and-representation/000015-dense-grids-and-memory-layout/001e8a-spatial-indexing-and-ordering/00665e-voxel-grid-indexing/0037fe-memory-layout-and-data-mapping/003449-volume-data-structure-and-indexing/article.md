# Volume Data Structure and Indexing

Also called: IJK to RAS coordinate mapping, Volume class

## Overview
This method defines the memory layout and coordinate transformation logic for a dense 3D volume object, storing scalar data in a linear `TypedArray` while managing the mapping between voxel indices (IJK) and physical coordinates (RAS) [S1, unofficial]. It distinguishes itself from sibling methods by explicitly coupling the raw data buffer with affine transformation matrices and thresholding parameters for slice generation, rather than focusing solely on spatial acceleration structures or multi-material cell logic [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A contiguous buffer of voxel data (e.g., `ArrayBuffer`), dimensions $xLength, yLength, zLength$, and optional physical space parameters (spacing, offset, rotation matrix) [S1, unofficial].
- **Output:** A `Volume` object instance providing methods to access voxel values by IJK or RAS coordinates, compute min/max statistics, and manage associated visualization slices [S1, unofficial].

**Data Structures:**
The `Volume` object maintains the following fields [S1, unofficial]:
- `this.data`: A `TypedArray` (e.g., `Float32Array`, `Uint8Array`) containing the voxel values [S1, unofficial].
- `this.xLength`, `this.yLength`, `this.zLength`: Integer dimensions of the volume grid [S1, unofficial].
- `this.spacing`: An array of 3 numbers representing voxel dimensions along X, Y, Z (default `[1, 1, 1]`) [S1, unofficial].
- `this.offset`: An array of 3 numbers representing the physical origin (default `[0, 0, 0]`) [S1, unofficial].
- `this.matrix`: A `Matrix3` object representing the rotation/orientation component of the coordinate transform (default identity) [S1, unofficial].
- `this.inverseMatrix`: The inverse of `this.matrix` [S1, unofficial].
- `this.segmentation`: A boolean flag (default `false`) indicating if the data represents segmentation labels [S1, unofficial].
- `this.sliceList`: An array of `VolumeSlice` objects associated with this volume [S1, unofficial].
- `this.min`, `this.max`: Numbers storing the computed minimum and maximum voxel values [S1, unofficial].
- `this.lowerThreshold`, `this.upperThreshold`: Numbers defining the value range for slice visibility (default `-Infinity` and `Infinity`) [S1, unofficial].

**Forward Mapping (IJK to Linear Index):**
Voxels are stored in row-major order where the I-axis (X) varies fastest, followed by J (Y), then K (Z) [G]. Given voxel coordinates $(i, j, k)$, the linear index $idx$ in `this.data` is calculated as [S1, unofficial]:
$$idx = k \times xLength \times yLength + j \times xLength + i$$
where $0 \le i < xLength$, $0 \le j < yLength$, and $0 \le k < zLength$ [G].

**Reverse Mapping (Linear Index to IJK):**
Given a linear index $idx$, the coordinates $(i, j, k)$ corresponding to the linear index are recovered as [S1, unofficial]:
$$k = \lfloor idx / (yLength \times xLength) \rfloor$$
$$j = \lfloor (idx - k \times yLength \times xLength) / xLength \rfloor$$
$$i = idx - k \times yLength \times xLength - j \times xLength$$

**Coordinate Transformation (IJK to RAS):**
The volume manages the transformation from voxel indices to physical RAS (Right-Anterior-Superior) coordinates using `spacing`, `offset`, and `matrix` [S1, unofficial]. The exact RAS formula is not given in the sources, but it applies spacing, offset, and the 3x3 matrix to the IJK coordinates [G]. The inverse matrix is stored to support reverse lookups [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Volume:
    def __init__(self, data, x_length, y_length, z_length, spacing=None, offset=None, matrix=None):
        if spacing is None:
            spacing = [1, 1, 1]
        if offset is None:
            offset = [0, 0, 0]
        if matrix is None:
            matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # Identity matrix [G]

        expected_size = x_length * y_length * z_length
        if len(data) != expected_size:
            raise ValueError("Error in Volume constructor, lengths are not matching arrayBuffer size")

        # JavaScript TypedArrays do not support 64-bit integers; Python check for compatibility [S1, unofficial]
        if hasattr(data, 'dtype') and str(data.dtype) in ['int64', 'uint64']:
            raise ValueError("Error in Volume constructor : this type is not supported in JavaScript")

        self.data = data
        self.xLength = x_length
        self.yLength = y_length
        self.zLength = z_length
        self.spacing = spacing
        self.offset = offset
        self.matrix = matrix
        self.inverseMatrix = self._invert_3x3(self.matrix)  # Standard 3x3 inversion [G]
        self.segmentation = False
        self.sliceList = []
        self.lowerThreshold = -float('inf')
        self.upperThreshold = float('inf')

        self.min, self.max = self._compute_min_max(data)

    def _invert_3x3(self, m):
        # Standard 3x3 matrix inversion algorithm [G]
        inv = [[0.0]*3 for _ in range(3)]
        inv[0][0] = m[1][1]*m[2][2] - m[1][2]*m[2][1]
        inv[0][1] = m[0][2]*m[2][1] - m[0][1]*m[2][2]
        inv[0][2] = m[0][1]*m[1][2] - m[0][2]*m[1][1]
        inv[1][0] = m[1][2]*m[2][0] - m[1][0]*m[2][2]
        inv[1][1] = m[0][0]*m[2][2] - m[0][2]*m[2][0]
        inv[1][2] = m[0][2]*m[1][0] - m[0][0]*m[1][2]
        inv[2][0] = m[1][0]*m[2][1] - m[1][1]*m[2][0]
        inv[2][1] = m[0][1]*m[2][0] - m[0][0]*m[2][1]
        inv[2][2] = m[0][0]*m[1][1] - m[0][1]*m[1][0]
        det = m[0][0]*inv[0][0] + m[0][1]*inv[1][0] + m[0][2]*inv[2][0]
        if det == 0:
            raise ValueError("Matrix is singular and cannot be inverted")
        inv = [[v/det for v in row] for row in inv]
        return inv

    def get_linear_index(self, i, j, k):
        """Maps 3D IJK coordinates to 1D linear index."""
        return k * self.xLength * self.yLength + j * self.xLength + i

    def get_ijk_from_index(self, idx):
        """Maps 1D linear index to 3D IJK coordinates."""
        k = idx // (self.yLength * self.xLength)
        remainder = idx - k * self.yLength * self.xLength
        j = remainder // self.xLength
        i = remainder - j * self.xLength
        return i, j, k

    def get_voxel_value(self, i, j, k):
        """Retrieves the scalar value at voxel (i, j, k)."""
        idx = self.get_linear_index(i, j, k)
        return self.data[idx]

    def map_voxels(self, callback):
        """Applies a callback function to every voxel in place."""
        for idx in range(len(self.data)):
            self.data[idx] = callback(self.data[idx], idx)
        self.min, self.max = self._compute_min_max(self.data)

    def _compute_min_max(self, data_array):
        """Computes min and max values, ignoring NaN."""
        min_val = float('inf')
        max_val = -float('inf')
        for val in data_array:
            if not math.isnan(val):
                if val < min_val:
                    min_val = val
                if val > max_val:
                    max_val = val
        return min_val, max_val
```

**Edge Cases and Pitfalls:**
- **Buffer Mismatch:** If the input `arrayBuffer` size does not equal $xLength \times yLength \times zLength$, an error is thrown [S1, unofficial].
- **Unsupported Types:** JavaScript `TypedArray` does not support 64-bit integers (`int64`/`uint64`). Attempting to construct a volume with these types throws an error [S1, unofficial].
- **NaN Handling:** Min/max computations must explicitly ignore `NaN` values to avoid incorrect statistics [S1, unofficial].
- **Threshold Updates:** Changing `lowerThreshold` or `upperThreshold` requires setting `geometryNeedsUpdate = true` on all associated `VolumeSlice` objects to ensure correct rendering [S1, unofficial].

## Operating characteristics
- **Memory Complexity:** $O(N_x N_y N_z)$ for the data array, plus constant overhead for metadata and transformation matrices [G].
- **Time Complexity:** Index mapping is $O(1)$ [G]. Computing min/max is $O(N_x N_y N_z)$ [G].
- **Strengths:** Simple, cache-friendly row-major layout for sequential access; explicit support for physical coordinate systems (RAS) via affine transforms [G].
- **Limitations:** Dense storage is inefficient for sparse volumes; JavaScript-specific constraints (no 64-bit ints) limit data type flexibility in web environments [S1, unofficial].

## Background
This structure originates from the `webgl_volume_demo` project by PeterC-DLS, which provides a JavaScript-based implementation for volume rendering in WebGL [S1, unofficial]. It is designed to bridge the gap between raw voxel data and visualization components (slices) by handling both memory layout and coordinate transformations [S1, unofficial].

## Sources
[S1] PeterC-DLS/webgl_volume_demo, https://github.com/PeterC-DLS/webgl_volume_demo, fetched 2026-10-27 (unofficial)
