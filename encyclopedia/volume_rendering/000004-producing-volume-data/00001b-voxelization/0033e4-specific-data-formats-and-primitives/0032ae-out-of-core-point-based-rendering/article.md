# Out-of-Core Point-Based Rendering

Also called: Point-based Volume Rendering

## Overview
Out-of-core point-based rendering is a method for the interactive visualization of very large volumetric datasets that exceed available main memory [S1, unofficial]. It solves the memory-bound limitations of isosurface extraction and volume rendering by treating voxels as discrete points, thereby eliminating the need for connectivity or topology information [S1, unofficial]. Unlike mesh-based methods which struggle with interactive frame rates at full resolution for large datasets, this approach sorts voxels by function value to enable real-time retrieval and rendering of isovalue structures directly from disk [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A gridded volumetric dataset (scalar field) with associated function values, such as RGB color or grayscale intensity [S1, unofficial].
*   **Output:** A rendered image of point primitives representing selected isovalue structures [S1, unofficial].

**Data Structures:**
1.  **Voxel File:** A single binary file containing all voxel position data, grouped and sorted by their function value [S1, unofficial].
2.  **Look-up Table (LUT):** A structure stored alongside or within the voxel file [S1, unofficial]. For each unique function value (or color index), it stores the byte offset where the voxel set begins in the file and the number of voxels in that set [S1, unofficial].

**Numbered Steps:**

1.  **Pre-processing (Data Transformation):**
    *   Iterate through the input gridded dataset [S1, unofficial].
    *   Map each voxel's grid coordinates $(x, y, z)$ to its function value $fv$ [S1, unofficial]. For RGB datasets, this is a mapping $fv : (x, y, z) \rightarrow (r, g, b)$ [S1, unofficial].
    *   Group voxels into sets $V(r,g,b) = \{v_i \mid fv(v_i) = (r, g, b)\}$ [S1, unofficial].

2.  **Indexing (Morton Order):**
    *   Assign a linear index to each unique function value to facilitate disk storage and retrieval [S1, unofficial].
    *   For RGB data (3 bytes per color), use a Morton order scheme to convert the 3-tuple $(r, g, b)$ into a single linear index $I$ [S1, unofficial].
    *   Morton order maps the three-tuple index of any RGB color to a single index within a linear array, optimizing disk seeks by placing colors close in RGB space close to each other on disk [S1, unofficial].
    *   **Constraint:** The index for the background color (points that are neither encoded nor rendered) must equal zero [S1, unofficial].
    *   **Exception:** For 8-bit grayscale datasets, no Morton indexing is required; the grayscale values can be used directly as indices [S1, unofficial].

3.  **Sorting and Storage:**
    *   Sort the voxel sets according to their assigned linear index $I$ [S1, unofficial].
    *   Write the voxel sets to the Voxel File [S1, unofficial]. Each set consists of the position data $(x, y, z)$ for the voxels in that set [S1, unofficial].
    *   For each sorted voxel set, record its starting byte offset and voxel count in the Look-up Table [S1, unofficial].

4.  **Data Retrieval (Interactive Phase):**
    *   User selects a target function value (color) $C_{target}$ [S1, unofficial].
    *   Compute the linear index $I_{target}$ for $C_{target}$ using the appropriate indexing scheme [S1, unofficial].
    *   Access the Look-up Table to find the offset and length for $I_{target}$ [S1, unofficial].
    *   Perform a single seek/read operation to load the corresponding voxel positions from the Voxel File into memory [S1, unofficial].

5.  **Rendering:**
    *   Render the loaded voxel positions as small volumetric primitives (points) [S1, unofficial].
    *   No connectivity or topology information is used; rendering relies solely on the spatial distribution of the points [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_3f(x: float, y: float, z: float) -> bytes:
    """Pack three 32-bit floats into bytes [G]."""
    return x.to_bytes(4, 'little') + y.to_bytes(4, 'little') + z.to_bytes(4, 'little')

def unpack_3f(data: bytes) -> list:
    """Unpack bytes into three 32-bit floats [G]."""
    return [int.from_bytes(data[i:i+4], 'little') for i in range(0, len(data), 4)]

def morton_encode_3d(r: int, g: int, b: int) -> int:
    """Standard 3D Morton Z-order encoding for 8-bit channels [G]."""
    m = 0
    for i in range(8):
        m |= ((r >> i) & 1) << (3 * i)
        m |= ((g >> i) & 1) << (3 * i + 1)
        m |= ((b >> i) & 1) << (3 * i + 2)
    return m

def preprocess_voxel_file(dataset, output_file_path, lut_path):
    """
    dataset: List of tuples (x, y, z, r, g, b)
    output_file_path: Path to the binary voxel file
    lut_path: Path to the look-up table file
    """
    # Step 1: Group voxels by color
    color_to_voxels = {}
    for x, y, z, r, g, b in dataset:
        color = (r, g, b)
        if color not in color_to_voxels:
            color_to_voxels[color] = []
        color_to_voxels[color].append((x, y, z))

    # Step 2: Assign Morton indices
    indexed_colors = []
    for color, voxels in color_to_voxels.items():
        r, g, b = color
        index = morton_encode_3d(r, g, b)
        indexed_colors.append((index, voxels))

    # Sort by index
    indexed_colors.sort(key=lambda x: x[0])

    # Step 3: Write to file and build LUT
    lut = []
    current_offset = 0
    with open(output_file_path, 'wb') as f_voxels:
        for index, voxels in indexed_colors:
            for x, y, z in voxels:
                f_voxels.write(pack_3f(x, y, z))
            length = len(voxels)
            lut.append({'index': index, 'offset': current_offset, 'length': length})
            current_offset += length * 12

    # Write LUT (index: 4 bytes, offset: 8 bytes, length: 4 bytes)
    with open(lut_path, 'wb') as f_lut:
        for entry in lut:
            f_lut.write(entry['index'].to_bytes(4, 'little'))
            f_lut.write(entry['offset'].to_bytes(8, 'little'))
            f_lut.write(entry['length'].to_bytes(4, 'little'))

def render_isocloud(target_color, voxel_file_path, lut_path, renderer):
    """
    target_color: Tuple (r, g, b)
    """
    # Step 1: Compute index
    r, g, b = target_color
    target_index = morton_encode_3d(r, g, b)

    # Step 2: Lookup
    lut_entry = None
    with open(lut_path, 'rb') as f_lut:
        while True:
            idx_bytes = f_lut.read(4)
            if not idx_bytes:
                break
            offset_bytes = f_lut.read(8)
            length_bytes = f_lut.read(4)
            idx = int.from_bytes(idx_bytes, 'little')
            offset = int.from_bytes(offset_bytes, 'little')
            length = int.from_bytes(length_bytes, 'little')
            if idx == target_index:
                lut_entry = {'offset': offset, 'length': length}
                break

    if lut_entry is None:
        return  # No voxels for this color

    # Step 3: Retrieve
    with open(voxel_file_path, 'rb') as f:
        f.seek(lut_entry['offset'])
        raw_data = f.read(lut_entry['length'] * 12)

    # Step 4: Parse and Render
    voxels = unpack_3f(raw_data)
    points = [(voxels[i], voxels[i+1], voxels[i+2]) for i in range(0, len(voxels), 3)]
    renderer.render_points(points)
```

**Parameters:**
*   **Position Data Size:** The number of bits used to store position data limits the volumetric dimension [S1, unofficial].
*   **Frame Rate Limit:** The number of points that can be rendered per second limits the effective resolution [S1, unofficial].
*   **File System Limit:** The maximum file size supported by the operating system limits the total dataset size [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Background Color:** The index for the background color (points that are neither encoded nor rendered) must equal zero [S1, unofficial]. If the background color is not naturally mapped to index 0 by the Morton scheme, padding or a specific mapping adjustment is required [S1, unofficial].
*   **Grayscale Data:** For 8-bit grayscale datasets, the Morton indexing scheme is unnecessary; grayscale values can be used directly as indices [S1, unofficial].
*   **Precision:** Position data precision is limited by the storage bits, which may affect large datasets [S1, unofficial].

## Subtopics

### [Hierarchical Sampled Point Volume Visualization](9322-hierarchical-sampled-point-volume-visualization.md)
Hierarchical Sampled Point Volume Visualization is a method that replaces voxels with hierarchically sampled points to enable real-time previewing of 3D scalar fields. It solves the problem of time-consuming trial-and-error tuning of viewing parameters by allowing constant frame rate rendering through level-of-detail control. Unlike direct volume rendering which traverses $O(n^3)$ data, this method uses sparse hierarchically sampled points, allowing the number of selected points to be estimated in advance to achieve constant time rendering. Unlike frequency domain computation which requires heavy reconstruction of the 3D spectrum when clipping planes or mapping functions change, this method allows real-time adjustment of viewing parameters without expensive spectrum reconstruction.

## Operating characteristics
*   **Time Complexity:** Pre-processing complexity is not given in the sources [S1, unofficial]. Interactive retrieval requires a single seek/read operation plus loading $K$ points, where $K$ is the number of voxels with the selected function value [S1, unofficial].
*   **Memory Complexity:** The method is out-of-core, meaning it does not require the entire dataset to fit in main memory [S1, unofficial]. Memory usage is proportional to the size of the selected voxel set and the Look-up Table [S1, unofficial].
*   **Measured Performance:** Allows interactive frame rates for very large datasets, such as the visible female dataset, that are too large for main memory [S1, unofficial].
*   **Strengths:**
    *   Handles datasets larger than available RAM [S1, unofficial].
    *   No connectivity or topology information required [S1, unofficial].
    *   Real-time interaction with isovalue selection [S1, unofficial].
    *   Renders at full resolution [S1, unofficial].
*   **Limitations:**
    *   Limited by the number of points that can be rendered per second [S1, unofficial].
    *   Limited by position data bit depth [S1, unofficial].
    *   Limited by OS file size limits [S1, unofficial].
    *   Result is discontinuous point sets rather than smooth surfaces, which may be less visually coherent than mesh-based isosurfaces [S1, unofficial].
*   **When to use:** When visualizing very large volumetric datasets that do not fit in memory, and when interactive exploration of isovalue structures is required [S1, unofficial].
*   **When not to use:** When smooth surface topology is critical, or when the dataset is small enough to fit in memory and mesh-based methods are preferred [G].

## Background
The method was presented by Nuber, Bruckschen, Hamann, and Joy from the Center for Image Processing and Integrated Computing (CIPIC) at the University of California, Davis [S1, unofficial]. It addresses the limitations of well-established 3D volumetric data visualization techniques like isosurface extraction and volume rendering, which usually cannot support real-time interaction for very large datasets [S1, unofficial]. The approach reduces the amount of data transferred to graphics hardware by using a discontinuous, point-based approach [S1, unofficial].

## Sources
[S1] Interactive Visualization of Very Large Datasets Using an Out-of-Core Point-based Approach, https://core.ac.uk/download/484268453.pdf, fetched 2026-10-27 (unofficial)
