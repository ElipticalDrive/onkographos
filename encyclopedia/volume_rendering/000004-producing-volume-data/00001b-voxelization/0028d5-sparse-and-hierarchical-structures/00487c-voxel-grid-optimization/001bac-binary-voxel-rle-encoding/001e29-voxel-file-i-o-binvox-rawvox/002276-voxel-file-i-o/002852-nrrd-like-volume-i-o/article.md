# NRRD-like Volume I/O

Also called: NRRD-like Format I/O

## Overview
This method exports and imports volumes in a simple NRRD-like format consisting of two header lines followed by raw binary payload [S1, unofficial]. It solves the problem of persisting and loading volumetric voxel data with explicit dimensional metadata and type information, ensuring that the consumer can reconstruct the volume's geometry and data layout correctly [S1, unofficial]. It differs from binary voxel formats like [Binvox File Parsing](2862-binvox-file-parsing.md) by being text-header-based and explicitly declaring data types, which simplifies parsing logic for fixed-type volumes but lacks the compression or multi-component support of full NRRD implementations [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A contiguous array of `uint32_t` voxel values (`m_data`), and dimensions `dim_x`, `dim_y`, `dim_z` [S1, unofficial].
- Output: A binary file containing a two-line ASCII header followed by raw binary payload [S1, unofficial].

**Data Structures:**
The file layout is strictly sequential [S1, unofficial]:
1. **Line 1:** ASCII string containing three space-separated integers: `dim_x`, `dim_y`, `dim_z`, followed by a newline (`\n`) [S1, unofficial].
2. **Line 2:** ASCII string `uint32\n` [S1, unofficial].
3. **Payload:** Raw bytes representing the `uint32_t` array in row-major order (x fastest, then y, then z) [S1, unofficial].

**Numbered Steps:**
1. **Export:**
   1. Open file for writing in binary mode [G].
   2. Write the dimensions as ASCII: `printf("%u %u %u\n", dim_x, dim_y, dim_z)` [S1, unofficial].
   3. Write the type identifier: `printf("uint32\n")` [S1, unofficial].
   4. Write the raw data buffer: `fout.write(reinterpret_cast<char*>(m_data.data()), m_data.size() * sizeof(uint32_t))` [S1, unofficial].
2. **Import:**
   1. Open file for reading in binary mode [G].
   2. Read the first line into a buffer. Parse three integers to extract `dim_x`, `dim_y`, `dim_z` [S1, unofficial].
   3. Read the second line into a buffer. Verify the content equals `"uint32"` [S1, unofficial].
   4. Calculate `voxel_count = dim_x * dim_y * dim_z` [G].
   5. Resize the internal data array `m_data` to hold `voxel_count` elements [S1, unofficial].
   6. Read `voxel_count * sizeof(uint32_t)` bytes from the file into `m_data`: `fin.read(reinterpret_cast<char*>(m_data.data()), voxel_count * sizeof(uint32_t))` [S1, unofficial].
   7. Verify the read operation was successful (i.e., the number of bytes read matches the expected size) [S1, unofficial].

**Formulas:**
- Total bytes in payload: $B = D_x \times D_y \times D_z \times 4$ [S1, unofficial].
- Index mapping (row-major): $I(x, y, z) = x + y \cdot D_x + z \cdot D_x \cdot D_y$ [S1, unofficial].

**Parameters:**
- Data Type: Fixed to `uint32_t` (4 bytes) [S1, unofficial].
- Endianness: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Dimension Zero:** If any dimension is zero, the payload size is zero [G]. The reader must handle empty files gracefully [G].
- **Truncated Files:** If the file ends before the expected byte count, the read will fail or fill with zeros [G]. The implementation must check `fin.gcount()` or stream state [G].
- **Type Mismatch:** The format hardcodes `uint32` [S1, unofficial]. If the producer uses a different type, the header must be extended or a different format used [G]. This implementation assumes strict adherence to the `uint32` header [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def export_volume(filepath: str, dim_x: int, dim_y: int, dim_z: int, data: bytes):
    """
    Exports a volume to the NRRD-like format.
    data: raw bytes of uint32_t values, length must be dim_x * dim_y * dim_z * 4
    """
    if len(data) != dim_x * dim_y * dim_z * 4:
        raise ValueError("Data length mismatch with dimensions")
    with open(filepath, 'wb') as f:
        # Line 1: Dimensions
        f.write(f"{dim_x} {dim_y} {dim_z}\n".encode('ascii'))
        # Line 2: Type
        f.write(b"uint32\n")
        # Payload: Raw bytes (native endianness, matching reinterpret_cast)
        f.write(data)

def import_volume(filepath: str):
    """
    Imports a volume from the NRRD-like format.
    Returns: (dim_x, dim_y, dim_z, data_bytes)
    """
    with open(filepath, 'rb') as f:
        # Read Line 1
        line1 = f.readline().decode('ascii').strip()
        parts = line1.split()
        if len(parts) != 3:
            raise ValueError("Invalid dimension line")
        dim_x, dim_y, dim_z = int(parts[0]), int(parts[1]), int(parts[2])
        
        # Read Line 2
        line2 = f.readline().decode('ascii').strip()
        if line2 != "uint32":
            raise ValueError(f"Unsupported data type: {line2}")
        
        voxel_count = dim_x * dim_y * dim_z
        bytes_to_read = voxel_count * 4
        
        # Read Payload
        raw_data = f.read(bytes_to_read)
        
        if len(raw_data) != bytes_to_read:
            raise ValueError("Truncated file: insufficient data")
        
        return dim_x, dim_y, dim_z, raw_data
```

## Subtopics

### [NRRD File Parsing and Volume Initialization](7216-nrrd-file-parsing-and-volume-initialization.md)
This method parses the NRRD (Nearly Raw Raster Data) file format to extract volumetric metadata and raw voxel data, initializing a runtime volume object with spatial transformations and data buffers. It solves the problem of converting a standardized, self-describing file format into a GPU-ready or CPU-accessible data structure with correct physical spacing and coordinate system alignment. It differs from binary voxel formats (like [binvox](52-binvox.md)) by supporting arbitrary data types, multi-component vectors, and explicit physical spacing metadata, at the cost of larger file sizes and more complex parsing logic.

## Operating characteristics
- **Time Complexity:** $O(N)$ for both read and write, where $N$ is the number of voxels [G]. Parsing the header is $O(1)$ [G].
- **Memory Complexity:** $O(N)$ to store the volume data in memory [G]. The file size is $4N + \text{header\_size}$ bytes [G].
- **Performance:** Very fast due to minimal parsing overhead and no compression [G]. Suitable for large volumes where I/O bandwidth is the bottleneck, not CPU [G].
- **Strengths:** Simple implementation, human-readable header, explicit type declaration [S1, unofficial].
- **Limitations:** No compression (large files), no support for multi-component data (e.g., RGB voxels), no support for arbitrary data types (fixed to uint32), no spatial metadata (spacing, origin) unlike full NRRD [S1, unofficial].
- **When to use:** When a simple, self-describing binary format is needed for `uint32` voxel data, and file size is not a primary concern [G].
- **When not to use:** For compressed storage, multi-component data, or when interoperability with standard NRRD readers is required [G].

## Background
This format is an unofficial, simplified variant of the NRRD standard, designed for specific use cases within the `compressed-segmentation-volumes` project [S1, unofficial]. It strips away the complexity of full NRRD (such as space directions, encoding, and type flexibility) to provide a minimal, robust binary container for 3D voxel grids [S1, unofficial]. It is not a standard format but a pragmatic solution for internal data exchange in graphics applications [G].

## Sources
[S1] max-pio/compressed-segmentation-volumes, https://github.com/max-pio/compressed-segmentation-volumes, fetched 2026-10-26 (unofficial)
