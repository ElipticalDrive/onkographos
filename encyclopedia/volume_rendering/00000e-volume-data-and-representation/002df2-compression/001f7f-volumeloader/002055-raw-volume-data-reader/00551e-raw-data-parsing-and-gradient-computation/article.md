# Raw Data Parsing and Gradient Computation

Also called: FileReader, Raw Volume Data Reader Gradient Computation, RawInf parser, Volume Data Loading and Gradient Computation

## Overview
This method loads raw binary volume data from a dedicated metadata text file, extracts dimensions and data type, and computes per-voxel gradients for lighting [S1, S2, unofficial]. It differs from sibling loaders by integrating transfer function control point parsing and explicit gradient computation into a single raw data loading pipeline [S2, unofficial].

## How it works
**Inputs:**
1. A metadata text file (e.g., `RawInf`) containing configuration parameters [S1, unofficial].
2. A raw binary data file containing the volume voxel data [S1, unofficial].
3. An optional header file containing transfer function control points [S2, unofficial].
4. An optional pre-computed gradient file (`.grd`) [S2, unofficial].

**Outputs:**
1. A structured volume data object containing dimensions ($W, H, D$), voxel intensities (float array), gradients (3D vector array), intensity statistics (min/max), and transfer function control points [S1, S2, unofficial].

**Data Structures:**
* `RawInf_t`: Stores metadata.
    * `fileName`: `char[60]`
    * `res`: `Res_t` (struct with `x`, `y`, `z` integers)
    * `sampleType`: Enum (`UNSIGNED_CHAR`, `UNSIGNED_SHORT`, `FLOAT_POINT`)
    * `ratio`: `Ratio_t` (struct with `x`, `y`, `z` floats)
    * `endian`: Enum (`BIG`, `LITTLE`)
    * `size`: `int` [S1, unofficial]
* `RawData_t`: Stores loaded data.
    * `intensity`: `float*` array of size $W \times H \times D$
    * `gradient`: `Gradient_t*` array (or `sVector3D<float>*`) of size $W \times H \times D$
    * `maxInt`, `minInt`: `float`
    * `maxGra`, `minGra`: `float` [S1, unofficial]
* `sTransferControlPoint`: Stores transfer function data.
    * `Color`: `D3DXVECTOR4` (RGBA)
    * `IsoValue`: `int` [S2, unofficial]

**Steps:**
1. Open the metadata text file and read its entire content [S1, unofficial].
2. Search for keywords `raw-file`, `resolution`, `sample-type`, `ratio`, and `endian` [S1, unofficial].
3. Parse `resolution` as `WxHxD` and `ratio` as `X:Y:Z` [S1, unofficial]. Apply defaults if missing: `sample-type` = `UNSIGNED_CHAR`, `ratio` = `1.0:1.0:1.0`, `endian` = `LITTLE` [S1, unofficial].
4. If a header file is provided, read its dimensions and color/alpha knot counts [S2, unofficial]. If knot count $< 256$, read custom knots (Color RGB/IsoValue for color; Color.w/IsoValue for alpha) [S2, unofficial]. If $\ge 256$, read a 256-entry LUT of RGB integers and construct `sTransferControlPoint` with $w = i/255.0$ and $IsoValue = i$ for each entry $i$ [S2, unofficial].
5. Allocate memory for raw data based on parsed dimensions and `sampleType` [S1, unofficial].
6. Read raw bytes/floats from the file path specified in `raw-file` [S1, unofficial].
7. Attempt to load pre-computed gradients from a `.grd` file; if loading succeeds, use them; otherwise compute gradients and save them [S2, unofficial].
8. Compute gradients using central differences: $\mathbf{g} = (I(x+1, y, z) - I(x-1, y, z), I(x, y+1, z) - I(x, y-1, z), I(x, y, z+1) - I(x, y, z-1)) \times 0.5$ [S2, unofficial].
9. Handle boundaries by treating out-of-bounds samples as $0.0$ [S2, unofficial].
10. Smooth gradients using a 3x3x3 box filter [S2, unofficial].
11. Record minimum and maximum intensity values across the volume [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parse_and_load_volume(info_path, raw_path, header_path=None, grd_path=None):
    # 1. Parse metadata
    info_text = open(info_path, 'r').read()
    W, H, D = parse_resolution(extract_keyword(info_text, "resolution"))
    sample_type = parse_sample_type(extract_keyword(info_text, "sample-type")) or "UNSIGNED_CHAR"
    rx, ry, rz = parse_ratio(extract_keyword(info_text, "ratio")) or (1.0, 1.0, 1.0)
    endian = parse_endian(extract_keyword(info_text, "endian")) or "LITTLE"
    raw_file_name = extract_keyword(info_text, "raw-file")

    # 2. Load transfer functions
    transfer_points = []
    if header_path:
        transfer_points = load_transfer_control_points(header_path)

    # 3. Read raw data
    raw_bytes = open(raw_path, 'rb').read()
    intensity = convert_to_float_array(raw_bytes, sample_type, endian, W * H * D)

    # 4. Compute gradients
    gradient = compute_gradients(intensity, W, H, D, grd_path)

    # 5. Statistics
    min_int = min(intensity)
    max_int = max(intensity)

    return {"dimensions": (W, H, D), "intensity": intensity, "gradient": gradient,
            "min_intensity": min_int, "max_intensity": max_int, "transfer_points": transfer_points}

def compute_gradients(intensity, W, H, D, grd_path=None):
    # Attempt to load cached gradients; if unavailable, compute and save [S2, unofficial]
    if grd_path:
        cached = load_gradients_from_file(grd_path, W, H, D)
        if cached: return cached
    grad = [None] * (W * H * D)
    for z in range(D):
        for y in range(H):
            for x in range(W):
                idx = z * W * H + y * W + x
                gx = (get_sample(intensity, x + 1, y, z, W, H, D) - get_sample(intensity, x - 1, y, z, W, H, D)) * 0.5
                gy = (get_sample(intensity, x, y + 1, z, W, H, D) - get_sample(intensity, x, y - 1, z, W, H, D)) * 0.5
                gz = (get_sample(intensity, x, y, z + 1, W, H, D) - get_sample(intensity, x, y, z - 1, W, H, D)) * 0.5
                gx, gy, gz = smooth_3x3x3(intensity, x, y, z, W, H, D)
                grad[idx] = (gx, gy, gz)
    save_gradients_to_file(grad, grd_path) # [G] Standard binary I/O not detailed in sources
    return grad

def get_sample(data, x, y, z, W, H, D):
    if 0 <= x < W and 0 <= y < H and 0 <= z < D:
        return data[z * W * H + y * W + x]
    return 0.0 # Boundary handling per [S2, unofficial]

def smooth_3x3x3(data, cx, cy, cz, W, H, D):
    sum_gx, sum_gy, sum_gz = 0.0, 0.0, 0.0
    for dz in range(-1, 2):
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                gx = (get_sample(data, cx + dx + 1, cy + dy, cz + dz, W, H, D) - get_sample(data, cx + dx - 1, cy + dy, cz + dz, W, H, D)) * 0.5
                gy = (get_sample(data, cx + dx, cy + dy + 1, cz + dz, W, H, D) - get_sample(data, cx + dx, cy + dy - 1, cz + dz, W, H, D)) * 0.5
                gz = (get_sample(data, cx + dx, cy + dy, cz + dz + 1, W, H, D) - get_sample(data, cx + dx, cy + dy, cz + dz - 1, W, H, D)) * 0.5
                sum_gx += gx; sum_gy += gy; sum_gz += gz
    return sum_gx / 27.0, sum_gy / 27.0, sum_gz / 27.0

def extract_keyword(text, keyword):
    for line in text.splitlines():
        if keyword in line: return line.split(keyword, 1)[-1].strip()
    return None

def parse_resolution(s):
    parts = s.replace('x', ' ').replace('X', ' ').split()
    return int(parts[0]), int(parts[1]), int(parts[2])

def parse_ratio(s):
    return tuple(float(v) for v in s.split(':'))

def parse_sample_type(s):
    if s is None: return None
    return s.strip().upper()

def parse_endian(s):
    if s is None: return None
    return s.strip().upper()

def convert_to_float_array(raw_bytes, sample_type, endian, count):
    import struct
    fmt_map = {"UNSIGNED_CHAR": "B", "UNSIGNED_SHORT": "H", "FLOAT_POINT": "f"}
    fmt = fmt_map.get(sample_type, "B")
    endian_char = endian[0] if endian else "<"
    raw_values = struct.unpack(f"{endian_char}{count}{fmt}", raw_bytes)
    return [float(v) for v in raw_values]

def load_transfer_control_points(header_path):
    # [G] Standard header parsing logic inferred from S2 description
    # Reads dimensions and knot counts, then processes color/alpha knots or 256-entry LUT
    pass # Implementation details for binary header parsing not provided in sources

def load_gradients_from_file(path, W, H, D):
    # [G] Standard file I/O check; returns None if file missing/corrupt
    pass

def save_gradients_to_file(grad, path):
    # [G] Standard file I/O; writes gradient array to .grd file
    pass
```

## Operating characteristics
*   **Time Complexity:** $O(W \times H \times D)$ for reading data and computing gradients [G].
*   **Memory Complexity:** $O(W \times H \times D)$ for storing intensity and gradient arrays [G].
*   **Performance:** Gradient computation is CPU-bound; caching gradients to a `.grd` file reduces load time on subsequent runs [S2, unofficial].
*   **Strengths:** Handles multiple data types and endianness; integrates transfer function parsing; provides pre-smoothed gradients for lighting [S1, S2, unofficial].
*   **Limitations:** Relies on a specific text-based metadata format; zero-padding boundary handling may introduce edge artifacts [S2, unofficial].

## Background
This method is implemented in the `Scientific-visualization-Slicing-volume-rendering` and `DigitalVolumeLibrary` repositories [S1, S2, unofficial]. It follows the early scientific visualization practice of separating volume metadata from raw binary voxel data to maintain flexible data representation [S1, S2, unofficial].

## Sources
[S1] extrovert7986/Scientific-visualization-Slicing-volume-rendering, https://github.com/extrovert7986/Scientific-visualization-Slicing-volume-rendering, fetched 2026-10-26 (unofficial)
[S2] mihaipopescu/DigitalVolumeLibrary, https://github.com/mihaipopescu/DigitalVolumeLibrary, fetched 2026-10-27 (unofficial)
