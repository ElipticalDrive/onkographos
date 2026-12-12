# Raw 2D Image Stream Loading

Also called: Image Sequence to Voxel Grid Import, voglRaw, Voxmap Import from Image Sequence

## Overview
Imports a sequence of 2D images into a 3D voxel grid (Voxmap), storing dimensions, metadata, and raw voxel data in separate files [S1, unofficial]. It accepts input from a list of files containing raw 2D images instead of a single 3D TIFF file [S2]. Unlike [Voxel data loading and quantization](2478-voxel-data-loading-and-quantization.md), which handles quantization, this method focuses on the structural assembly of a voxel grid from an image stream, potentially preceded by fixed-length headers [S2].

## How it works
**Inputs and Outputs:**
- **Input:** A directory path containing image files (extensions: `*.jpg`, `*.jpeg`, `*.tif`, `*.tiff`, `*.png`) [S1, unofficial]. Alternatively, command-line arguments specify file names, image sizes, header length, and voxel data type for raw 2D files (voxel streams in row-major order) [S2].
- **Output:** A 3D voxel grid stored in memory, with metadata saved to `<outbase>.json` and raw voxel data saved to `<outbase>.data` [S1, unofficial].

**Data Structures:**
- **Voxmap:** Stores dimensions $X, Y, Z$ and a contiguous memory `store` of size $X \times Y \times Z$ [S1, unofficial].
- **Stride:**
  - $ystride = X$
  - $zstride = X \times Y$ [S1, unofficial]

**Steps:**
1. **Clear existing data:** Set $X=Y=Z=0$, resize `store` to 0, reset metadata and transforms [S1, unofficial].
2. **Collect files:** Recursively traverse the source directory to collect all image files with extensions `*.jpg`, `*.jpeg`, `*.tif`, `*.tiff`, `*.png` into a list `ifns` [S1, unofficial].
3. **Determine dimensions:** Load the first image `ifns[0]` to determine width $X$ and height $Y$ [S1, unofficial]. Set $Z$ to the total number of files in `ifns` [S1, unofficial].
4. **Validate size:** Check if $X \times Y \times Z$ exceeds $MAXMVOX \times 1024 \times 1024$ [S1, unofficial]. If so, clear and return false [S1, unofficial].
5. **Allocate memory:** Resize `store` to $X \times Y \times Z$ [S1, unofficial]. Set $ystride = X$, $zstride = X \times Y$ [S1, unofficial]. Set data pointer to `store.data()` [S1, unofficial].
6. **Load and copy:** Loop $z$ from 0 to $Z-1$: Load image `ifns[z]` [S1, unofficial]. Verify width/height match $X/Y$ [S1, unofficial]. Loop $y$ from 0 to $Y-1$: `memcpy` `img.scanLine(y)` into `data + z*zstride + y*X` with length $X$ [S1, unofficial].
7. **Save:** Save metadata to `outbase + ".json"` using `saveJson` [S1, unofficial]. Save raw voxel data to `outbase + ".data"` by writing `zstride` bytes for each $z$-slice [S1, unofficial].

**Parameters:**
- **Header Length:** For raw 2D files, a fixed-length header may precede the voxel stream [S2].
- **Data Type:** Specified on command line (e.g., `ushort`) [S2].
- **Data Range:** Optional range for visualization (e.g., `0 4095`) [S2].
- **LUT:** Optional lookup table indices (e.g., `135 155`) [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_raw_2d_image_stream(source_dir, outbase):
    # 1. Clear existing data
    X = 0
    Y = 0
    Z = 0
    store = bytearray()
    meta = {}
    transforms = []

    # 2. Collect files
    ifns = []
    def collect_files(path):
        for entry in os.listdir(path):
            full_path = os.path.join(path, entry)
            if os.path.isdir(full_path):
                collect_files(full_path)
            elif entry.lower().endswith(('.jpg', '.jpeg', '.tif', '.tiff', '.png')):
                ifns.append(full_path)
    collect_files(source_dir)
    if not ifns:
        return False

    # 3. Determine dimensions
    first_img = open_image(ifns[0])
    X = first_img.width
    Y = first_img.height
    Z = len(ifns)

    # 4. Validate size
    MAXMVOX = 1024 # Value not given in the sources [G]
    if X * Y * Z > MAXMVOX * 1024 * 1024:
        store = bytearray()
        return False

    # 5. Allocate memory
    store = bytearray(X * Y * Z)
    ystride = X
    zstride = X * Y
    data = store

    # 6. Load and copy
    for z in range(Z):
        img = open_image(ifns[z])
        if img.width != X or img.height != Y:
            raise ValueError("Image dimensions mismatch")
        for y in range(Y):
            scanline = img.scanLine(y)
            offset = z * zstride + y * X
            data[offset:offset + X] = scanline[:X]

    # 7. Save
    with open(outbase + ".json", "w") as f:
        json.dump(meta, f)
    with open(outbase + ".data", "wb") as f:
        for z in range(Z):
            slice_start = z * zstride
            slice_end = slice_start + zstride
            f.write(data[slice_start:slice_end])

    return True

class Image:
    def __init__(self, width, height, data):
        self.width = width
        self.height = height
        self._data = data
    def scanLine(self, y):
        return self._data[y * self.width : (y + 1) * self.width]

def open_image(path):
    # Reads file at path, extracts width, height, and raw pixel bytes.
    # Format-specific parsing (e.g., TIFF/PPM headers) not given in sources [G].
    with open(path, "rb") as f:
        raw = f.read()
    # Placeholder for format-specific header parsing [G]
    width = 256
    height = 256
    data = raw[header_length:]
    return Image(width, height, data)

def write_json(path, data):
    # Serializes dict `data` to JSON string and writes to `path`.
    with open(path, "w") as f:
        json.dump(data, f)
```

## Subtopics

### Image-Only Camera Reader
Reads cameras from a directory of images, assuming fixed FoV or computing it from width [S3, unofficial]. Lists and sorts filenames, opens image, converts to RGBA, and composites with background [S3, unofficial]. If FovY is None, computes focal_length_x from FovX and width, then FovY from focal_length_x and height [S3, unofficial].

## Operating characteristics
Time and memory complexity: Not given in the sources. Strengths and limitations: Not given in the sources. When to use: Not given in the sources.

## Background
Originated in the SGI (Silicon Graphics) volume rendering tools, specifically `voglRaw`, which provides functionality identical to `voglCache` but accepts input from a list of files of raw 2D images [S2]. It is part of the `vogl` suite for volume visualization [S2].

## Sources
[S1] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
[S2] Appendix A. Volume Rendering Examples, https://techpubs.jurassic.nl/library/manuals/3000/007-3720-002/sgi_html/apa.html, fetched 2026-10-30
[S3] jibo27/3DGS_Hierarchical_Training, https://github.com/jibo27/3DGS_Hierarchical_Training, fetched 2026-10-27 (unofficial)
