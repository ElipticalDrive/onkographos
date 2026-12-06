# Voxel Material Packing

Also called: Voxel Data Packing, Voxel uint32_t layout

## Overview
Voxel Material Packing encodes material identity and color properties into a single 32-bit integer per voxel, enabling efficient memory access and indexing within voxel-based rendering engines [S1, unofficial]. It differs from [Voxel Data Packing and Mapping](17230-voxel-data-packing-and-mapping.md) by focusing on material indexing rather than initial host-to-GPU format conversion, and from [Voxel Block Data Layout](7171-voxel-block-data-layout.md) by using a flat per-voxel structure rather than a hierarchical block organization.

## How it works
**Inputs and Outputs:**
- Input: A set of material properties (ID, RGB color) for each voxel.
- Output: A 32-bit integer value per voxel containing packed material ID and color channels.

**Data Structures:**
The core data structure is a 32-bit unsigned integer (`uint32_t`). The layout is fixed as follows:
- Bits [31..24]: 8-bit Material ID (supports up to 256 distinct materials) [S1, unofficial].
- Bits [23..16]: 8-bit Red channel [S1, unofficial].
- Bits [15..8]: 8-bit Green channel [S1, unofficial].
- Bits [7..0]: 8-bit Blue channel [S1, unofficial].

**Parameters:**
- Maximum number of materials managed by the `MaterialManager`: 256 [S1, unofficial].

**Steps:**
1. Retrieve the 8-bit material ID for the voxel.
2. Retrieve the 8-bit Red, Green, and Blue color components for the voxel.
3. Shift the material ID left by 24 bits.
4. Shift the Red component left by 16 bits.
5. Shift the Green component left by 8 bits.
6. Combine all components using bitwise OR operations to form the final 32-bit integer.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_voxel_material(material_id: int, r: int, g: int, b: int) -> int:
    """
    Pack material ID and RGB color into a single 32-bit integer.
    
    Args:
        material_id: 8-bit integer (0-255)
        r: 8-bit integer (0-255)
        g: 8-bit integer (0-255)
        b: 8-bit integer (0-255)
        
    Returns:
        32-bit integer with packed data
    """
    # Validate inputs are within 8-bit range
    assert 0 <= material_id <= 255
    assert 0 <= r <= 255
    assert 0 <= g <= 255
    assert 0 <= b <= 255
    
    # Pack into 32-bit integer
    # Bits [31..24]: material_id
    # Bits [23..16]: r
    # Bits [15..8]: g
    # Bits [7..0]: b
    packed = (material_id << 24) | (r << 16) | (g << 8) | b
    
    return packed

def unpack_voxel_material(packed: int) -> tuple:
    """
    Unpack material ID and RGB color from a 32-bit integer.
    
    Args:
        packed: 32-bit integer with packed data
        
    Returns:
        Tuple of (material_id, r, g, b)
    """
    material_id = (packed >> 24) & 0xFF
    r = (packed >> 16) & 0xFF
    g = (packed >> 8) & 0xFF
    b = packed & 0xFF
    
    return (material_id, r, g, b)
```

**Edge Cases and Pitfalls:**
- Precision: The 8-bit color channels limit color accuracy to 256 levels per channel [S1, unofficial].
- Boundary: Material IDs must be within 0-255 range; exceeding this causes overflow into color channels [S1, unofficial].
- Degenerate Input: Empty or null material data should be handled by assigning a default material ID (e.g., 0) and black color [G].

## Subtopics

### [Voxel Block Data Layout](7171-voxel-block-data-layout.md)
This layout stores 3D voxel coordinates within a single 32-bit integer to optimize memory access and indexing in voxel-based rendering engines. It packs spatial position into a dense integer key while storing material or color data separately as an 8-bit palette index.

### [Voxel Data Packing and Mapping](17230-voxel-data-packing-and-mapping.md)
Voxel Data Packing and Mapping optimizes volume data storage and transfer by converting floating-point datasets into compact 8-bit integer formats for graphics memory. It solves bandwidth and memory constraints during data loading by packing up to four data values into a single 32-bit voxel. It differs from [Voxel Material Packing](4907-voxel-material-packing.md) by focusing on initial host-to-GPU format conversion rather than material indexing. It differs from [Voxel Block Data Layout](7171-voxel-block-data-layout.md) by operating on a per-voxel packing basis rather than a hierarchical block structure [G].

### Voxel Primitive Encoding Layout
Each primitive within a voxel volume specifies its own `position`, `size`, `materialType` (e.g., "PALETTE_INDEX"), `material` integer, `bufferView` integer, and `encoding` object. The `encoding` object contains a `type` string (e.g., "RLE") and a `bits` array of integers that defines the bit depth per attribute in order (e.g., `[4, 8]` allocates 4 bits to the first attribute and 8 bits to the second) [S2, unofficial].

### Voxel Memory Format (2-byte)
Voxel storage uses 2 bytes total: 1 byte for material index (enum) and 1 byte for quantized occupancy (8-bit) [S3, unofficial]. Decoding occupancy for non-air materials follows the formula $occupancy = (value + 1) / 256.0$, while air materials have occupancy 0.0, ensuring precise representation for air unlike $value / 255.0$ [S3, unofficial]. Invalid states (material = Air and occupancy != 0) are handled by branchless code masking occupancy to 0 if material is Air (0) [S3, unofficial].

### Voxel Data Structure and Packing
The voxel struct contains `float4 valueAndGradient` (x=value, yzw=gradient) and `uint materialIndex`. The packed voxel struct contains `uint packedValueAndMaterialIndex` and `uint packedGradient`. Packing involves converting value to f16 and ORing with `(materialIndex << 16)`, while gradient is octahedral quad encoded and packed. Unpacking reverses this: value is converted from f16 to f32, gradient is unpacked and un-octahedral encoded, and materialIndex is extracted by shifting right by 16 bits [S4, unofficial]. Precision loss in packing is acceptable because operations are only meaningful when the value is close to 0 (near the isosurface) [S4, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Memory: 4 bytes per voxel for the 32-bit packed format [S1, unofficial].
- Time: O(1) for packing and unpacking operations [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Supports up to 256 distinct materials per voxel [S1, unofficial].

**Strengths and Limitations:**
- Strengths: Compact memory footprint, efficient bitwise operations, simple implementation [S1, unofficial].
- Limitations: Limited color accuracy (8-bit per channel), fixed material count (256) [S1, unofficial].

**When to Use:**
- Use when memory efficiency is critical and material count is limited to 256 [S1, unofficial].
- Do not use when high color fidelity or more than 256 materials are required [G].

## Background
Voxel Material Packing originated in the context of voxel-based rendering engines, specifically in the `bad-apple-voxel-raytracer` project [S1, unofficial]. It was developed to optimize memory access and indexing by encoding material properties into a single 32-bit integer, allowing up to 256 distinct materials to be managed by a `MaterialManager` [S1, unofficial].

## Sources
[S1] NiekMSoftware/bad-apple-voxel-raytracer, https://github.com/NiekMSoftware/bad-apple-voxel-raytracer, fetched 2026-10-24 (unofficial)
[S2] Voxel data format, https://github.com/enkisoftware/OpenVoxelFileFormat/issues/4, fetched 2026-10-27 (unofficial)
[S3] Voxel terrain: storage, https://zeux.io/2017/03/27/voxel-terrain-storage/, fetched 2026-10-29 (unofficial)
[S4] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
