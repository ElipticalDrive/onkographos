# Patient Orientation Conversion

Also called: Data Reorientation, HFS/FFP/FFS conversion, Patient Position Coordinate Transformation, Patient Position Orientation Conversion, Volume Axis Flipping

## Overview
Patient Orientation Conversion adjusts the spatial orientation of a volumetric dataset to match standard medical viewing conventions based on the `PatientPosition` metadata field found in the source file header [S1, unofficial]. It solves the problem of misaligned anatomical structures by applying specific row, column, or slice swaps depending on whether the patient was imaged Head-First Supine (HFS), Feet-First Prone (FFP), or Feet-First Supine (FFS) [S1, unofficial]. Unlike general axis swapping which handles coordinate system changes, this method performs data-level memory reordering to physically flip the voxel grid content [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A contiguous volume data array (`pData`) of type `short` (16-bit integer), dimensions `m_pnDimensions[3]` (X, Y, Z), and a string `m_strPatientPos` containing the orientation code [S1, unofficial].
- Input: Optional mask data array (`m_MaskData`) processed identically if present [S1, unofficial].
- Output: The same `pData` array with elements swapped in place to reflect the correct anatomical orientation [S1, unofficial].

**Data Structures and Layout:**
The data is stored in row-major order where Z varies slowest, Y is intermediate, and X is fastest [S1, unofficial].
- Element size: `sizeof(short)` bytes [S1, unofficial].
- Row stride (X-axis step): `stride_row = m_pnDimensions[0] * sizeof(short)` bytes [S1, unofficial].
- Slice stride (Y-Z plane step): `stride_slice = m_pnDimensions[0] * m_pnDimensions[1] * sizeof(short)` bytes [S1, unofficial].
- Total volume size: `m_pnDimensions[0] * m_pnDimensions[1] * m_pnDimensions[2] * sizeof(short)` bytes [S1, unofficial].

**Algorithm Steps:**
1. Read `m_strPatientPos` from the header [S1, unofficial].
2. Allocate a temporary buffer `pTmp` of size `stride_row` for HFS/FFS swaps, or `stride_slice` for FFP swaps [S1, unofficial].
3. Branch based on `m_strPatientPos`:
   - **HFS (Head First Supine):** Iterate Z from 0 to `m_pnDimensions[2]-1` [S1, unofficial]. For each slice, initialize pointers `p` to the start of the slice and `p1` to the end [S1, unofficial]. Iterate Y from 0 to `m_pnDimensions[1]/2 - 1` [S1, unofficial]. Swap the row at `p` with the row at `p1` [S1, unofficial]. Advance `p` by `stride_row` and decrement `p1` by `stride_row` [S1, unofficial].
   - **FFP (Feet First Prone):** Iterate Z from 0 to `m_pnDimensions[2]/2 - 1` [S1, unofficial]. Swap the entire slice at index `z` with the slice at index `m_pnDimensions[2] - z - 1` [S1, unofficial]. If mask data exists, apply the same slice swap to `m_MaskData` [S1, unofficial].
   - **FFS (Feet First Supine):** Initialize `p` to the start of the volume and `p1` to the end [S1, unofficial]. While `p < p1`, swap column-sized blocks (stride X) [S1, unofficial]. Advance `p` forward by column stride, decrement `p1` by column stride [S1, unofficial]. If mask data exists, apply the same swap to `m_MaskData` [S1, unofficial].
4. Free `pTmp` to prevent memory leaks [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def patient_orientation_conversion(p_data, mask_data, dimensions, patient_pos):
    """
    p_data: mutable buffer of short (16-bit integers)
    mask_data: optional mutable buffer of short with identical layout
    dimensions: tuple (X, Y, Z)
    patient_pos: string "HFS", "FFP", or "FFS"
    """
    X, Y, Z = dimensions
    elem_size = 2  # sizeof(short)
    row_stride = X * elem_size
    slice_stride = X * Y * elem_size
    total_size = X * Y * Z * elem_size

    def swap_blocks(ptr1, ptr2, size):
        temp = p_data[ptr1:ptr1+size]
        p_data[ptr1:ptr1+size] = p_data[ptr2:ptr2+size]
        p_data[ptr2:ptr2+size] = temp
        if mask_data is not None:
            mask_temp = mask_data[ptr1:ptr1+size]
            mask_data[ptr1:ptr1+size] = mask_data[ptr2:ptr2+size]
            mask_data[ptr2:ptr2+size] = mask_temp

    if patient_pos == "HFS":
        for z in range(Z):
            slice_start = z * slice_stride
            p = slice_start
            p1 = slice_start + (Y - 1) * row_stride
            for y in range(Y // 2):
                swap_blocks(p, p1, row_stride)
                p += row_stride
                p1 -= row_stride
    elif patient_pos == "FFP":
        for z in range(Z // 2):
            p = z * slice_stride
            p1 = (Z - 1 - z) * slice_stride
            swap_blocks(p, p1, slice_stride)
    elif patient_pos == "FFS":
        p = 0
        p1 = total_size - elem_size
        while p < p1:
            swap_blocks(p, p1, elem_size)
            p += elem_size
            p1 -= elem_size
```

**Parameters:**
- `m_strPatientPos`: String. Recognized values: "HFS", "FFP", "FFS" [S1, unofficial].
- Other values (HFDR, HFDL, FFDR, FFDL) trigger empty branches and apply no transformation [S1, unofficial].

**Edge Cases and Pitfalls:**
- The `Swap1` helper function is not defined in the source snippet but must swap `nSize` bytes between two pointers, typically implemented via `memcpy` or a temporary buffer [S1, unofficial].
- Temporary buffer allocation must be explicitly freed to prevent memory leaks [S1, unofficial].
- If `PatientPosition` is not one of the three recognized codes, no action is taken [S1, unofficial].
- Boundary checks on array indices are critical to avoid out-of-bounds access during pointer arithmetic [S1, unofficial].

## Operating characteristics
- **Time Complexity:** O(N) where N is the number of voxels, as each voxel is visited and swapped at most once [S1, unofficial].
- **Memory Complexity:** O(Row_Stride) for HFS/FFS or O(Slice_Stride) for FFP for the temporary buffer [S1, unofficial].
- **Performance:** Depends on the size of the temporary buffer and cache efficiency. Row-wise swaps (HFS) are cache-friendly. Slice swaps (FFP) may cause cache misses if slices are large. Full reversal (FFS) is sequential and cache-friendly [S1, unofficial].
- **Strengths:** Simple, fast, and preserves data integrity by using in-place swaps [S1, unofficial].
- **Limitations:** Only supports three specific orientations. Does not handle arbitrary rotations or other DICOM orientation codes [S1, unofficial].

## Background
This method originates from the IGS (Image Guided Surgery) application, specifically the `CMoriFileReader` class, which handles custom "Mori" file formats [S1, unofficial]. The code is part of an unofficial GitHub repository [S1, unofficial]. It is used to correct the orientation of volumetric data acquired in different patient positions before visualization or further processing [S1, unofficial].

## Sources
[S1] TechCloud-x/IGS, https://github.com/TechCloud-x/IGS, fetched 2026-10-26 (unofficial)
