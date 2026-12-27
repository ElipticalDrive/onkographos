# Chroma Subsampling

Also called: Chroma Subsampling for Volumetric Data, Chroma subsampling for volume, Color component subsampling

## Overview
Chroma subsampling reduces the bitrate of volumetric color data by lowering the resolution of chrominance components (U, V) while maintaining full resolution for luminance (Y) [S1]. Unlike direct subsampling which causes significant information loss in sparse volumes, this method defines one color value for every eight adjacent corners, preserving color quality at low bitrates [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A set of existing voxels with luminance (Y) and chrominance (U, V) values, organized in a spatial grid [S1].
- **Output:** A compressed representation where chrominance is stored at 1/8th the spatial density of the original voxel grid, with luminance remaining at full resolution [S1].

**Data Structures:**
The method operates on non-overlapping groups of eight adjacent corners in the 3D grid [S1]. Chrominance values are derived per group and stored in a sparse map indexed by group coordinates [S1].

**Numbered Steps:**
1. Group the 3D volume grid into non-overlapping $2 \times 2 \times 2$ blocks of corners [S1].
2. For each group, determine if any of the eight corners contain an existing voxel [S1].
3. If no existing voxel is present in any corner, define the subsampled chrominance value for the group as transparent [S1].
4. If one or more voxels are present, collect the chrominance values from all existing voxels in the group [S1].
5. Compute the median of these collected chrominance values and assign it as the representative color for the group [S1].
6. Process the luminance (Y) channel separately at its original resolution without subsampling [S1].
7. On the decoder side, reconstruct missing chrominance values by interpolating from neighboring voxels or repeating the preceding sample [S1]. The repeating approach is employed in simulations because viewers' sense of colour is barely affected [S1].

**Formulas:**
Let $G$ be a group of eight adjacent corners. Let $V_i$ be the set of existing voxels in $G$. Let $C(v)$ be the chrominance vector $(U, V)$ of voxel $v$.
The subsampled chrominance $C_{sub}$ for group $G$ is:
$$ C_{sub}(G) = \begin{cases} \text{Transparent} & \text{if } V_i = \emptyset \\ \text{median}(\{C(v) \mid v \in V_i\}) & \text{if } V_i \neq \emptyset \end{cases} $$

**Parameters:**
- **Group Size:** $2 \times 2 \times 2$ corners (8 voxels per group) [S1].
- **Aggregation Method:** The median method is explicitly chosen over the average method because it provides better sharpness and is less influenced by outlier values, ignoring high-difference values [S1].

**Edge Cases and Pitfalls:**
- **Empty Groups:** If a group contains no existing voxels, the chrominance is defined as transparent [S1].
- **Outliers:** The median method mitigates the impact of outlier chrominance values within a group, which is critical for sparse volumes where adjacent voxels may have vastly different colors [S1].
- **Decoder Artifacts:** Missing values during decoding are handled by repetition or interpolation [S1]. The repeating approach is sufficient for simulation as human colour perception is barely affected [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def chroma_subsample_volume(voxels):
    """
    voxels: dict mapping (x, y, z) to {'Y': float, 'U': float, 'V': float}
    Returns: dict mapping group_key (x, y, z) to (U_sub, V_sub)
    """
    subsampled_chroma = {}
    if not voxels:
        return subsampled_chroma
    xs = [p[0] for p in voxels.keys()]
    ys = [p[1] for p in voxels.keys()]
    zs = [p[2] for p in voxels.keys()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    for x in range(min_x, max_x + 1, 2):
        for y in range(min_y, max_y + 1, 2):
            for z in range(min_z, max_z + 1, 2):
                existing_voxels = []
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            coord = (x + dx, y + dy, z + dz)
                            if coord in voxels:
                                existing_voxels.append(voxels[coord])
                if not existing_voxels:
                    subsampled_chroma[(x, y, z)] = (None, None)
                else:
                    u_vals = [v['U'] for v in existing_voxels]
                    v_vals = [v['V'] for v in existing_voxels]
                    u_median = sorted(u_vals)[len(u_vals) // 2]
                    v_median = sorted(v_vals)[len(v_vals) // 2]
                    subsampled_chroma[(x, y, z)] = (u_median, v_median)
    return subsampled_chroma
```

## Subtopics

### Depth-Plane Reduction
A complementary technique that reduces the number of depth planes by shifting voxels forward to fill empty space, reducing high frequencies after transformation [S1]. It is chosen when the volume represents a surface rather than a solid object, as the inside is generally occluded [S1].

### Luminance Preservation
Keeping Y at full resolution while subsampling U and V [S1]. The experimental bitrate measurements explicitly exclude bits for the luminance component, focusing solely on chrominance compression [S1].

## Operating characteristics
- **Time Complexity:** The encoding step iterates through the volume grid in $2 \times 2 \times 2$ blocks, making it linear with respect to the number of voxels $N$, i.e., $O(N)$ [G]. The median calculation for each group processes at most 8 elements, taking constant time [G].
- **Memory Complexity:** The output size for chrominance is reduced by a factor of 8 compared to the original voxel count [S1]. Total memory is $O(N)$ for luminance plus $O(N/8)$ for chrominance [G].
- **Measured Performance:** In the Leo sequence experiment, chroma subsampling achieved 39.30 dB PSNR at 1.18 bpv (bits per voxel), whereas non-subsampling required 2.90 bpv for the same quality [S1].
- **Strengths:** Prevents complete loss of chroma information at low bitrates (avoiding grey objects); median method reduces outlier influence; simple to implement [S1].
- **Limitations:** Only applies to chrominance; luminance is not compressed by this method; requires handling of sparse data structures [S1].
- **When to Use:** When encoding volumetric data for view synthesis where bitrate is constrained and color fidelity is important, particularly for sparse surface representations [S1].
- **When Not to Use:** When full volumetric density is required and color artifacts from median approximation are unacceptable, or when luminance compression is also needed [G].

## Background
Chroma subsampling for volumetric data was proposed in the context of realistic view synthesis applications, specifically for multiview volume reconstruction [S1]. The method was developed to address the issue that direct subsampling of volumes causes significant information loss due to the sparse nature of volumetric data, where intensity and color are defined only for existing voxels [S1]. The technique was tested on the multiview Leo sequence captured at the University of Bristol [S1].

## Sources
[S1] Colour volumetric compression for realistic view synthesis applications, https://doi.org/10.1007/s11042-010-0484-4, fetched 2026-10-26
