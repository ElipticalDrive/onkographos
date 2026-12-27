# MMD2_MC_5/3
## Overview
MMD2_MC_5/3 is a lossless volumetric compression technique that applies a 2D Multiplicative Multiresolution Decomposition (MMD) for spatial decomposition within each slice, followed by an MC_5/3 filter in the inter-slice direction, and encodes the resulting sub-bands using 3D SPIHT [S1]. It differs from [MMD1_MC_5/3](23818-mmd1-mc-5-3.md) by using 2D MMD in both $x$ and $y$ directions for spatial decorrelation, whereas MMD1_MC_5/3 uses 1D MMD in $x$ and 1D integer wavelet transform in $y$ [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D medical image volume $X$ with dimensions $N_x \times N_y \times N_z$.
*   **Output:** A compressed bitstream representing the volume losslessly.

**Data Structures:**
The volume is processed as a set of Groups of Slices (GOS), where each GOS contains $M$ consecutive slices in the $z$-direction [S1]. The exact value of $M$ is not given in the sources [G].

**Steps:**
1.  **Spatial Decomposition (2D MMD):** For each slice in the volume, apply a 2D MMD in the $x$ and $y$ directions [S1]. This replaces the 1D MMD ($x$) and 1D integer wavelet transform ($y$) used in MMD1_MC_5/3 [S1].
2.  **Inter-slice Filtering (MC_5/3):** Apply the MC_5/3 filter in the $z$-direction to the sub-bands obtained from the spatial decomposition [S1]. The MC_5/3 filter uses different prediction techniques to reduce the energy of the sub-bands [S1]. Each inter-slice data segment is divided into blocks, and each block is either left unfiltered or filtered by one of the available prediction techniques [S1].
3.  **Coding (3D SPIHT):** Encode the filtered sub-bands using 3D SPIHT (Set Partitioning in Hierarchical Trees) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def MMD2_MC_5_3_compress(volume_X):
    # Input: 3D volume X as a 3D list/array of shape (Nx, Ny, Nz)
    # Output: Compressed bitstream
    volume_mmd = [[[0 for _ in range(volume_X.shape[2])] for _ in range(volume_X.shape[1])] for _ in range(volume_X.shape[0])]
    
    # Step 1: Spatial decomposition using 2D MMD for each slice
    for z in range(volume_X.shape[2]):
        slice_xy = [[volume_X[x][y][z] for y in range(volume_X.shape[1])] for x in range(volume_X.shape[0])]
        # Apply 2D MMD in x and y directions
        # Source does not provide explicit MMD formulas; standard 2D MMD applies
        # multiplicative multiresolution decomposition across both spatial axes [S1]
        slice_mmd = apply_2d_mmd(slice_xy)
        for x in range(volume_X.shape[0]):
            for y in range(volume_X.shape[1]):
                volume_mmd[x][y][z] = slice_mmd[x][y]

    # Step 2: Inter-slice filtering using MC_5/3 in z-direction
    # MC_5/3 filter operates on sub-bands along z-axis, dividing data into blocks
    # and applying block-specific prediction techniques to reduce energy [S1]
    volume_filtered = apply_mc_5_3_filter_z(volume_mmd)

    # Step 3: Code with 3D SPIHT
    bitstream = encode_3d_spiht(volume_filtered)
    return bitstream

def apply_2d_mmd(slice_xy):
    # Computes 2D MMD coefficients for a single slice
    # Source does not provide 2D MMD formulas.
    pass # Source does not provide 2D MMD formulas.

def apply_mc_5_3_filter_z(volume_mmd):
    # Applies MC_5/3 prediction techniques along the z-axis on block boundaries
    # Source does not provide MC_5/3 formulas.
    pass # Source does not provide MC_5/3 formulas.

def encode_3d_spiht(volume_filtered):
    # Encodes 3D sub-band data using Set Partitioning in Hierarchical Trees
    # Standard lossless coding algorithm for wavelet coefficients
    # Source does not provide 3D SPIHT implementation details.
    pass # Source does not provide 3D SPIHT implementation details.
```

**Parameters:**
*   $M$: Number of consecutive slices in a Group of Slices (GOS). Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   The exact mathematical formulas for 2D MMD, the MC_5/3 filter prediction techniques, and the 3D SPIHT encoder are not provided in the source excerpt [S1].
*   The MMD approach permits lossless improvement compared with classic approaches such as 3D SPIHT and JP3D [S1].

## Subtopics

### WT_MC_5/3
WT_MC_5/3 is a compression technique using a 2D integer wavelet transform in the spatial directions ($x, y$) followed by the MC_5/3 filter in the inter-slice direction ($z$), coded with 3D SPIHT [S1]. It differs from MMD2_MC_5/3 by using the 2D integer wavelet transform instead of 2D MMD for spatial decomposition [S1]. It is used as a reference compression technique for evaluating the performance of MMD-based techniques on 3D medical images [S1].

## Operating characteristics
*   **Lossless Compression:** The MMD approach permits lossless improvement compared with classic approaches such as 3D SPIHT and JP3D [S1].
*   **Performance:** The paper discusses lossless compression results of volumetric medical images in Section 4, but specific quantitative performance metrics (compression ratios, PSNR, SSIM) are not provided in the source excerpt [S1].
*   **Complexity:** Not given in the sources.
*   **Memory:** Not given in the sources.

## Background
The technique is presented in the paper "Multiplicative Multiresolution Decomposition for Lossless Volumetric Medical Images Compression" [S1]. The paper introduces MMD-based techniques (MMD1_3D-SPIHT, MMD1_MC_5/3, MMD2_MC_5/3) and compares them with WT-based techniques (WT_3D-SPIHT, WT_MC_5/3) and classic approaches (3D SPIHT, JP3D) for lossless compression of volumetric medical images [S1].

## Sources
[S1] Multiplicative Multiresolution Decomposition for Lossless Volumetric Medical Images Compression, https://doi.org/10.3311/ppee.20256, fetched 2026-10-30
