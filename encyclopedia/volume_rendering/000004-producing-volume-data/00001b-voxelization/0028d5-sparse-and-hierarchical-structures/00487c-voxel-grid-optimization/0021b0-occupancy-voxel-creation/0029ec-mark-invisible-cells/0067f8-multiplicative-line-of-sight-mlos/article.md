# Multiplicative Line Of Sight (MLOS)
Also called: MLOS (Multiplicative Line Of Sight)

## Overview
MLOS is a voxel filtering method used to isolate non-zero voxels in sparse volume reconstruction by leveraging calibration mapping and pixel intensities [S1, unofficial]. It sets apart from additive or algebraic initialization methods by using the product of pixel intensities across multiple views to determine voxel significance, effectively reducing the reconstruction domain to only those voxels with non-negligible intensity [S1, unofficial].

## How it works
**Inputs:**
- A 3D voxel grid [S1, unofficial].
- $N$ camera calibration matrices [S1, unofficial].
- $N$ projection images (pixel intensities) [S1, unofficial].

**Outputs:**
- A filtered volume containing only voxels with non-negligible intensity [S1, unofficial].

**Data Structures:**
- 3D array for the voxel grid [S1, unofficial].
- List of $N$ calibration matrices [S1, unofficial].
- List of $N$ 2D image arrays [S1, unofficial].

**Steps:**
1. For each voxel $v$ in the 3D grid, determine the corresponding pixel coordinates $(u_i, v_i)$ for each camera $i \in \{1, \dots, N\}$ using the camera calibration matrices [S1, unofficial].
2. Retrieve the intensity $I_i$ of the pixel at $(u_i, v_i)$ from the $i$-th projection image [S1, unofficial].
3. Check if the intensity of each corresponding pixel is greater than zero; if so, their product is also greater than zero, indicating the voxel has non-negligible intensity [S1, unofficial].
4. Compute the product of intensities: $P_v = \prod_{i=1}^{N} I_i$ [S1, unofficial].
5. If $P_v > 0$, compute the initial voxel value: $V_v = P_v^{1/N}$, where $N$ is the number of cameras [S1, unofficial].
6. Assign $V_v$ to the voxel. If $P_v = 0$, the voxel is marked as negligible [S1, unofficial].

**Formulas:**
$$ P_v = \prod_{i=1}^{N} I_i $$
$$ V_v = P_v^{1/N} $$
Where:
- $P_v$ is the product of pixel intensities for voxel $v$ [S1, unofficial].
- $I_i$ is the intensity of the pixel corresponding to voxel $v$ in camera $i$'s image [S1, unofficial].
- $N$ is the number of cameras [S1, unofficial].
- $V_v$ is the initial value assigned to voxel $v$ [S1, unofficial].

**Parameters:**
- $N$: Number of cameras. Typical value: 4 [S1, unofficial].

**Edge Cases and Pitfalls:**
- If any pixel intensity is zero, the product is zero, and the voxel is discarded [S1, unofficial].
- Background subtraction is required as preprocessing to ensure non-zero intensities correspond only to particles [S1, unofficial].
- Calibration errors can lead to incorrect pixel mapping, causing false negatives or positives [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mlos_reconstruct(voxel_grid, calibration_matrices, images):
    """
    Reconstructs a sparse volume using Multiplicative Line Of Sight.
    
    Args:
        voxel_grid: 3D list of floats representing the voxel grid.
        calibration_matrices: List of N 4x4 lists representing camera calibration matrices.
        images: List of N 2D lists representing projection images.
        
    Returns:
        Reconstructed 3D volume with initial values.
    """
    N = len(calibration_matrices)
    depth, height, width = len(voxel_grid), len(voxel_grid[0]), len(voxel_grid[0][0])
    volume = [[[0.0] * width for _ in range(height)] for _ in range(depth)]
    
    for x in range(depth):
        for y in range(height):
            for z in range(width):
                product = 1.0
                for i in range(N):
                    # Project 3D voxel center to 2D image coordinates using camera i's calibration matrix
                    u, v = project_3d_to_2d(x, y, z, calibration_matrices[i])
                    
                    if 0 <= u < width and 0 <= v < height:
                        intensity = images[i][int(v)][int(u)]
                        product *= intensity
                    else:
                        product = 0.0
                        break
                
                if product > 0:
                    volume[x][y][z] = product ** (1.0 / N)
                else:
                    volume[x][y][z] = 0.0
    return volume

def project_3d_to_2d(x, y, z, matrix):
    # Applies the 4x4 calibration matrix to the homogeneous 3D point [x, y, z, 1.0]
    # and returns normalized 2D coordinates (u, v) [G].
    w = matrix[0][0]*x + matrix[0][1]*y + matrix[0][2]*z + matrix[0][3]
    u = (matrix[2][0]*x + matrix[2][1]*y + matrix[2][2]*z + matrix[2][3]) / w
    v = (matrix[3][0]*x + matrix[3][1]*y + matrix[3][2]*z + matrix[3][3]) / w
    return u, v
```

## Subtopics

### MinLOS
MinLOS is a variant of MLOS that initializes the 3D particle volume by assigning each voxel the minimum value of the pixels corresponding to it in the projection images [S1, unofficial]. Proposed by Maas et al. in 2009, it offers an alternative initialization strategy compared to the multiplicative approach of MLOS [S1, unofficial].

## Operating characteristics
- **Performance:** For a typical installation of four cameras, approximately 95% of voxels have negligible intensity [S1, unofficial]. This allows algebraic reconstruction to be limited to approximately 5% of the volume's voxels, significantly reducing computational cost [S1, unofficial].
- **Strengths:** Efficiently reduces the search space for reconstruction algorithms by filtering out empty or background voxels [S1, unofficial].
- **Limitations:** Relies heavily on accurate calibration and requires background subtraction preprocessing [S1, unofficial].
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.

## Background
MLOS was proposed by Atkinson and Soria in 2009 [S1, unofficial]. It is based on the concept of sparse volumes and initial particle location estimation [S1, unofficial]. The method is used in Tomo-PIV (Tomographic Particle Image Velocimetry) to improve the efficiency of volume reconstruction by focusing computational resources on regions with actual particle presence [S1, unofficial].

## Sources
[S1] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
