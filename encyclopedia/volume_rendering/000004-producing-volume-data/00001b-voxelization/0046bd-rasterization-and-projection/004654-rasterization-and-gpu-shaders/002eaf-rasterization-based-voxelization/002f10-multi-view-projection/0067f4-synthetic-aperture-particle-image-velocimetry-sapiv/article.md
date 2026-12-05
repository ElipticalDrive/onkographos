# Synthetic Aperture Particle Image Velocimetry (SAPIV)
Also called: SAPIV (Synthetic Aperture Particle Image Velocimetry)
## Overview
SAPIV is a particle volume reconstruction method inspired by synthetic aperture processing techniques used in interferometry to improve radar image resolution, utilizing multiple cameras [S1, unofficial]. Unlike standard tomographic methods, SAPIV synthesizes a high-resolution "Image of Synthetic Aperture" (IOS) from multi-view measurements, enabling direct particle extraction with fewer cameras than traditional iterative algorithms like MART [S1, unofficial].

## How it works
**Inputs:**
- A set of $N$ 2D particle images captured by $N$ calibrated cameras at different viewing angles [S1, unofficial].
- Calibration data establishing a 2D-3D position correspondence function [S1, unofficial].

**Outputs:**
- A 3D voxel grid representing the particle volume, where occupied voxels correspond to particle locations [S1, unofficial].

**Data Structures:**
- **IOS (Image of Synthetic Aperture):** A stack of 2D images, one for each Z-plane of the volume, resulting from the synthetic aperture generation [S1, unofficial]. The IOS background exhibits a high noise rate compared to standard Tomo-PIV particle images [S1, unofficial].
- **Voxel Grid:** A 3D array of size $R_x \times R_y \times R_z$ storing voxel occupancy or intensity values [S1, unofficial].

**Steps:**
1. **Calibration:** Perform calibration to create a 2D-3D position correspondence function using the method by Vaish et al. [S1, unofficial].
2. **Synthetic Aperture Generation:** Implement the synthetic aperture generation algorithm to create the IOS from measurements at multiple viewing angles [S1, unofficial].
3. **Z-Axis Centering:** Center the created IOS map on different planes along the Z-axis of the volume [S1, unofficial].
4. **Particle Extraction:** Apply particle extraction to the IOS after thresholding to obtain 2D positions within each Z-plane [S1, unofficial].
5. **3D Position Recovery:** Convert the extracted 2D positions in the IOS slices back into 3D coordinates using the calibration function [S1, unofficial].
6. **Volume Reconstruction:** Reconstruct the target volume using the obtained 3D positions by marking the corresponding voxels in the grid [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sapiv_reconstruct(camera_images, calibration_func, threshold, resolution):
    # resolution = (Rx, Ry, Rz)
    Rx, Ry, Rz = resolution
    # Step 2 & 3: Generate IOS and center on Z-planes
    ios_stack = generate_synthetic_aperture_image(camera_images) # [G] Synthetic aperture aggregation algorithm not detailed in sources
    voxel_grid = [[[0.0] * Rx for _ in range(Ry)] for _ in range(Rz)]

    for z in range(Rz):
        ios_slice = ios_stack[z]
        # Step 4: Particle extraction after thresholding
        for y in range(Ry):
            for x in range(Rx):
                if ios_slice[y][x] > threshold:
                    # Step 5: Convert 2D IOS coordinates to 3D positions
                    pos_3d = calibration_func.map_2d_to_3d(x, y, z)
                    # Step 6: Reconstruct volume using obtained 3D positions
                    voxel_grid[z][int(pos_3d.y)][int(pos_3d.x)] = ios_slice[y][x]
    return voxel_grid
```

**Parameters:**
- **Number of Cameras:** The method is designed to work with a large number of acquisition cameras, typically cited as 12 CCD cameras in the literature [S1, unofficial].
- **Threshold:** A threshold value is required for particle extraction from the IOS. The exact optimal value is not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **High Noise:** The IOS background has a high noise rate compared to standard Tomo-PIV images, requiring careful thresholding to avoid false positives [S1, unofficial].
- **Calibration Accuracy:** The method relies heavily on the 2D-3D correspondence function (Vaish et al.); errors in calibration will directly propagate to 3D position errors [S1, unofficial].

## Operating characteristics
- **Accuracy:** SAPIV achieves reconstruction quality comparable to MART (Multiplicative Algebraic Reconstruction Technique) but with significantly fewer cameras. Specifically, a 12-camera SAPIV setup matches the quality of a 4-camera MART setup [S1, unofficial].
- **Complexity:** The computational complexity is dominated by the synthetic aperture generation and the calibration mapping steps [S1, unofficial].
- **Memory:** Requires storage for the IOS image stack and the 3D voxel grid [S1, unofficial].
- **When to use:** Suitable for particle volume reconstruction where high resolution is needed but the number of available cameras is limited compared to traditional tomographic requirements [S1, unofficial].
- **When not to use:** If the IOS generation algorithm is unavailable or if the high noise in the IOS background cannot be managed by thresholding [S1, unofficial].

## Background
SAPIV was proposed by Belden et al. in 2010 [S1, unofficial]. It is inspired by synthetic aperture processing techniques used in interferometry to improve radar image resolution, specifically drawing from the work of Isaksen et al. (2000) and Wilburn et al. (2005) [S1, unofficial]. The method was developed to enhance the resolution and accuracy of particle image velocimetry (PIV) volume reconstructions [S1, unofficial].

## Sources
[S1] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
