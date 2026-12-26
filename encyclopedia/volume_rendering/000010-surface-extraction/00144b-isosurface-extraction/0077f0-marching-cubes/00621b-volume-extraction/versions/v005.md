# Volume Extraction

Also called: Marching Cubes Extraction

## Overview
Volume extraction isolates a 3D object or region from volumetric data by applying threshold criteria or spatial bounds [S2, S3]. It converts continuous data into discrete representations for downstream tasks such as volumetric calculation, facies classification, or molecular sampling [S2, S3]. In medical imaging, it extracts volumes from a converged density field via a percentile threshold sweep [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs:** A 3D scalar field (density, opacity, amplitude, or electron density map) and threshold or size parameters [S1, unofficial][S2, S3].
*   **Outputs:** A set of connected components (geobodies), a thresholded binary mask, or a defined cubic sub-volume grid [S1, unofficial][S2, S3].

### Data Structures
Exact layouts and bit packing are Not given in the sources. Standard implementations use:
*   **Scalar Field:** A 3D array $V$ of size $N_x \times N_y \times N_z$ storing voxel values [G].
*   **Binary Mask:** A 3D array $M$ of identical dimensions storing thresholded results [G].
*   **Connected Components:** A label map assigning a unique integer ID to each contiguous region of thresholded voxels [G].

### Steps
1.  **Query Data:** Retrieve the scalar field on the target grid (e.g., a 64³ grid) [S1, unofficial][S3].
2.  **Thresholding:** Generate mask $M$ by comparing $V$ against a threshold $T$ [S1, unofficial][S2].
3.  **Isolation/Filtering:** Remove small noise components, apply morphological operations if specified, and filter candidates by physical size [S1, unofficial].
4.  **Extraction:** Return the valid voxel set for geobodies, or extract a defined cubic sub-volume around a reference marker/atom [S2, S3].

### Formulas
*   Seismic/Geological: $M_{ijk} = 1$ if opacity $O_{ijk} \ge T_{opacity}$, else $0$ [S2].
*   Medical: $M_{ijk} = 1$ if density $D_{ijk} \ge P_{percentile}$, where $P$ is a percentile of the non-zero density distribution [S1, unofficial].
*   Extraction Size: Cube edge length is specified as $d$ (physical units) or $n$ (grid units) [S3].

### Parameters
*   **Threshold Value ($T$):** Seismic default is 20% opacity [S2]. Medical uses percentiles $p \in \{85, 88, 90, 91, \dots, 99\}$ of the non-zero density distribution [S1, unofficial].
*   **Voxel Spacing:** Critical for physical size calculations; example spacing is $[3.75, 1.875, 2.1875]$ mm [S1, unofficial].
*   **Extraction Size:** Edge length $d$ in physical units or $n$ in grid units [S3]. Boolean `useMarkerSize` defaults to false; if true, uses the central marker/atom diameter as edge length, or adds to $d$ if given [S3].

### Edge Cases and Pitfalls
*   **Boundary Proximity:** If a marker/atom is too close to the density map edge, a cube of the requested size cannot be obtained [S3].
*   **Threshold Sensitivity:** The threshold is adjustable via the 'Voxel connectivity opacity threshold value' parameter and significantly impacts the geobody; cells below the threshold are excluded [S2].
*   **Rounding Errors:** Using physical size $d$ may yield edges that differ slightly in grid dimensions due to rounding, whereas grid size $n$ ensures uniform cubes except at boundaries [S3].

## Subtopics

### Threshold-based Volume Extraction
A seismic interpretation method involving identification of features using visualization tools (box, surface, well probes) and seismic attributes, followed by isolation via an opacity threshold [S2]. The default threshold is 20%; cells below this are excluded [S2]. It conditions petrophysical property models and improves facies classification [S2].

### Volume Box Extraction
A molecular visualization method to extract a cubic sub-volume of data surrounding a specific marker or atom [S3]. The cube size is defined in physical units (`size d`) or grid units (`isize n`) [S3]. If `useMarkerSize` is true, the atom's diameter determines the size [S3].

## Operating characteristics
Time and memory complexity are Not given in the sources. Strengths include computational efficiency for initial data reduction and robust isolation of high-intensity regions [G]. Limitations include sensitivity to threshold selection and potential noise if the signal-to-noise ratio is low [G]. Use for volumetric analysis or data preparation; avoid when a direct smooth polygonal surface is required [G].

## Background
Volume extraction evolved with 3D graphical computation, shifting seismic interpretation from 2D to 3D volumetric analysis for better prospect assessment [S2]. In medical imaging, it supports lung nodule volumetry following density field regularization [S1, unofficial]. In structural biology, it extracts local environments around atoms for detailed analysis [S3].

## Sources
[S1] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
[S2] Visualization of Geological Features Using Seismic Volume ..., https://sbgf.org.br/mysbgf/eventos/expanded_abstracts/12th_CISBGf/SBGF_3216.pdf, fetched 2026-10-28
[S3] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
