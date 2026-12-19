# SMART-RECON

Also called: Synchronized multiartifact reduction with tomographic reconstruction

## Overview
SMART-RECON is an iterative reconstruction method for time-resolved computed tomography (CT) that eliminates limited-view artifacts and mitigates temporal-average artifacts by jointly reconstructing all image frames using a nuclear norm regularizer on a spatial-temporal image matrix [S1]. It differs from sibling methods like [SIRT](3101-sirt-simultaneous-iterative-reconstruction-technique.md) and [Filtered Backprojection](19895-filtered-backprojection-and-adjoint-methods.md) by exploiting the low-dimensional structure of the spatiotemporal data to recover high-fidelity images from ultranarrow angular subsectors (e.g., ~60°) that severely violate the Tuy data sufficiency condition [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Sinogram data acquired over a short angular span (e.g., 200°–240°) [S1]. Temporal windows defining the angular subsector width (typically ~60°) [S1]. Number of time frames $N$ to be reconstructed [S1].
*   **Outputs:** A set of $N$ reconstructed image vectors, assembled into a spatial-temporal image matrix [S1].

**Data Structures:**
*   **Spatial-Temporal Image Matrix:** A matrix formed by grouping all image frames, where each frame is an image vector reconstructed from data in a given temporal window [S1]. Exact dimensions, memory layout, and bit packing are not given in the sources [S1].

**Numbered Steps:**
1.  **Group Frames:** Group all image frames, where each frame is an image vector reconstructed from data in a given temporal window, into a single spatial-temporal image matrix [S1].
2.  **Regularization:** Apply the nuclear norm of the spatial-temporal image matrix as a regularizer during the iterative reconstruction process, rather than using spatial and/or temporal smoothing regularizers [S1].
3.  **Exploit Structure:** Exploit the low-dimensional structure of the spatial-temporal image matrix to mitigate limited-view artifacts when using data from an ultranarrow temporal window [S1].

**Formulas:**
*   Not given in the sources [S1].

**Parameters:**
*   **Angular Subsector Size:** Approximately 60 degrees [S1].
*   **Regularization Weight:** Not given in the sources [S1].
*   **Step Size:** Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Tuy Condition Violation:** The method is specifically designed for cases where the angular span is too narrow to satisfy the Tuy condition, which causes standard methods to produce limited-view artifacts [S1].
*   **Temporal Averaging:** Using narrow windows reduces temporal averaging but increases limited-view artifacts; SMART-RECON addresses this joint problem by jointly reconstructing frames [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1]. The method is iterative and involves nuclear norm regularization [S1].
*   **Memory Complexity:** Not given in the sources [S1]. Requires storing the spatial-temporal image matrix and projection data [S1].
*   **Performance:** In numerical simulations with a 240° short scan divided into four 60° subsectors, SMART-RECON achieved an average relative root mean square error (rRMSE) of 16% and Universal Quality Index (UQI) values of 0.96 and 0.95 for two local regions of interest [S1].
*   **Comparison:** For the same simulation data, PICCS reconstruction yielded an average rRMSE of 25% and UQIs of 0.78 and 0.81 [S1]. Filtered backprojection yielded an average rRMSE of 45% and UQIs of 0.71 and 0.79 [S1].
*   **Strengths:** Eliminates limited-view artifacts in ultranarrow temporal windows; maintains clear contrast differences between time frames [S1].
*   **Limitations:** Not quantified in the sources [S1]. The method is iterative and relies on nuclear norm regularization [S1].

## Background
SMART-RECON was introduced to address the trade-off in time-resolved CT between reducing temporal-average artifacts (requiring narrow temporal windows) and avoiding limited-view artifacts (requiring sufficient angular coverage) [S1]. The method was validated using both numerical simulations with 2D image slices and in vivo human subject data from contrast-enhanced cone beam CT exams [S1].

## Sources
[S1] Synchronized multiartifact reduction with tomographic reconstruction (SMART‐RECON): A statistical model based iterative image reconstruction method to eliminate limited‐view artifacts and to mitigate the temporal‐average artifacts in time‐resolved CT, https://doi.org/10.1118/1.4926430, fetched 2026-10-27
