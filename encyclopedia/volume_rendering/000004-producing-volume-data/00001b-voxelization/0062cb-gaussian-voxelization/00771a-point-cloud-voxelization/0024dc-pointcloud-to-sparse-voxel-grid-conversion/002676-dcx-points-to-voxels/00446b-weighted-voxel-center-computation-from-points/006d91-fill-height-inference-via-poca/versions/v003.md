# Fill-Height Inference via PoCA

Also called: TomOpt fill-level estimation, Weighted PoCA Height Prediction, Weighted PoCA z-position inference, zpred calculation

## Overview
Fill-Height Inference via PoCA is a regression method that predicts the fill-level of a furnace by computing a weighted average of the z-positions of Points of Closest Approach (PoCAs) from muon trajectories [S1]. It differs from voxel-based density reconstruction methods by directly estimating the fill-height indicator without computing X0 (radiation length) predictions for voxels, making it computationally more efficient [S1]. The method sets itself apart by incorporating transverse (xy) weighting to mitigate bias from PoCAs located in furnace walls, leveraging the monotonic relationship between the mean PoCA z-position and the fill-height [S1].

## How it works
**Inputs:**
*   A set of muon trajectories, each associated with a PoCA point $p$ [S1].
*   For each PoCA $p$: $z_p$ (z-position), $\epsilon_p$ (trajectory efficiency), $\Delta z_p$ (z-position uncertainty), $\sigma_{x,p}$ and $\sigma_{y,p}$ (xy uncertainties), and $(x_p, y_p)$ (xy position) [S1].
*   A voxel grid covering the furnace transverse area [S1].
*   Furnace geometry parameters defining the center and walls for the xy weighting function [S1].

**Outputs:**
*   $z_{pred}$: The predicted z-position, which serves as the fill-height indicator [S1].

**Data Structures:**
*   List of PoCA records, each containing fields `z`, `epsilon`, `dz` (uncertainty), `sigma_x`, `sigma_y`, `x`, `y` [G].
*   Voxel grid structure covering the furnace transverse area [G].

**Steps:**
1.  **Compute Base Weight:** For each PoCA $p$, calculate the base weight component based on trajectory efficiency and z-position uncertainty [S1].
2.  **Define Transverse Distributions:** For each PoCA $p$, define a 2D Gaussian distribution in the xy-plane centered at $(x_p, y_p)$ with standard deviations $\sigma_{x,p}$ and $\sigma_{y,p}$ [S1].
3.  **Integrate over Voxels:** For each PoCA $p$, integrate the 2D Gaussian over each voxel $v$ in the transverse area of the furnace [S1]. In implementation, this integral over rectangular voxels is computed using the error function (erf) [G].
4.  **Apply Transverse Weighting Function:** Define a double-sigmoid-based function $W_{xy}(x, y)$ that ascribes a weight to each voxel position [S1]. This function smoothly decreases to zero at the furnace walls and maximizes to one at the center [S1].
5.  **Calculate xy Weight for Each PoCA:** For each PoCA $p$, calculate its transverse weight $w_{xy,p}$ as the sum of the weighted voxel integrals [S1].
6.  **Compute Total Weight for Each PoCA:** Combine the base weight and the transverse weight multiplicatively [S1].
7.  **Calculate Predicted z-position:** Compute the weighted average of all PoCA z-positions [S1].

**Formulas:**
*   $w_{base,p} = \frac{\epsilon_p}{(\Delta z_p)^2}$, where $w_{base,p}$ is the base weight for PoCA $p$, $\epsilon_p$ is the trajectory efficiency, and $\Delta z_p$ is the z-position uncertainty [S1].
*   $G_p(x, y) = \frac{1}{2\pi \sigma_{x,p} \sigma_{y,p}} \exp\left( -\frac{(x-x_p)^2}{2\sigma_{x,p}^2} - \frac{(y-y_p)^2}{2\sigma_{y,p}^2} \right)$, where $G_p(x, y)$ is the 2D Gaussian distribution for PoCA $p$, $(x_p, y_p)$ is its xy position, and $\sigma_{x,p}, \sigma_{y,p}$ are the xy uncertainties [S1].
*   $I_{p,v} = \iint_{V_v} G_p(x, y) \, dx \, dy$, where $I_{p,v}$ is the integral over voxel $v$ and $V_v$ is the voxel's transverse area [S1].
*   $w_{xy,p} = \sum_{v} I_{p,v} \cdot W_{xy}(x_v, y_v)$, where $w_{xy,p}$ is the transverse weight for PoCA $p$, and $(x_v, y_v)$ is the center of voxel $v$ [S1].
*   $w_p = \frac{\epsilon_p}{(\Delta z_p)^2} w_{xy,p}$, where $w_p$ is the total weight for PoCA $p$ [S1].
*   $z_{pred} = \frac{\sum_p w_p z_p}{\sum_p w_p}$, where $z_{pred}$ is the predicted height, $w_p$ is the weight for PoCA point $p$, and $z_p$ is the z-position of PoCA point $p$ [S1].

**Parameters:**
*   $\epsilon_p$: Trajectory efficiency. Not given in the sources.
*   $\Delta z_p$: Z-position uncertainty. Not given in the sources.
*   $\sigma_{x,p}, \sigma_{y,p}$: XY position uncertainties. Not given in the sources.
*   Double-sigmoid parameters: Tuned to furnace geometry [S1].

**Edge Cases and Pitfalls:**
*   **Wall Bias:** PoCAs located in furnace walls can bias the prediction and reduce precision. The xy weighting function mitigates this by reducing weights near walls [S1].
*   **Fill-Height vs. Center of Mass:** The mean of PoCA z-positions corresponds to the center of the fill material, not the fill-height itself. A linear transformation is required to convert $z_{pred}$ to fill-height [S1].
*   **Inherent Bias:** The PoCA method is inherently biased by ascribing entire muon scattering to a single point. This bias is detector-configuration-dependent [S1].
*   **Monotonicity:** The method relies on the monotonic relationship between mean PoCA z-position and fill-height. If this relationship is not monotonic, the prediction may be inaccurate [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The source does not provide specific performance metrics (e.g., MSE, runtime) for this method on a specific hardware or resolution. It notes that it is "more computationally efficient" than computing X0 predictions for voxels [S1].
*   **Strengths:** Computationally efficient; does not require voxel-based X0 reconstruction; mitigates wall bias via xy weighting; leverages monotonic relationship for robust regression [S1].
*   **Limitations:** Requires linear transformation to map to fill-height; inherently biased by PoCA approximation; bias is detector-dependent; requires accurate knowledge of furnace geometry for xy weighting [S1].
*   **When to Use:** When computational efficiency is critical and the goal is to estimate fill-height rather than full 3D density reconstruction. Suitable for detector optimization pipelines where gradients are needed [S1].
*   **When Not to Use:** When full 3D density information is required; when the monotonic relationship between mean PoCA z-position and fill-height is not valid for the specific material distribution [S1].

## Background
*   **Origin:** Developed in the context of muon tomography for monitoring industrial furnaces, specifically for the "TomOpt" project [S1].
*   **History:** The method was designed to fit into an end-to-end optimisation pipeline that outputs fill-height predictions and receives optimisation loss gradients [S1]. It was selected because the mean PoCA z-position exhibits a monotonic relationship with fill-height, enabling efficient regression without full voxel reconstruction [S1].
*   **Usage:** Used for predicting furnace fill-heights in industrial settings, particularly in steel or similar metallurgical furnaces, using muon scattering data [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
