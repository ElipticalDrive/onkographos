# Binary and Soft Classification
## Overview
Binary and Soft Classification covers methods that map input data values to optical properties using either discrete thresholds or continuous functions [931-binary-classification.md][S1, unofficial]. It distinguishes between methods that produce sharp, aliased boundaries (Binary) and those that produce smooth, anti-aliased transitions (Soft) [S1, unofficial]. Soft classification is chosen to reduce high-frequency artifacts [S1, unofficial].

## Shared principles
All methods in this family share the core mechanism of evaluating a classification function $C(\mathbf{x})$ for each sample point $\mathbf{x}$ in the volume to produce optical properties [G].

**Input Domain:**
The input to the classification function is typically a scalar value $v = f(\mathbf{x})$ representing the voxel intensity or density at position $\mathbf{x}$ [S1, unofficial][S2, S3, S4]. Advanced methods extend this domain to include derived features such as gradient magnitude $\|\nabla f(\mathbf{x})\|$ [881-piecewise-linear-classification.md].

**Output Range:**
The output is a set of optical properties, most commonly:
*   **Opacity ($\alpha$):** A value in $[0, 1]$ representing the probability of absorption or the inverse of transparency. $\alpha=0$ is fully transparent; $\alpha=1$ is fully opaque [S5, unofficial].
*   **Color ($C$):** A vector $(r, g, b)$ representing the emitted or reflected light color [G].
*   **Weight:** In some emission-only models, a weight $w$ is assigned to modulate the contribution of samples during accumulation [G].

**Classification Types:**
1.  **Binary Classification:** Uses hard thresholds to include or exclude data [931-binary-classification.md]. Values below a threshold are assigned $\alpha=0$, and values above are assigned $\alpha=1$ (or a constant high value) [931-binary-classification.md].
2.  **Soft Classification:** Uses smooth transitions to assign intermediate opacity values [S1, unofficial].

**Evaluation Order:**
The timing of classification relative to sampling interpolation defines two main approaches [931-binary-classification.md]:
*   **Pre-classification:** The transfer function is applied to scalar values at the grid points (voxels) before sampling. Colors and opacities are interpolated during ray casting. Pre-classification produces blurred images when the image resolution is higher than the volume resolution, but prevents color bleeding if color interpolation is done with opacity-weighted colors [931-binary-classification.md].
*   **Post-classification:** Scalar values are interpolated from the volume texture during ray casting, and the transfer function is applied to these continuous sample values. Post-classification produces images with defined edges but is prone to aliasing because high-frequency details may be missed [931-binary-classification.md].

## Subtopics

### [Piecewise-Linear Classification](881-piecewise-linear-classification.md)
Piecewise-Linear Classification is a local classification technique that maps voxel intensity and derived features (such as gradient magnitude) to RGBA optical properties using piecewise-linear functions, commonly called ramps. It solves the problem of emphasizing specific data features by mapping scalar values to visual properties. It is a specific instance of [Binary and Soft Classification](6229-binary-and-soft-classification.md) that relies on linear interpolation between user-defined keypoints.

### [Binary Classification](931-binary-classification.md)
Binary classification is a volume rendering method that reduces memory consumption and accelerates rendering by categorizing input volume voxels into two distinct groups: "0-voxels" (excluded) and "1-voxels" (included) based on a threshold. It functions as a hard decision process, creating sharp transitions in the output opacity and color, which distinguishes it from soft classification methods that use smooth transitions. By producing a binary mask of the object of interest, the method effectively discards background data to enable real-time performance on large datasets.

### [Multiple Material Classification](6343-multiple-material-classification.md)
Multiple Material Classification extends single-material classification techniques to segment and render more than one distinct material class within a volume simultaneously. It solves the problem of visualizing complex scenes where different structures require different opacity levels or where materials have overlapping intensity ranges, by employing multiple independent classifiers. Unlike [Binary Classification](931-binary-classification.md) which isolates a single target, this method allows users to specify multiple classes with distinct visual properties, such as high opacity for a region of interest and low opacity for context.

### [Bit-wise Classification Loss](19960-bit-wise-classification-loss.md)
Bit-wise Classification Loss is a training objective for neural volume rendering that treats color prediction as a multi-label binary classification problem rather than a regression task. It decomposes continuous color values into 8-bit binary vectors and computes a weighted Binary Cross Entropy (BCE) for each bit position, prioritizing higher-order bits. This approach addresses the limitations of standard regression losses (like MSE) in neural fields, which can suffer from optimization pitfalls and lack the structural awareness of discrete bit relationships.

### Non-Binary Classifier
- **Definition:** A CRIO process that smoothly transitions from 'no' to 'yes' with varying degrees of acceptance, generating soft edges [S1, unofficial].
- **Step:** Apply smooth transitions between regions of interest and no interest, avoiding sharp corners in the classifier function [S1, unofficial].
- **Comparison:** Unlike binary classifiers, it introduces significantly fewer high frequencies, reducing aliasing artifacts [S1, unofficial].

### Classification Probability (2D TF)
- **Definition:** A method to separate tissues with overlapping intensity ranges by using a second TF dimension derived from local histogram analysis. This dimension represents the probability or likelihood that a voxel belongs to a specific tissue class, enabling 2D Transfer Function design [S2].
- **Step:** Derive neighborhood characteristics (local histogram properties) for each voxel to perform fuzzy classification of tissues in overlapping intensity ranges [S2]. Construct the second TF dimension as a linear interpolation of tissue-specific trapezoids [S2].

### Soft Selection for Editing
- **Definition:** A selection method for editing regions based on a threshold applied to the semantic scores of a specific category [S3].
- **Step:** Identify the column $l$ in the score matrix corresponding to the query label $l$ (or subset of labels). Apply binary thresholding: for any Gaussian $i$, if score $s_{il} \geq th$, set position $i$ to 1 (selected); otherwise set to 0 [S3].

### Class Decision Transfer Function
- **Definition:** A transfer function method where a single material is selected for each sample point based on the maximum first derivative of its probability volume along the ray [S4].
- **Step:** Step 1: Cast a ray into the volume and calculate the first derivative along the ray for each material probability volume [S4]. Step 2: Identify the $k$-th material probability volume that gives the maximum first derivative [S4]. Step 3: Select this $k$-th material as the class decision for the current sample position and assign its color and opacity for the final composition process [S4].
- **Comparison:** Unlike Composed Color and Opacity, this method produces discrete results because the decision is a 0-1 procedure, but it better discriminates different materials with less color confusion [S4].

### Composed Color and Opacity Transfer Function
- **Definition:** A transfer function method where color and opacity for a sample point are derived directly from material probabilities by multiplying the assigned material color/opacity by the probability of each material [S4].
- **Comparison:** Unlike Class Decision, this method produces continuous results because boundaries are composed of two materials, but may have more color confusion [S4].

### Channel-wise Classification Loss
- **Definition:** A classification loss that decodes predicted probabilities back to a continuous value and computes BCE against the ground truth continuous color value [S5, unofficial].
- **Comparison:** Channel-wise loss is simpler to implement than bit-wise loss and is used as the default in NFC [S5, unofficial].

## Background
Binary classification was noted to introduce high frequencies in the output spectrum leading to rendering artifacts [S1, unofficial]. The concept of non-binary (soft) classification was introduced to mitigate these artifacts by avoiding sharp transitions [S1, unofficial]. The use of local histograms to create a second dimension for transfer functions (2D TF) was proposed to handle overlapping intensity ranges in medical imaging, allowing for fuzzy classification [S2]. More recently, classification concepts have been adapted for neural volume rendering, where color prediction is treated as a classification problem using bit-wise or channel-wise losses to improve structural fidelity [S5, unofficial].

## Sources
[S1] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S2] Extending and Simplifying Transfer Function Design in Medical Volume Rendering Using Local Histograms, https://doi.org/10.2312/vissym/eurovis05/263-270, fetched 2026-10-26
[S3] Feature 3DGS: Supercharging 3D Gaussian Splatting to Enable Distilled Feature Fields, https://doi.org/10.1109/cvpr52733.2024.02048, fetched 2026-10-26
[S4] A Multi-Volume Visualization Framework for Spatial Aligned Volumes after 3D/3D Image Registration, https://doi.org/10.1109/ICISE.2009.77, fetched 2026-10-26
[S5] Neural Field Classifiers via Target Encoding and Classification Loss, https://doi.org/10.48550/arxiv.2403.01058, fetched 2026-10-26 (unofficial)
