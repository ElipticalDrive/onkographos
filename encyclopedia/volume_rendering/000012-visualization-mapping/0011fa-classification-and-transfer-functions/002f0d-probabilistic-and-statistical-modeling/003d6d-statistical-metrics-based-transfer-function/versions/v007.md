# Statistical Metrics-based Transfer Function

Also called: Joint Information TF, Statistical TF (Neighborhood)

## Overview
Statistical Metrics-based Transfer Function is a classification method that maps volume voxels into a feature space defined by local statistical properties, such as mean and variance, rather than raw scalar values [S2, unofficial]. It addresses feature separation by integrating statistical information into the transfer function design process, making the selection of features of interest more intuitive [S1, unofficial]. It differs from siblings like [Clustering-Based Gray-Gradient Transfer Function](5458-clustering-based-gray-gradient-transfer-function.md), [Support Vector Machine (SVM) Classification](6287-support-vector-machine-svm-classification.md), and [Gaussian Mixture Models](15189-gaussian-mixture-models.md) by explicitly using statistical moments as primary classification axes [S2, unofficial]. Builds on [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md).

## How it works
**Inputs and Outputs:**
- Input: A scalar volume dataset $V$.
- Input: A neighborhood radius $r$ (or a mechanism to determine it) [S2, unofficial].
- Output: A transfer function $T$ mapping statistical metrics to optical properties (opacity $\alpha$, color $c$) [G].

**Data Structures:**
- Pre-computed statistical volumes:
  - $M(x, y, z)$: Local mean value at voxel $(x, y, z)$.
  - $S(x, y, z)$: Local standard deviation (or variance) at voxel $(x, y, z)$.
  - [G] These are typically stored as floating-point volumes of the same dimensions as $V$.

**Steps:**
1. **Neighborhood Definition:** For each voxel at position $\mathbf{p}$, define a neighborhood $\mathcal{N}(\mathbf{p})$ of a certain radius $r$ [S2, unofficial]. The neighborhood can be dynamically changing based on local data characteristics [S2, unofficial].
2. **Statistical Aggregation:** Compute the local mean $\mu$ and standard deviation $\sigma$ for all voxels in $\mathcal{N}(\mathbf{p})$ [S2, unofficial]:
   $$ \mu(\mathbf{p}) = \frac{1}{|\mathcal{N}(\mathbf{p})|} \sum_{v \in \mathcal{N}(\mathbf{p})} V(v) $$
   $$ \sigma(\mathbf{p}) = \sqrt{\frac{1}{|\mathcal{N}(\mathbf{p})|} \sum_{v \in \mathcal{N}(\mathbf{p})} (V(v) - \mu(\mathbf{p}))^2} $$
   where $V(v)$ is the scalar value at voxel $v$, $\mathcal{N}(\mathbf{p})$ is the set of voxels in the neighborhood, and $|\mathcal{N}(\mathbf{p})|$ is the number of voxels in the neighborhood [G].
3. **Feature Space Mapping:** Map each voxel to a point $(\mu, \sigma)$ in the statistical transfer function domain [S2, unofficial]. Some approaches include the neighborhood radius $r$ as a third dimension if it varies dynamically [S2, unofficial].
4. **Transfer Function Design:** Define the transfer function $T(\mu, \sigma)$ (and optionally $T(\mu, \sigma, r)$) using user interfaces that allow selection of features based on the computed metrics [S2, unofficial].
5. **Classification:** Assign optical properties to each voxel based on its statistical coordinates via $T$ [G].

**Parameters:**
- Neighborhood radius $r$: Determines the scale of local features captured [G]. Can be fixed or adaptively selected [S2, unofficial].
- Typical values: Not given in the sources [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Noise Sensitivity:** The method suffers from poor performance for some types of noise present in the data, specifically when the noise distribution is very different from an assumed Gaussian white noise [S1, unofficial].
- **Memory Consumption:** Pre-computing statistical volumes requires significant memory, suffering from very high memory consumption in pre-processing steps that is triple that of the original data [S1, unofficial].
- **Boundary Conditions:** Voxels near volume boundaries have smaller neighborhoods, potentially skewing statistical metrics [G]. Standard practice is to clamp the neighborhood to the volume bounds or pad the volume, though specific handling is not detailed in the sources [G].

## Subtopics

### [Statistical Signatures](12205-statistical-signatures.md)
A variant that characterizes each voxel by the statistical properties of its local neighborhood to identify meaningful features like edges. It maps voxels into a space defined by metrics like mean and standard deviation, allowing users to select regions of interest via histograms.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Memory Complexity:** Requires approximately triple the memory of the original data due to pre-computing statistical volumes [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Strengths:** Makes the selection of features of interest more intuitive by integrating statistical information into the TF design process [S1, unofficial]. Effective for separating features with similar scalar values but different local neighborhoods [S2, unofficial].
- **Limitations:** High memory consumption in pre-processing steps [S1, unofficial]. Poor performance for noise types where the distribution is very different from assumed Gaussian white noise [S1, unofficial].
- **When to use:** When the goal is to classify fine structures or features that are indistinguishable by scalar value alone but have distinct local statistical properties [S2, unofficial].
- **When not to use:** When memory is constrained or the data contains significant non-Gaussian noise that would distort statistical metrics [S1, unofficial].

## Background
The method was described in references [21] and [22] [S1, unofficial]. It addresses feature separation by offering a semi-automatic selection of neighborhoods for extracting statistical properties [S1, unofficial]. Variants include work by Caban et al. [10] who compute local statistical metrics and use their linear combinations to classify fine structures, and Patel et al. [74] who use a dynamically changing neighborhood to compute mean and variance, allowing user selection based on mean, variance, and radius [S2, unofficial]. Haidacher et al. [38] extended this by selecting the radius semiautomatically via an adaptive sample selection technique [S2, unofficial].

## Sources
[S1] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S2] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
