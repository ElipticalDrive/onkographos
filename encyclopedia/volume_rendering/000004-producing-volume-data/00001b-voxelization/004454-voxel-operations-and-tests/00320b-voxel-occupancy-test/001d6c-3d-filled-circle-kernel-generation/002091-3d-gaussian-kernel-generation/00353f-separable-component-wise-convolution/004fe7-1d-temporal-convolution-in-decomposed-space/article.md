# 1D Temporal Convolution in Decomposed Space

Also called: Convolutional Filtering in Decomposed Space, Difference of Gaussian Filter along Time Dimension

## Overview
This method applies convolutional filtering operations directly within a decomposed tensor space, avoiding the computational cost of reconstructing the full-size dataset [S1, unofficial]. It specifically enables filtering along the time dimension without reconstructing multiple time steps, allowing for efficient detection of temporal changes [S1, unofficial]. It differs from its parent [Separable Component-Wise Convolution](7446-separable-component-wise-convolution.md) by focusing exclusively on the temporal axis within the decomposed representation [G], and from its sibling [Dr. TVAM Convolution](8425-dr-tvam-convolution.md) by utilizing a Difference of Gaussian kernel rather than other specific temporal smoothing strategies [G].

## How it works
**Inputs and Outputs:** The input consists of decomposed tensor components representing a 4D volume (3D space plus 1D time) [S1, unofficial]. The output consists of filtered tensor components that highlight temporal variations [S1, unofficial].

**Data Structures:** The method operates directly on the decomposed tensor factors without requiring full 3D grid reconstruction during the filtering step [S1, unofficial].

**Steps:**
1. Identify the temporal dimension within the decomposed tensor structure [G].
2. Construct a 1D Difference of Gaussian (DoG) kernel along the time axis [S1, unofficial].
3. Apply the convolution operation directly to the temporal factors of the decomposed tensors [S1, unofficial].
4. The result highlights areas of major changes over time [S1, unofficial].

**Formulas:** The exact mathematical formulation for the DoG kernel parameters is not provided in the sources, but the operation is defined as a 1D convolution along the time dimension [S1, unofficial].

**Parameters:** The kernel type is a 1D Difference of Gaussian [S1, unofficial]. Specific numerical dimensions or sigma values are not provided in the sources [S1, unofficial]. The filter computation takes less than 2ms for the datasets shown in the source [S1, unofficial].

**Edge Cases and Pitfalls:** Not given in the sources.

## Subtopics

### VolRec Spatio-Temporal Convolution
This variant applies a custom 3x3x3 convolution kernel to the full-resolution interlaced volume to produce the final output, weighting newer and closer voxels more heavily [S2]. It differs from the pure decomposed temporal method by operating on the reconstructed full-resolution volume and combining spatial and temporal weights [G]. Choose this when full-resolution spatio-temporal smoothing is required despite higher computational cost [S2]. The kernel applies spatial weights using a 3D Gaussian distribution to prioritize closer voxels, and assigns temporal weights to every voxel of each A-scan based on age to reduce relevance for older epochs [S2]. The temporal weight is calculated as $T_w(x, y, \text{epoch}) = ((y s_x + x) - 1 - (\text{epoch} \mod (s_x s_y))) \mod (s_x s_y)$, where $T_w$ is the temporal weight, $s_x$ and $s_y$ are strides, $x$ and $y$ are A-scan positions, and $\text{epoch}$ is the current epoch number [S2]. Larger kernel sizes did not achieve greater precision in less processing time compared to the 3x3x3 configuration [S2]. A key implementation pitfall is that time-based weights are dynamic and change in each epoch for each A-scan, causing synchronization issues [S2].

## Operating characteristics
The application of the 1D DoG filter leads to virtually no additional effort, computed in less than 2ms for the datasets shown [S1, unofficial]. The method operates in decomposed space, avoiding the memory overhead of full-volume reconstruction during filtering [S1, unofficial]. Strengths include high efficiency and the ability to perform interactive filtering without reconstructing multiple time steps [S1, unofficial]. Limitations include the lack of provided specific kernel sizes and precise mathematical parameters for the DoG filter in the sources [S1, unofficial]. It should be used when temporal filtering is needed on 4D volumetric data represented by tensor decompositions, and full reconstruction is too expensive [S1, unofficial].

## Background
This method originates from research on Tensor-Train-based 4D Time-Dependent Volume Rendering [S1, unofficial]. It leverages the linearity of tensor decompositions to enable efficient filtering operations that would otherwise require processing the full-size dataset [S1, unofficial].

## Sources
[S1] Tensor-Train-based 4D Time-Dependent Volume Rendering, https://repositorio.ie.edu/entities/publication/348991b8-1dff-4bea-acbc-433ce708313d/full, fetched 2026-10-29 (unofficial)
[S2] VolRec: 4D real-time volumetric reconstruction of OCT data, https://doi.org/10.1007/s11227-025-06969-6, fetched 2026-10-26
