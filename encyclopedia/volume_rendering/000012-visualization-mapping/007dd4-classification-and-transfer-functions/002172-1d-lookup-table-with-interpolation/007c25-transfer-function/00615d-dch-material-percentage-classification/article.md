# DCH Material Percentage Classification

Also called: DCH Classification, Probabilistic Classifier

## Overview
DCH Material Percentage Classification is a probabilistic method that estimates the percentage of each material within a voxel to derive color and opacity, assuming at most two materials meet per voxel [S1, unofficial][S2, unofficial]. Unlike Levoy Classification, which focuses on regions of change and surface strength, DCH derives explicit material percentage volumes from input data statistics or physics [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume $V$ where each voxel has an intensity value $I$, and pre-computed material statistics defining the probability distributions for each material class [S1, unofficial][S2, unofficial].
*   **Output:** For each voxel, a material percentage volume (scalar field) and derived color $\mathbf{C}$ and opacity $\alpha$ values [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Material Percentage Volume:** A 3D grid of the same dimensions as the input volume, where each voxel stores a scalar $p_i$ representing the percentage of material $i$ [S1, unofficial][S2, unofficial].
*   **Material Statistics:** A set of parameters defining $P_i(I)$, the probability that material $i$ produces intensity $I$, given through statistics or physics [S1, unofficial][S2, unofficial].

**Steps:**
1.  **Estimate Material Probabilities:** For a voxel with intensity $I$, calculate the likelihood that it belongs to material $i$ using the pre-defined probability distribution $P_i(I)$ [S1, unofficial][S2, unofficial].
2.  **Calculate Material Percentages:** Compute the percentage $p_i$ of material $i$ in the voxel based on the probabilities $P_i(I)$ [S1, unofficial][S2, unofficial].
3.  **Derive Color and Opacity:** Calculate the final color $\mathbf{C}_i$ and opacity $\alpha_i$ for each material $i$ using the percentage $p_i$ and the material's intrinsic color $(R_i, G_i, B_i)$ [S1, unofficial][S2, unofficial].

**Formulas:**
The probability that material $i$ has intensity value $I$ is denoted as $P_i(I)$ [S1, unofficial][S2, unofficial].
The percentage of material $i$ in the voxel is $p_i$ [S1, unofficial][S2, unofficial].
The color and opacity for material $i$ are calculated as:
$$ \mathbf{C}_i = (p_i R_i, p_i G_i, p_i B_i, p_i) $$
where $(R_i, G_i, B_i)$ are the intrinsic color components of material $i$, and the alpha component is equal to the percentage $p_i$ [S1, unofficial][S2, unofficial].

**Parameters:**
*   $p_i$: The percentage of material $i$ in the voxel [S2, unofficial].
*   $P_i(I)$: The probability that material $i$ has intensity value $I$, given through statistics or physics [S1, unofficial][S2, unofficial].
*   $(R_i, G_i, B_i)$: Intrinsic color of material $i$ [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Assumption Limitation:** The method assumes at most two materials per voxel [S1, unofficial][S2, unofficial].
*   **Pre-computation:** The material percentage volumes are pre-computed via segmentation or statistical analysis [S1, unofficial][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides a physically motivated separation of materials based on intensity statistics [S2, unofficial].
*   **Limitations:** Restricted to voxels containing at most two materials [S1, unofficial][S2, unofficial]. Relies heavily on the accuracy of the pre-computed probability distributions [S1, unofficial].

## Background
DCH Material Percentage Classification was introduced as a probabilistic classifier for direct volume rendering [S1, unofficial][S2, unofficial]. It contrasts with Levoy's classification method, which emphasizes regions of change and surface strength rather than explicit material percentages [S1, unofficial][S2, unofficial]. The method is part of the broader effort to map raw voxel values into presentable entities like color and opacity using probabilistic methods [S1, unofficial].

## Sources
[S1] PPT - Direct Volume Rendering (DVR): Ray-casting PowerPoint Presentation - ID:465503, https://slideserve.com/jariath/direct-volume-rendering-dvr-ray-casting, fetched 2026-10-24 (unofficial)
[S2] Direct volume rendering ray casting, https://slidetodoc.com/direct-volume-rendering-dvr-raycasting-jian-huang-this/, fetched 2026-10-29 (unofficial)
