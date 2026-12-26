# NeRFBlendShape

Also called: NeRFBlendShape face model, NeRFBlendShape-based face NeRF model

## Overview
NeRFBlendShape is a 3D human face neural radiance field model that accelerates rendering by using a multilevel hash table to associate expression coefficients with sampled ray points [S1]. It addresses the long rendering duration typical of previous NeRF-based face parametric models by avoiding frequent MLP querying for static features, enabling face rendering in tens of milliseconds [S1].

## How it works
**Inputs:**
- Camera parameters $C$ [S1].
- Expression feature coefficients $e = \{e_1, e_2, \dots, e_M\} \in \mathbb{R}^M$, where $M$ is the total dimension of expression features [S1]. These coefficients encode facial parameters such as expressions, pose, and identity [S1].
- Sampled points along camera rays and their corresponding viewing direction unit vectors [S1].

**Outputs:**
- Volumetric density $\sigma$ and RGB color $c$ for each sampled point [S1].
- Final rendered image $\hat{I}$ via volumetric rendering [S1].

**Data Structures:**
- **Multilevel Hash Table:** Associates expression parameters and sampled ray points with a multilevel hash table to accelerate feature retrieval [S1]. The specific bit-packing or internal layout of the hash table is not given in the sources [S1].
- **MLP Network:** Takes hash table query results and the viewing direction as inputs to predict density and color [S1].

**Steps:**
1. **Feature Extraction:** Extract facial expressions and head poses into expression feature coefficients $e$ [S1].
2. **Ray Sampling:** Sample points along camera rays defined by origin $o$ and viewing direction $d$ [S1].
3. **Hash Table Association:** Associate the extracted expression parameters $e$ and the sampled ray points with a multilevel hash table [S1].
4. **Network Query:** Query the hash table using the sampled points and $e$, combine the query results with the viewing direction $d$, and pass them to an MLP network [S1].
5. **Density and Color Prediction:** The MLP outputs volumetric density $\sigma$ and RGB color $c$ for each sampled point [S1].
6. **Volumetric Rendering:** Accumulate the predicted $\sigma$ and $c$ along each ray using standard volumetric rendering to produce the final image $\hat{I}$ [S1].

**Formulas:**
The NeRFBlendShape face model is expressed as [S1]:
$$ \hat{R}_\beta(C, e) \rightarrow (\sigma, c) $$
where $\hat{R}$ represents the combined querying of the hash table and the MLP networks, $\beta$ represents the learnable weight parameters of the MLP network, $C$ denotes camera parameters, and $e = \{e_1, e_2, \dots, e_M\} \in \mathbb{R}^M$ denotes the expression feature coefficients [S1].

The final image is rendered by [S1]:
$$ \hat{I} = V(R_\beta(C, e)) $$
where $V(\cdot)$ represents volumetric rendering [S1].

**Parameters:**
- $M$: Total dimension of the expression features [S1].
- $\beta$: Learnable weight parameters of the MLP network [S1].

**Pitfalls:**
- Previous NeRF-based face parametric models require a sufficiently long time duration for rendering [S1]. NeRFBlendShape mitigates this by training expression features across different levels of the hash table together to avoid frequent querying [S1].

## Operating characteristics
- **Performance:** Achieves swift face rendering in tens of milliseconds [S1].
- **Benchmark Role:** Serves as a performance upper bound in semantic communication benchmarks where the features of all $N$ frames are accurately transmitted without rate limitations [S1].
- **Scaling and Memory:** The specific memory complexity or scaling behavior with respect to $M$ or hash table size is not given in the sources [S1].

## Background
NeRFBlendShape was proposed to address the issue of long rendering duration in NeRF-based face parametric models [S1]. It adopts a multilevel hash table to associate expression coefficients for accelerating rendering [S1]. It is used as a semantic knowledge base in the NeRF-SeCom framework for 3D human face transmission [S1].

## Sources
[S1] Semantic Communications for 3D Human Face Transmission with Neural Radiance Fields, https://doi.org/10.1109/ISWCS61526.2024.10639144, fetched 2026-10-27
