# IBRNet
Also called: Instant Neural Graphics Primitives with Image-Based Rendering Networks

## Overview
IBRNet is a feedforward method for novel view synthesis that generalizes to unseen scenes without per-scene optimization [S1]. It differs from standard NeRF and siblings like [NeRF-SDP](8554-nerf-sdp.md) by replacing iterative volume rendering optimization with a CNN-based feature extraction and a Ray Transformer that predicts density directly from multi-view features [S1]. It uses a feedforward model to learn a data prior, reducing the number of training iterations [S4, unofficial].

## How it works
The input consists of a target camera pose and $N$ source images from the training set with similar viewing directions [S1]. The output is the density $\sigma$ for query points along rays from the target camera [S1].

The feature volume is implicitly constructed via feature aggregation [S1]. No explicit 3D grid is stored, and features are projected from 2D image features [S1]. The Ray Transformer is a sequence model that processes concatenated features along a ray [S1].

1. View Selection: For a target view, the method selects $N$ source views from the training set with the most similar viewing directions [S1].
2. Feature Extraction: A CNN extracts feature maps from each of the $N$ source images [S1].
3. Query Point Projection: For a query point $x$ along a ray from the target camera, the method projects $x$ onto each source image $i$ using the known camera matrix $K_i$ to obtain pixel coordinates [S1].
4. Feature Sampling: The method samples the color $c_i$ and feature vector $f_i$ from the CNN features at the projected coordinates for each view $i$ [S1].
5. Feature Refinement and Weighting: Each feature $f_i$ is passed through an MLP to produce a refined multi-view aware feature $f'_i$ and a pooling weight $w_i$ [S1].
6. Feature Aggregation: The method computes the aggregated feature $F_{agg}$ for point $x$ by summing the refined features weighted by $w_i$:
   $$ F_{agg}(x) = \sum_{i=1}^{N} w_i f'_i $$
   This step is repeated for all query points along the ray [S1].
7. Ray Transformer Processing: The method concatenates the aggregated features $F_{agg}(x)$ for all query points along the ray into a sequence [S1]. This sequence is fed into a Ray Transformer [S1].
8. Density Prediction: The Ray Transformer outputs the density $\sigma$ for each query point [S1]. Color prediction details are not provided in the sources.

The exact value of $N$ is not given in the sources [S1]. The CNN backbone architecture is not given in the sources [S1]. The MLP dimensions are not given in the sources [S1].

View selection relies on choosing $N$ source views with the most similar viewing directions [S1]. Projection accuracy depends on camera calibration [S1]. IBRNet is limited by COLMAP for camera pose estimation [S3, unofficial].

## Subtopics

### NaN
A denoising method that incorporates inter-view and spatial awareness to enhance noise robustness, achieving state-of-the-art results in burst denoising under challenging conditions like large motion and high noise [S1]. It avoids per-scene training by building on IBRNet, which generalizes to unseen scenes with minimal input [S1].

## Operating characteristics
Feedforward inference reduces the number of iterations compared to per-scene NeRF optimization [S4, unofficial]. Memory usage depends on the number of source views $N$ and the CNN feature size, with no explicit 3D volume storage required [S1]. The method is widely used in benchmarks for view synthesis [S1]. Generalization to unseen scenes without per-scene optimization is a primary strength [S1]. Limitations include the requirement for a training dataset and performance dependence on camera pose estimation via COLMAP [S3, unofficial].

## Background
IBRNet was published in February 2021 as a NeRF-adjacent method for view synthesis [S1]. It was introduced to address the slow training speed of NeRF by using a feedforward model to learn a data prior [S4, unofficial]. It is widely used in benchmarks [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S3] Fast Training of Neural Lumigraph Representations using Meta Learning, https://doi.org/10.48550/arxiv.2106.14942, fetched 2026-10-26 (unofficial)
[S4] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
