# Similarity-based Classification


## Overview
Similarity-based classification methods map volume data to visual attributes by measuring the similarity between data features (vectors, functions, or spatial patterns) and reference exemplars or other data points, rather than relying solely on scalar intensity values [S1, S4, unofficial][S5]. This family solves the problem of distinguishing complex, multidimensional, or semantically rich structures (e.g., spectra, textures, trajectories) that share similar intensity profiles but differ in higher-order characteristics [S1, unofficial][S5]. Unlike intensity-based transfer functions, these methods leverage geometric, statistical, or learned distances in high-dimensional spaces to define classification boundaries and transfer function parameters [S1, S4, unofficial].

## Shared principles
All methods in this family operate on the principle of computing a similarity or distance metric $d(a, b)$ between a data feature $a$ (from the volume) and a reference feature $b$ (an exemplar, a database entry, or another data point) [S1, S4, unofficial][S5]. The core mechanism involves:
1.  **Feature Representation:** Representing volume data points (voxels, regions, or trajectories) as vectors, functions, or structured objects in a feature space $\mathbb{R}^d$ or a function space [S1, S4, unofficial][S5].
2.  **Metric Computation:** Calculating a scalar similarity score or distance value using a specific metric (e.g., Euclidean, Cosine, Correlation, or learned distance) [S1, S4, unofficial][S6].
3.  **Classification/Mapping:** Using the computed similarity to assign a label, color, opacity, or position in a visualization space (e.g., a DVRI wheel or a segmented region) [S1, unofficial][S5, S6].

Common metrics include:
*   **Euclidean Distance:** $\|a - b\|_2$, used for raw feature vectors and CNN embeddings [S1, unofficial][S5].
*   **Cosine Similarity:** $\frac{a \cdot b}{\|a\| \|b\|}$, used for direction-based comparison of latent vectors [S4, unofficial][S5].
*   **Correlation (Pearson/Spearman):** Measures linear or monotonic agreement between feature dimensions [S4, unofficial].
*   **Learned Similarity:** Distances derived from neural networks (e.g., Siamese networks, CLIP) [S2, unofficial][S5].

## Subtopics

### [Range-Space Segmentation](13745-range-space-segmentation.md)
Range-Space Segmentation projects high-dimensional function fields (where each voxel contains a function, e.g., a spectrum) into scalar distance fields based on the distance to a set of user-defined or data-derived exemplar functions. It solves the problem of visualizing function field data by preserving spatial structure while mapping functional similarity to visual attributes, unlike dimensionality reduction methods like MDS that lose spatial layout. It is chosen when data is inherently functional (multivariate per voxel) and the user wants to segment regions based on functional proximity to known exemplars.

### [Cosine Similarity](14953-cosine-similarity.md)
Cosine similarity measures the angular agreement between two vectors by factoring out their magnitudes, focusing exclusively on directional information. In volume rendering, it compares latent feature representations for classification, remaining invariant to scale and activation statistics. It is chosen when the magnitude of the feature vector is irrelevant or misleading, and only the direction (semantic content) matters, such as in high-dimensional semantic spaces.

### [Spearman Correlation](14961-spearman-correlation.md)
Spearman correlation is a rank-based similarity metric that captures monotonic (possibly non-linear) agreement between feature dimensions by computing the Pearson correlation on the ranks of the entries. Unlike Pearson correlation, it is robust to non-linear but order-preserving distortions. It probes a stricter notion of equivalence than cosine similarity: a reconstruction can align in aggregate direction (high cosine) yet have poorly coordinated feature dimensions (low Spearman). It is chosen when the relative ordering of features is more important than their absolute values or linear relationships.

### [Representational Similarity Analysis (RSA)](14970-representational-similarity-analysis-rsa.md)
Representational Similarity Analysis (RSA) evaluates the relational structure (geometry of the manifold) induced over an entire set of views, complementing pointwise similarity metrics. It assesses whether a reconstructed latent space captures the same representational organization as a ground-truth space by correlating their pairwise similarity structures. Unlike pointwise measures that compare individual codes, RSA compares the global geometry of the representational spaces. It is chosen for validating the structural fidelity of learned latent spaces in volume rendering or reconstruction tasks.

### [CNN-based Image Retrieval](15632-cnn-based-image-retrieval.md)
CNN-based Image Retrieval classifies volume data regions by matching high-level spatial semantics extracted from co-planar images against a knowledge database using deep learning features. It solves the problem of differentiating Segments of Interest (SOIs) that share similar intensity profiles but possess distinct visual textures or shapes, which intensity-based methods alone cannot distinguish. Unlike sibling methods that rely on statistical correlations or range-space segmentation, this approach leverages deep learning features (e.g., from AlexNet) to capture regional semantics.

### Discrete Classification via Voxel Similarity
*   **Definition:** A discrete voxel classification technique for multidimensional signatures where users perform merge or bipartition operations on existing classes and define visual properties for each class [S1, unofficial]. Preprocessing establishes an initial classification based on voxel similarity criteria, which are also respected during rapid bipartition operations [S1, unofficial].
*   **Steps:** 1. Preprocessing: Automatically establish initial classification respecting voxel similarity criteria [S1, unofficial]. 2. User performs merge or bipartition operations on classes [S1, unofficial]. 3. User defines visual properties for each class [S1, unofficial]. 4. Bipartition operations are executed rapidly, respecting similarity criteria [S1, unofficial].

### S4
*   **Definition:** A self-supervised approach to spatiotemporal similarity learning using a Siamese neural network trained on a binary pretext task to predict spatial-temporal proximity, eliminating the need for labeled data [S2, unofficial].
*   **Steps:** 1. Train a Siamese neural network on a binary pretext task: predict if two spatiotemporal patches originate from nearby locations in space and time [S2, unofficial]. 2. Use the resulting latent space for similarity queries [S2, unofficial]. 3. Users supply example patches as a query; S4 ranks the rest of the ensemble by learned similarity [S2, unofficial].

### Trajectory Arrows Clustering
*   **Definition:** A clustering algorithm to select a representative subset of particle trajectories to display as arrows, based on similarity of pathlines over three time steps [S3, unofficial].
*   **Steps:** 1. Select any pathline not already in a cluster to serve as the reference pathline [S3, unofficial]. 2. Examine all other pathlines not already in a cluster as candidates [S3, unofficial]. 3. If the similarity score between the reference pathline and the candidate pathline is less than a preset threshold, add the candidate to the cluster [S3, unofficial]. 4. After examining all candidates, output the reference pathline as the trajectory arrow for that cluster [S3, unofficial]. 5. Choose the next pathline not in a cluster and repeat the process [S3, unofficial]. 6. Filter out pathlines shorter than a preset threshold [S3, unofficial]. 7. Discard clusters that do not have a preset minimum number of pathlines [S3, unofficial].
*   **Formula:** Similarity Metric: The sum of squared distances between particle positions at each time step in the three-time-step window [S3, unofficial].
*   **Parameters:** Time Window: The number of time steps considered for trajectory similarity. Default: 3 [S3, unofficial]. Similarity Threshold: Determines cluster size. It is determined separately for each dataset based on distances between particles and can be changed interactively [S3, unofficial].

### Pearson Correlation
*   **Definition:** A linear correlation coefficient across feature dimensions of latent vectors, probing per-dimension structure agreement [S4, unofficial]. It probes stricter equivalence than cosine similarity by measuring linear agreement between feature dimensions of rendered and target latent vectors [S4, unofficial]. It detects poorly coordinated feature dimensions that high cosine similarity might miss [S4, unofficial].
*   **Formula:** $\rho_P = \frac{\sum_k (z_{render,k} - \bar{z}_{render})(z_{target,k} - \bar{z}_{target})}{\sqrt{\sum_k (z_{render,k} - \bar{z}_{render})^2} \sqrt{\sum_k (z_{target,k} - \bar{z}_{target})^2}}$ where $z_{render,k}$ and $z_{target,k}$ are the $k$-th feature dimensions of the rendered and target latent vectors, and $\bar{z}$ denotes their mean [S4, unofficial].
*   **Parameters:** $z_{render}, z_{target}$: Latent vectors in $\mathbb{R}^d$ [S4, unofficial].
*   **Comparison:** Unlike cosine similarity which measures aggregate direction, Pearson correlation measures the coordination of individual feature dimensions [S4, unofficial]. A gap between Pearson ($\rho_P$) and Spearman ($\rho_S$) indicates if mismatch is driven by outlier dimensions (large gap) or systematic non-linear warp (small gap) [S4, unofficial].

### CLIP-based Open-Vocabulary Querying
*   **Definition:** A method to identify target objects in a scene by computing cosine similarity between a user query embedding and pre-computed object embeddings [S5].
*   **Steps:** 1. Generate a CLIP embedding $E_{query}$ for the user's natural language query [S5]. 2. Identify objects corresponding to the highest similarity scores as the target of the user's query [S5].
*   **Formula:** $S(E_{query}, E_{object_i}) = \frac{E_{query} \cdot E_{object_i}}{\|E_{query}\| \cdot \|E_{object_i}\|}$, where $S$ is the cosine similarity, $E_{query}$ is the query embedding, and $E_{object_i}$ is the embedding of the $i$-th object [S5].

### DVRI Wheel Positioning via Similarity Weighting
*   **Definition:** A method to automatically position a new DVRI in a radial DVRI wheel based on its similarity to N primary DVRIs already positioned on the wheel boundary [S6].
*   **Steps:** 1. Users manually choose and position primary DVRIs on the boundary of the DVRI wheel [S6]. 2. Compute similarity values $S_1 \dots S_N$ between the new DVRI and each of the N primary DVRIs [S6]. 3. Compute the final position $P$ using the weighted average formula based on similarities and primary positions [S6].
*   **Formula:** $P = \frac{\sum_{k=1}^N S_k \times P_k}{\sum_{k=1}^N S_k}$, where $P$ is the final position of the DVRI in the wheel, $N$ is the number of primary DVRIs, $P_k$ is the position of primary DVRI $k$, and $S_k$ is the similarity value between the DVRI and primary DVRI $k$ [S6].

## Background
The concept of similarity-based classification in volume rendering evolved from the need to handle multidimensional data (e.g., spectra, vector fields) where scalar intensity is insufficient for classification [S1, unofficial]. Early work by Tzeng and Ma introduced discrete voxel classification for multidimensional signatures, using voxel similarity criteria for initial classification and user-driven bipartitioning [S1, unofficial]. The field expanded with the advent of deep learning, incorporating CNN-based retrieval for semantic classification [S5] and self-supervised learning (e.g., S4) for spatiotemporal similarity [S2, unofficial]. Representational Similarity Analysis (RSA), originally from neuroscience, was adapted to evaluate the structural fidelity of latent spaces in volume rendering [S4, unofficial]. These methods collectively address the limitations of traditional intensity-based transfer functions by leveraging higher-order statistical, geometric, and semantic similarities [S1, S4, unofficial][S5].

## Sources
[S1] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S3] Illustrative Rendering of Particle Systems, https://doi.org/10.2312/pe.vmv.vmv13.177-185, fetched 2026-10-26 (unofficial)
[S4] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S5] NLI4VolVis: Natural Language Interaction for Volume Visualization via LLM Multi-Agents and Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3633888, fetched 2026-10-26
[S6] Palette-Style Volume Visualization, https://doi.org/10.2312/vg/vg07/033-040, fetched 2026-10-26
