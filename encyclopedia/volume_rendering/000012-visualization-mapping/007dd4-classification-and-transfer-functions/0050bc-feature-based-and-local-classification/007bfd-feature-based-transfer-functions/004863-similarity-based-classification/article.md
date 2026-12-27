# Similarity-based Classification


## Overview
Similarity-based classification methods determine the optical properties of volume rendering samples by measuring the similarity between local feature vectors and reference sets or exemplars, rather than relying solely on absolute scalar values [S1, unofficial]. This approach solves the problem of classifying complex, high-dimensional, or semantically rich data where intensity alone is insufficient to distinguish materials or features [S1, unofficial]. It sets itself apart from global histogram-based or intensity-threshold methods by focusing on the relational structure or geometric alignment of feature vectors, allowing for robust segmentation of regions with similar functional or structural characteristics even if their absolute values differ [S1, unofficial].

## Shared principles
All methods in this family share the core mechanism of evaluating a classification function $C(\mathbf{x})$ for each sample point $\mathbf{x}$ in the volume to produce optical properties [G]. The function $C$ maps a feature vector $\mathbf{f}(\mathbf{x})$—derived from the raw data $V(\mathbf{x})$ and its neighborhood—to color and opacity [G]. The feature vector may include scalar values, gradients, color components, or statistical measures [S1, unofficial][S2, unofficial].

## Subtopics

### [Range-Space Segmentation](13745-range-space-segmentation.md)
Range-Space Segmentation is a technique for visualizing and analyzing function field data by projecting multidimensional functions defined at spatial points into scalar fields based on their distance to a set of exemplar functions. It solves the problem of interpreting high-dimensional spectral or temporal data by creating a segmentation that combines a distance field and an integer-valued classification field, allowing for direct volume rendering or surface extraction. Unlike Multidimensional Scaling (MDS), which loses spatial layout, this method preserves the original spatial structure of the data while segmenting it based on functional similarity.

### [Cosine Similarity](14953-cosine-similarity.md)
Cosine similarity measures the angular agreement between two vectors by computing the inner product of their L2-normalized forms, effectively factoring out magnitude variations to focus on directional information in latent representations. In volume rendering classification, it maps feature vectors derived from raw data to optical properties by comparing local feature signatures against reference annotations or target codes, providing a scale-invariant comparison that is robust to activation statistics and training dynamics. It is distinguished from correlation-based siblings like [Spearman Correlation](14961-spearman-correlation.md) by ignoring individual feature dimension agreement in favor of global vector orientation.

### [Spearman Correlation](14961-spearman-correlation.md)
Spearman correlation is a rank-based similarity metric that captures monotonic (possibly non-linear) agreement between feature dimensions by computing the Pearson correlation on the ranks of the entries. Unlike Pearson correlation, which measures linear co-variation, Spearman is robust to non-linear but order-preserving distortions. It probes a stricter notion of equivalence than cosine similarity: a reconstruction can align in aggregate direction (high cosine) yet have poorly coordinated feature dimensions (low Spearman). The gap between Pearson ($\rho_P$) and Spearman ($\rho_S$) further indicates whether mismatch is driven by outlier dimensions (large gap) or systematic non-linear warp (small gap).

### [Representational Similarity Analysis (RSA)](14970-representational-similarity-analysis-rsa.md)
Representational Similarity Analysis (RSA) evaluates the global relational structure (manifold geometry) induced over a set of views, complementing pointwise similarity measures by assessing whether a reconstructed latent space captures the same representational organization as a ground-truth space. It is chosen when the preservation of pairwise relationships between data points is more critical than the alignment of individual feature vectors.

### [CNN-based Image Retrieval](15632-cnn-based-image-retrieval.md)
A method to measure image similarity distances between a user's Target Image Query (TIQ) and database images using high-level features extracted by a Convolutional Neural Network (CNN). It extracts regional spatial semantics (shapes, textures, and spatial relationships) from co-planar images along a ray to differentiate Segments of Interest (SOIs) that have similar intensity values but distinct visual structures. It sets itself apart from intensity-profile-based retrieval by leveraging deep learning features rather than raw pixel or gradient statistics.

### Discrete Classification via Voxel Similarity
#### definition
- A discrete voxel classification technique for multidimensional signatures [S1, unofficial]. Users perform merge or bipartition operations on existing classes and define visual properties for each class [S1, unofficial]. Preprocessing establishes an initial classification based on voxel similarity criteria, which are also respected during rapid bipartition operations [S1, unofficial].
#### step
- 1. Preprocessing: Automatically establish initial classification respecting voxel similarity criteria [S1, unofficial].
- 2. User performs merge or bipartition operations on classes [S1, unofficial].
- 3. User defines visual properties for each class [S1, unofficial].
- 4. Bipartition operations are executed rapidly, respecting similarity criteria [S1, unofficial].

### S4
#### definition
- A self-supervised approach to spatiotemporal similarity learning using a Siamese neural network trained on a binary pretext task to predict spatial-temporal proximity, eliminating the need for labeled data [S2, unofficial].
#### step
- 1. Train a Siamese neural network on a binary pretext task: predict if two spatiotemporal patches originate from nearby locations in space and time [S2, unofficial].
- 2. Use the resulting latent space for similarity queries [S2, unofficial].
- 3. Users supply example patches as a query; S4 ranks the rest of the ensemble by learned similarity [S2, unofficial].

### Trajectory Arrows Clustering
#### definition
- A clustering algorithm to select a representative subset of particle trajectories to display as arrows, based on similarity of pathlines over three time steps [S3, unofficial].
#### step
- Select any pathline not already in a cluster to serve as the reference pathline [S3, unofficial].
- Examine all other pathlines not already in a cluster as candidates [S3, unofficial].
- If the similarity score between the reference pathline and the candidate pathline is less than a preset threshold, add the candidate to the cluster [S3, unofficial].
- After examining all candidates, output the reference pathline as the trajectory arrow for that cluster [S3, unofficial].
- Choose the next pathline not in a cluster and repeat the process [S3, unofficial].
- Filter out pathlines shorter than a preset threshold [S3, unofficial].
- Discard clusters that do not have a preset minimum number of pathlines [S3, unofficial].
#### formula
- Similarity Metric: The sum of squared distances between particle positions at each time step in the three-time-step window [S3, unofficial].
#### parameter
- Time Window: The number of time steps considered for trajectory similarity. Default: 3 [S3, unofficial].
- Similarity Threshold: Determines cluster size. It is determined separately for each dataset based on distances between particles and can be changed interactively [S3, unofficial].

### Pearson Correlation
#### definition
- A linear correlation coefficient across feature dimensions of latent vectors, probing per-dimension structure agreement [S4, unofficial]. A metric to probe stricter equivalence than cosine similarity by measuring linear agreement between feature dimensions of rendered and target latent vectors. It detects poorly coordinated feature dimensions that high cosine similarity might miss [S4, unofficial].
#### formula
- $\rho_P = \frac{\sum_k (z_{render,k} - \bar{z}_{render})(z_{target,k} - \bar{z}_{target})}{\sqrt{\sum_k (z_{render,k} - \bar{z}_{render})^2} \sqrt{\sum_k (z_{target,k} - \bar{z}_{target})^2}}$ where $z_{render,k}$ and $z_{target,k}$ are the $k$-th feature dimensions of the rendered and target latent vectors, and $\bar{z}$ denotes their mean [S4, unofficial].
#### parameter
- $z_{render}, z_{target}$: Latent vectors in $\mathbb{R}^d$ [S4, unofficial].
#### comparison
- Unlike cosine similarity which measures aggregate direction, Pearson correlation measures the coordination of individual feature dimensions. A gap between Pearson ($\rho_P$) and Spearman ($\rho_S$) indicates if mismatch is driven by outlier dimensions (large gap) or systematic non-linear warp (small gap) [S4, unofficial].

### CLIP-based Open-Vocabulary Querying
#### definition
- A method to identify target objects in a scene by computing cosine similarity between a user query embedding and pre-computed object embeddings [S5].
#### step
- Generate a CLIP embedding $E_{query}$ for the user's natural language query [S5].
- Identify objects corresponding to the highest similarity scores as the target of the user's query [S5].
#### formula
- $S(E_{query}, E_{object_i}) = \frac{E_{query} \cdot E_{object_i}}{\|E_{query}\| \cdot \|E_{object_i}\|}$, where $S$ is the cosine similarity, $E_{query}$ is the query embedding, and $E_{object_i}$ is the embedding of the i-th object [S5].

### DVRI Wheel Positioning via Similarity Weighting
#### definition
- A method to automatically position a new DVRI in a radial DVRI wheel based on its similarity to N primary DVRIs already positioned on the wheel boundary [S6].
#### step
- Users manually choose and position primary DVRIs on the boundary of the DVRI wheel [S6].
- Compute similarity values $S_1...S_N$ between the new DVRI and each of the N primary DVRIs [S6].
- Compute the final position $P$ using the weighted average formula based on similarities and primary positions [S6].
#### formula
- $P = \frac{\sum_{k=1}^N S_k \times P_k}{\sum_{k=1}^N S_k}$, where $P$ is the final position of the DVRI in the wheel, $N$ is the number of primary DVRIs, $P_k$ is the position of primary DVRI $k$, and $S_k$ is the similarity value between the DVRI and primary DVRI $k$ [S6].

## Background
The concept of similarity-based classification in volume rendering emerged to handle multivariate or high-dimensional data where scalar values are insufficient [S1, unofficial]. Early work by Tzeng and Ma introduced discrete voxel classification based on multidimensional signatures, allowing users to merge or bipartition classes based on voxel similarity criteria [S1, unofficial]. Later developments integrated deep learning features, such as CNN-based image retrieval using AlexNet to extract high-level semantic features from co-planar images for structure-based retrieval [S1, unofficial]. Self-supervised approaches like S4 extended this by learning spatiotemporal similarity from unlabeled data using Siamese networks to predict spatial-temporal proximity [S2, unofficial]. In neural rendering and latent space analysis, similarity metrics like Cosine Similarity, Pearson Correlation, and Spearman Correlation evaluate reconstructed volumes and latent representations [S4, unofficial]. RSA evaluates the global relational structure of latent spaces, complementing pointwise measures [S4, unofficial]. Natural language interaction methods employ CLIP embeddings to enable open-vocabulary querying via cosine similarity [S5]. Interactive visualization tools like DVRI wheels use similarity weighting to organize transfer functions intuitively [S6].

## Sources
[S1] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S3] Illustrative Rendering of Particle Systems, https://doi.org/10.2312/pe.vmv.vmv13.177-185, fetched 2026-10-26 (unofficial)
[S4] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S5] NLI4VolVis: Natural Language Interaction for Volume Visualization via LLM Multi-Agents and Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3633888, fetched 2026-10-26
[S6] Palette-Style Volume Visualization, https://doi.org/10.2312/vg/vg07/033-040, fetched 2026-10-26
