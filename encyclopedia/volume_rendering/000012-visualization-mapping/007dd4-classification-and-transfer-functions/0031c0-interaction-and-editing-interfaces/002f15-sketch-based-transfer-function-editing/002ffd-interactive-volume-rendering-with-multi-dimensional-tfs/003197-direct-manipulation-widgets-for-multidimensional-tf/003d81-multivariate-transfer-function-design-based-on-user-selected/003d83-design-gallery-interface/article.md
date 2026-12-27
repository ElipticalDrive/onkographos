# Design Gallery Interface

Also called: Design Galleries, Design Galleries with Genetic Algorithms, Genetic algorithm-based transfer function selection

## Overview
The Design Gallery Interface is a visualization exploration method that presents users with a gallery of distinct, pre-rendered thumbnails generated from arbitrary transfer function settings, allowing them to select and refine features of interest [S2, unofficial][S4, unofficial]. It addresses the problem of intractable manual exploration in very large datasets where conventional means become difficult [S1, unofficial][S3, book]. It is distinguished from direct manipulation widgets by replacing continuous parameter adjustment with a discrete selection-and-refinement workflow driven by automated sampling and genetic algorithms [S3, book].

## How it works
The method operates in two phases: a preprocessing phase that generates a diverse set of visualizations, and an interaction phase where the user selects and refines a chosen visualization [S2, unofficial][S4, unofficial].

**Inputs and Outputs:**
*   **Input:** A volumetric dataset $V$ and a parametrizable transfer function model $\mathcal{M}$ [S4, unofficial]. The model defines a parameter space $\Theta$ (e.g., control points for opacity and color) [S4, unofficial].
*   **Output:** A gallery of rendered thumbnails $\{I_1, I_2, \dots, I_N\}$ and the ability to refine a selected transfer function $T_{sel} \in \mathcal{M}$ [S2, unofficial][S4, unofficial].

**Data Structures:**
*   **Parameter Vector:** Each transfer function is represented by a vector $\theta \in \Theta$ [S4, unofficial]. For 1D transfer functions, this includes control point positions and values [G]. For multivariate transfer functions, it includes parameters for all dimensions (e.g., gradient magnitude, second derivative) [G].
*   **Thumbnail Array:** A list of rendered images, each associated with its generating parameter vector $\theta_i$ [S4, unofficial].

**Steps:**

1.  **Dispersion Sampling:** Generate a set of $N$ parameter instances $\{\theta_1, \theta_2, \dots, \theta_N\}$ using a dispersion algorithm [S4, unofficial]. This algorithm ensures broad and well-distributed coverage of the parametric space $\Theta$ [S4, unofficial].
2.  **TF Generation:** For each $\theta_i$, instantiate a transfer function $T_i = \mathcal{M}(\theta_i)$ [S4, unofficial].
3.  **Rendering:** Produce visualizations $\{I_1, I_2, \dots, I_N\}$ using the generated transfer functions [S4, unofficial].
4.  **Similarity Grouping & Arrangement:** Group the images by visual similarity and arrange them using a multidimensional scaling algorithm to position thumbnails such that similar images are spatially close [S2, unofficial][S4, unofficial]. The images are presented as expandable thumbnails [S4, unofficial].
5.  **User Selection:** The user browses the gallery and selects a preferred thumbnail $I_{sel}$ corresponding to parameter vector $\theta_{sel}$ [S2, unofficial].
6.  **Refinement:** The user fine-tunes $T_{sel}$ via genetic algorithm refinement [S3, book].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def design_gallery_interface(volume, tf_model, num_samples=100):
    """
    Generates a gallery of visualizations for user selection and refinement.
    
    Args:
        volume: The volumetric dataset.
        tf_model: A parametrizable transfer function model.
        num_samples: Number of initial TF instances to generate.
        
    Returns:
        gallery: A list of (thumbnail_image, tf_params, mds_coords) tuples.
    """
    # Step 1: Dispersion Sampling
    param_bounds = tf_model.get_parameter_bounds()
    param_vectors = _generate_dispersion_samples(param_bounds, num_samples)
    
    # Step 2 & 3: TF Generation and Rendering
    gallery = []
    for params in param_vectors:
        tf = tf_model.instantiate(params)
        # Rendering step is external to this method [G]
        image = _render_volume(volume, tf)
        gallery.append((image, params))
        
    # Step 4: Similarity Grouping and Arrangement
    images = [item[0] for item in gallery]
    # Similarity computation and MDS projection are standard visualization steps [G]
    coordinates = _apply_mds(images)
    arranged_gallery = list(zip(gallery, coordinates))
    
    return arranged_gallery

def _generate_dispersion_samples(bounds, n):
    # Generates well-distributed parameter instances across the parametric space [G]
    # Sources do not specify the exact dispersion algorithm implementation.
    dims = len(bounds)
    samples_per_axis = max(1, int(math.ceil(n ** (1.0 / dims))))
    axes = []
    for lo, hi in bounds:
        axes.append([lo + (hi - lo) * (i + 0.5) / samples_per_axis for i in range(samples_per_axis)])
    grid = list(itertools.product(*axes))
    random.shuffle(grid)
    return grid[:n]

def _render_volume(volume, tf):
    # Renders volume using transfer function tf [G]
    return [[0.0] * volume.width for _ in range(volume.height)]

def _apply_mds(images):
    # Projects image similarity to 2D coordinates via classical MDS [G]
    # Sources do not specify the exact MDS implementation.
    return [[0.0, 0.0] for _ in range(len(images))]

def refine_selected(gallery, selected_index, volume, tf_model, ga_generations=50):
    """
    Refines a selected transfer function from the gallery.
    
    Args:
        gallery: The list of (image, params, coords) tuples.
        selected_index: Index of the chosen thumbnail.
        volume: The volumetric dataset.
        tf_model: The TF model.
        ga_generations: Number of GA generations.
        
    Returns:
        refined_tf: The optimized transfer function.
    """
    _, selected_params, _ = gallery[selected_index]
    
    # Step 6: Refinement via Genetic Algorithm
    # GA population initialization, evaluation, and evolution are standard [G]
    population = [selected_params]
    for _ in range(ga_generations):
        population = _genetic_algorithm_step(population, tf_model)
        
    best_params = population[0]
    return tf_model.instantiate(best_params)

def _genetic_algorithm_step(population, tf_model):
    # Selects parents, performs crossover, and mutates to create new population [G]
    return population
```

**Parameters:**
*   `num_samples`: The number of initial TF instances. Not given in the sources.
*   `ga_generations`: The number of generations for the genetic algorithm. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Processing Time:** The method demands significant processing time due to the rendering of many images [S4, unofficial].

## Subtopics

### [ISODATA Clustering User Interface](9492-isodata-clustering-user-interface.md)
The ISODATA Clustering User Interface is a method for multivariate transfer function (TF) design that utilizes the ISODATA (Iterative Self-Organizing Data Analysis) clustering algorithm to classify volume features, allowing users to construct transfer functions by selecting from a gallery of pre-classified clusters rather than navigating the raw TF parameter space. It distinguishes itself from direct manipulation widgets by abstracting the high-dimensional feature space into discrete, user-interpretable clusters, thereby simplifying the design process for users unfamiliar with TF mathematics.

### Two-Level Design Gallery Tool
The Two-Level Design Gallery Tool is a variant that combines Design Galleries, Kindlmann and Durkin's technique, and manual control point adjustment [S4, unofficial]. The first level provides multiple visualizations as thumbnails generated with automatically specified transfer functions using control points chosen via the Kindlmann and Durkin method, with initial random color and opacity values [S4, unofficial]. The second level allows the user to adjust control points for a single visualization [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** High. The method demands significant processing time due to the rendering of many images [S4, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Requires little user effort and provides understanding of multiple data aspects simultaneously [S4, unofficial].
*   **Limitations:** Demands significant processing time [S4, unofficial].
*   **When to Use:** When exploring very large datasets where conventional means become intractable [S1, unofficial][S3, book].
*   **When Not to Use:** Not given in the sources.

## Background
The Design Gallery Interface was proposed by Marks et al. [S2, unofficial][S4, unofficial]. It is based in part on the method published by He et al. [S3, book][S1, unofficial]. The approach was further developed and implemented in the Design Galleries project [S3, book][S1, unofficial]. A symposium panel compared this approach with interactive trial-and-error, metric-based, and contour graph methods [S3, book]. The Two-Level Design Gallery Tool was developed by Prauchner et al., combining Design Galleries with Kindlmann and Durkin's technique [S4, unofficial].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S4] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
