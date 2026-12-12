# Genetic Algorithm Optimization

Also called: GA-based Opacity and Transfer Function Optimization, Genetic Algorithm Optimization for DVRIs, Genetic Algorithm for DVRIs

## Overview
Genetic Algorithm (GA) Optimization is a gradient-free, population-based search method used to optimize Direct Volume Rendering Images (DVRIs) by selecting opacity parameters for atomic structures to guarantee visibility [S1]. It solves the problem of occlusion in segmented volumes where traditional 1D transfer functions fail to reveal all structures of interest simultaneously [S1]. Unlike its sibling [CMA-ES](6675-optimization-baselines.md), which adapts a covariance matrix to sample from a continuous distribution, this method explicitly encodes solutions as discrete opacity seeds for pre-decomposed atomic structures, prioritizing structural visibility guarantees over smooth parameter space exploration [S1].

## How it works
**Inputs:**
* A segmented volume where voxels are grouped into structures [S1].
* A decomposition of large segments into "atomic structures" to mitigate self-occlusion [S1].
* User-defined thresholds for quality metrics [S1].

**Outputs:**
* A set of optimized DVRIs where all structures of interest are visible [S1].
* A subset of these DVRIs for animation [S1].

**Data Structures:**
* **Solution Encoding:** An array of floating-point numbers $(x_1, x_2, \dots, x_n)$, where $x_i$ is the opacity seed value for structure or atomic structure $i$ [S1].
* **Transfer Function:** Automatically generated 2D transfer functions assigned to each atomic structure based on its opacity seed [S1].
* **Energy Function:** Composed of three metrics:
  1. **Visibility Metric:** Ensures unrevealed voxels are visible [S1].
  2. **Coherence Metric:** Maintains visual coherence among presented information [S1].
  3. **Context Metric:** Adds shared context to clarify inter-structure relations [S1].

**Algorithm Steps:**
1. **Decomposition:** Subdivide large segments into atomic structures until they can receive sufficient visibility when rendered individually [S1].
2. **Initialization:** Generate an initial population of solutions, where each solution is an array of opacity seeds [S1].
3. **Evaluation:**
  a. For each candidate solution, assign opacity seed values to atomic structures [S1].
  b. Automatically generate 2D transfer functions for all atomic structures based on their seeds [S1].
  c. Render an intermediate DVRI.
  d. Compute the energy function (Visibility + Coherence + Context) [S1].
4. **Selection and Evolution:** Select a subset of high-performing DVRIs to create the next generation of opacity seeds [S1].
5. **Termination Check:** Repeat generation until:
  * All structures of interest become visible [S1].
  * Each atomic structure in the Region of Interest (ROI) is revealed in high quality at least once [S1].
6. **Output:** Output the successful DVRIs and update structure visibility/quality information [S1].
7. **Animation:** Choose a subset of generated DVRIs to generate an animation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def genetic_algorithm_optimization(volume, segmentation, user_thresholds):
    # Step 1: Decomposition
    atomic_structures = decompose_segments(segmentation)
    n = len(atomic_structures)
    
    # Step 2: Initialization
    population = [[random.uniform(0, 1) for _ in range(n)] for _ in range(100)] # [G] Standard population initialization
    
    while not check_termination(atomic_structures, user_thresholds):
        fitness_scores = []
        for individual in population:
            # Step 3a: Assign seeds
            opacity_seeds = individual
            
            # Step 3b: Generate Transfer Functions
            transfer_functions = generate_2d_tf(atomic_structures, opacity_seeds)
            
            # Step 3c: Render
            dvri = render_volume(volume, transfer_functions)
            
            # Step 3d: Evaluate Energy
            score = compute_energy(dvri, atomic_structures)
            fitness_scores.append(score)
            
        # Step 4: Selection and Evolution
        population = evolve_population(population, fitness_scores)
        
        # Step 5: Update Visibility Info
        update_visibility_info(population)

    # Step 6 & 7: Output and Animation
    return select_best_dvris(population, fitness_scores, user_thresholds), create_animation(population)

def check_termination(structures, thresholds):
    # [S1] Repeat until all structures of interest become visible and each atomic structure in the ROI is revealed in high quality at least once
    return all(s.visible and s.quality >= thresholds.quality for s in structures)

def decompose_segments(segmentation):
    # [S1] Subdivides a segment until it can receive enough visibilities when it is rendered individually
    return [seg.subdivide_until_visible() for seg in segmentation]

def generate_2d_tf(structures, seeds):
    # [S1] Given an opacity seed value, a 2D transfer function is then automatically generated for the corresponding atomic structure
    return {s.id: map_seed_to_2d(s, seed) for s, seed in zip(structures, seeds)}

def compute_energy(dvri, structures):
    # [S1] Our energy function consists of three metrics, namely the visibility metric, the coherence metric, and the context metric
    return dvri.visibility + dvri.coherence + dvri.context

def evolve_population(pop, scores):
    # [G] Standard GA: tournament selection, crossover, mutation
    selected = [pop[i] for i in tournament_select(scores, k=3)]
    return [mutate(crossover(selected[i], selected[i+1])) for i in range(0, len(selected)-1, 2)]

def update_visibility_info(pop):
    # [S1] Every such successful generation is subsequently followed by an update to the structure visibility and quality information
    pass # [G] Updates internal tracking state

def select_best_dvris(pop, scores, thresholds):
    # [S1] When the evaluated quality of an intermediate DVRI is good enough according to users’ needs, i.e., user-defined thresholds, it is output as one of the generated DVRIs
    return [ind for ind, sc in zip(pop, scores) if sc >= thresholds]

def create_animation(pop):
    # [S1] Finally, a subset of the generated DVRIs can be chosen to generate an animation
    return [render(ind) for ind in pop[:animation_subset]]
```

**Parameters:**
* **Opacity Seed Values:** Floating-point numbers controlling opacity [S1].
* **User-Defined Thresholds:** Criteria for "good enough" quality [S1].

**Edge Cases and Pitfalls:**
* **Self-occlusion:** Large segments may not receive enough visibility; decomposition is required [S1].
* **Incoherence:** Structures may appear strange if assigned different opacities without proper categorization; structures are divided into atomic units only when decomposition is necessary to reveal certain parts of it, rather than arbitrarily to maintain coherence [S1].

## Subtopics

### Solution Encoding for Genetic Algorithm
Represents a solution as an array of floating-point numbers where each number is an opacity seed value for a structure or atomic structure, allowing precise opacity control for visibility guarantee [S1]. Unlike methods by He et al. and Wu and Qu who use a 1D array for opacity mapping (which is not flexible enough for occluding structures), this method uses opacity seeds for atomic structures to guarantee visibility [S1].

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1].
* **Memory Complexity:** Not given in the sources [S1].
* **Strengths:** Guarantees visibility for all structures of interest by using flexible opacity seeds for atomic structures rather than rigid 1D transfer functions [S1].
* **Limitations:** Requires decomposition of segments; relies on user-defined thresholds for termination [S1].
* **When to use:** When visibility of all segmented structures is critical and traditional transfer functions fail due to occlusion [S1].

## Background
Originated in the context of Visibility-Aware Direct Volume Rendering [S1]. The method addresses limitations in previous approaches (He et al., Wu and Qu) that used 1D transfer functions, which could not handle occluding structures of similar intensities effectively [S1].

## Sources
[S1] Visibility-Aware Direct Volume Rendering, https://doi.org/10.1007/s11390-011-9428-3, fetched 2026-10-26
