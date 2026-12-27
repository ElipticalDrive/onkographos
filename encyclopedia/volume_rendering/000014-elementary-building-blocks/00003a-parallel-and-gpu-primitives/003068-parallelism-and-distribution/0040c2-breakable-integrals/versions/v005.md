# Breakable Integrals

Also called: Distributable Integral Functions

## Overview
Breakable integrals are a family of integral functions defined over a domain $[t_1, t_{N+1}]$ that can be decomposed into a sum of products of integrals over individual segments $[t_k, t_{k+1}]$ [S1]. This decomposition enables the parallel or distributed computation of the total integral by allowing partial results from independent segments to be combined [S1]. The family is distinguished from simple parallel summation by its ability to handle coupled terms where the value at a segment depends on the history of previous segments via product structures, such as transmittance in volume rendering [S1].

## Shared principles
The core mechanism of breakable integrals relies on the algebraic property that certain integrals over a union of disjoint intervals can be rewritten as a sum of products of integrals over those intervals [S1]. This allows a global integral $\mathcal{F}(t_1 \rightarrow t_{N+1})$ to be computed by first calculating segment-specific components and then aggregating them [S1].

### General Form
A function $\mathcal{F}$ is a breakable integral if it can be expressed in the form [S1]:

$$
\mathcal{F}(t_1 \rightarrow t_{N+1}) = \sum_{i=1}^N \left( \prod_{j=1}^N H_{ij}(t_j \rightarrow t_{j+1}) \right)
$$

where $H_{ij}$ are functions derived from integrals over the segment $[t_j, t_{j+1}]$ [S1]. Note that in the product term, $H_{ij}$ is typically zero or identity-like when $j \neq i$ or when the dependency does not exist, effectively making the product sparse or structured [S1].

### Properties
The family is closed under specific operations, which allows complex rendering equations to be proven as breakable [S1]:

1. **Property 1 (Algebraic Closure):** If $\mathcal{F}$ and $\mathcal{G}$ are breakable integrals, then $\mathcal{F} + \mathcal{G}$, $\mathcal{F} - \mathcal{G}$, and $\mathcal{F} \cdot \mathcal{G}$ are also breakable integrals [S1].
2. **Property 2 (Integral Closure):** If $\mathcal{F}(t_1 \rightarrow t)$ is a breakable integral with respect to $t$, then the integral $\mathcal{A}(t_1 \rightarrow t_{N+1}) = \int_{t_1}^{t_{N+1}} \mathcal{F}(t_1 \rightarrow t) f(t) dt$ is also a breakable integral [S1].

### Decomposition of Coupled Integrals
For integrals involving a history-dependent term (like transmittance) multiplied by a source term, the decomposition involves two parts, $\mathcal{A}_1$ and $\mathcal{A}_2$, derived from splitting the integration range [S1].

Let $\mathcal{A}(t_1 \rightarrow t_{N+1}) = \int_{t_1}^{t_{N+1}} \left[ \sum_{i=1}^{k-1} \prod_{j=1}^{k-1} H_{ij}(t_j \rightarrow t_{j+1}) \cdot H_{ik}(t_k \rightarrow t) + \prod_{j=1}^{k-1} H_{kj}(t_j \rightarrow t_{j+1}) \cdot H_{kj}(t_k \rightarrow t) \right] f(t) dt$ [S1].

This decomposes into:

$$
\mathcal{A}_1(t_1 \rightarrow t_{N+1}) = \sum_{k=1}^N \sum_{i=1}^{k-1} \left( \prod_{j=1}^{k-1} H_{ij}(t_j \rightarrow t_{j+1}) \right) \cdot \hat{H}_{ik}(t_k \rightarrow t_{k+1})
$$

$$
\mathcal{A}_2(t_1 \rightarrow t_{N+1}) = \sum_{k=1}^N \left( \prod_{j=1}^{k-1} H_{kj}(t_j \rightarrow t_{j+1}) \right) \cdot \hat{H}_{kj}(t_k \rightarrow t_{k+1})
$$

where the segment-integrated source term is defined as:

$$
\hat{H}_{ik}(t_k \rightarrow t_{k+1}) = \int_{t_k}^{t_{k+1}} H_{ik}(t_k \rightarrow t) f(t) dt
$$

### Transmittance as a Breakable Integral
Transmittance is a fundamental breakable integral because the exponential of an integral over a union of segments equals the product of the exponentials over each segment [S1]:

$$
T(t_1 \rightarrow t_{N+1}) = \exp \left( - \int_{t_1}^{t_{N+1}} \sigma(t) dt \right) = \prod_{i=1}^N T(t_i \rightarrow t_{i+1})
$$

where $T(t_i \rightarrow t_{i+1}) = \exp \left( - \int_{t_i}^{t_{i+1}} \sigma(t) dt \right)$ [S1].

### Verification Step
To determine if a function is a breakable integral, one must verify if it can be decomposed into the sum-product form over segments using the properties above [S1].

## Subtopics

### Volume Rendering Equation
The standard volume rendering equation is a breakable integral [S1]. It is defined as [S1]:

$$
C(t_1 \rightarrow t_{N+1}) = \int_{t_1}^{t_{N+1}} T(t_1 \rightarrow t) \sigma(t) c(t) dt
$$

Since $T(t_1 \rightarrow t)$ is a breakable integral (Property 2 applies to the product of the breakable transmittance and the source term $\sigma(t)c(t)$), the entire integral is breakable [S1]. This allows the color contribution to be computed per-segment and aggregated [S1].

### Distortion Loss
The distortion loss used in NeRF training is a breakable integral [S1]. It is defined as [S1]:

$$
\mathcal{L}_{dist}(t_1 \rightarrow t_{N+1}) = 2 \int_{t_1}^{t_{N+1}} T(t_1 \rightarrow u) \sigma(u) S(t_1 \rightarrow u) du
$$

where the inner component $S$ is:

$$
S(t_1 \rightarrow u) = \int_{t_1}^u T(t_1 \rightarrow v) \sigma(v) (u - v) dv
$$

$S(t_1 \rightarrow u)$ is breakable by Property 2 [S1]. The product $T(t_1 \rightarrow u)S(t_1 \rightarrow u)$ is breakable by Property 1 [S1]. The outer integral is breakable by Property 2 [S1]. This structure allows the distortion loss to be distributed across GPUs by computing segment-wise contributions to $S$ and the final loss [S1].

## Background
The concept of breakable integrals was introduced in the context of scaling Neural Radiance Fields (NeRFs) to large scenes using multiple GPUs [S1]. The term "breakable integrals" and the formal derivation of the family were presented in the paper "NeRF-XL: Scaling NeRFs with Multiple GPUs" [S1]. The work demonstrated that not only the volume rendering equation but also the distortion loss, which is critical for anti-aliasing in NeRFs, could be distributed across multiple GPUs by leveraging this mathematical property [S1]. This enabled efficient parallelization of training and rendering for unbounded, high-resolution scenes [S1].

## Sources
[S1] NeRF-XL: Scaling NeRFs with Multiple GPUs, https://doi.org/10.1007/978-3-031-73195-2_6, fetched 2026-10-26
