# Octree-based Eigenvector Reconstruction

Also called: Hierarchical Local PCA, Octree PCA

## Overview
Octree-based Eigenvector Reconstruction computes principal component volumes for multivariate data by building an octree on a saliency map, performing local PCA at leaf nodes (or corners of large nodes), and reconstructing per-voxel eigenvectors using barycentric interpolation [S1, unofficial]. It differs from gold-standard local linear fitting by evaluating PCA only at sparse octree nodes rather than every voxel, trading accuracy for significant performance gains in large datasets [S1, unofficial].

## How it works
**Inputs:**
- `vols`: List of $N$ attribute volumes, each of shape $(D_x, D_y, D_z)$.
- `R`: Spatial neighborhood radius for local PCA (default 3).
- `octree_val_diff`: Threshold for octree binning based on value difference (default 0.1).
- `in_node_val_thres`: Minimum value range required to split a node into 8 corners (default 0.01).

**Outputs:**
- `maj_eig_vols`: Volume of major eigenvectors, shape $(D_x, D_y, D_z, N)$.
- `sec_eig_vols`: Volume of secondary eigenvectors, shape $(D_x, D_y, D_z, N)$.

**Data Structures:**
- `OctreeNode`: Hierarchical structure with fields `value` (scalar saliency), `children` (list of 8 nodes or `None`), `eval_type` (`'center'` or `'corners'`), `eval_pos` (3D position), `eig_vecs` (array of shape `(1, N)` or `(8, N)`), `sec_eig` (array of shape `(N,)` or `None`) [S1, unofficial].
- `CORNER_OFFSETS`: 8x3 integer array defining corner offsets in units of node size. Order: `[[0,0,0], [1,0,0], [1,1,0], [0,1,0], [0,1,1], [1,1,1], [1,0,1], [0,0,1]]` [S1, unofficial].

**Steps:**
1. Compute a saliency map by summing normalized gradient magnitudes of all attribute volumes, then convolve with a ball kernel of radius $R$ (size $2R+1$) [S1, unofficial].
2. Zero-pad the saliency map to the next power-of-two cube dimensions to facilitate octree construction [S1, unofficial].
3. Build an octree on the padded saliency map using a bin value difference threshold (`octree_val_diff`, typically 0.1) [S1, unofficial].
4. For each leaf node in the octree, determine if it should use 1 evaluation point (center) or 8 (corners). Use 8 corners if the node size $> 2$ and the value range ($v_{max} - v_{min}$) $\ge$ `in_node_val_thres` (default 0.01); otherwise use the center [S1, unofficial].
5. Run local PCA at the selected positions (centers or corners) for all attribute volumes using a spatial neighborhood radius $R$ [S1, unofficial].
6. Store the major eigenvector for all points in a node. If 8 corners are used, store the secondary eigenvector of the last corner for all 8 corners (mirroring MATLAB behavior) [S1, unofficial].
7. Reconstruct the principal component volume by iterating over leaf nodes. For nodes with multiple values, compute barycentric weights for grid points within the node bounds and interpolate eigenvectors using `eig_interp_3d`. For nodes with a single evaluation point (center), broadcast the single eigenvector to all voxels in the node [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def octree_eig_reconstruct(vols, R=3, octree_val_diff=0.1, in_node_val_thres=0.01):
    n_vols = len(vols)
    dim = np.array(vols[0].shape)
    
    # 1. Saliency map: sum normalized gradients, convolve ball kernel
    grad_mags = np.array([np.sqrt(np.sum(np.gradient(v, axis=i)**2 for i in range(3))) for v in vols])
    grad_mags = grad_mags / (grad_mags.max() + 1e-8)
    saliency = np.sum(grad_mags, axis=0)
    kernel = np.ones((2*R+1, 2*R+1, 2*R+1)) / (2*R+1)**3
    from scipy.ndimage import convolve
    saliency = convolve(saliency, kernel, mode='constant', cval=0.0)
    
    # 2. Pad to next power-of-two cube
    pad_dim = 2 ** np.ceil(np.log2(dim)).astype(int)
    padded_saliency = np.zeros(pad_dim)
    padded_saliency[:dim[0], :dim[1], :dim[2]] = saliency
    
    # 3. Build octree
    root = _build_octree(padded_saliency, (0,0,0), pad_dim, octree_val_diff)
    
    # 4 & 5. Select eval points & run local PCA
    _process_nodes(root, vols, R, in_node_val_thres)
    
    # 6 & 7. Reconstruct
    maj_eig = np.zeros((*pad_dim, n_vols))
    sec_eig = np.zeros((*pad_dim, n_vols))
    _reconstruct_voxels(root, maj_eig, sec_eig)
    
    return maj_eig[:dim[0], :dim[1], :dim[2]], sec_eig[:dim[0], :dim[1], :dim[2]]

def _build_octree(data, origin, size, threshold):
    node = {'origin': origin, 'size': size, 'children': None, 'eval_type': None,
            'eval_pos': None, 'eig_vecs': None, 'sec_eig': None, 'vmin': 0.0, 'vmax': 0.0}
    if size[0] == 1:
        node['eval_type'] = 'center'
        node['eval_pos'] = origin
        node['vmin'] = node['vmax'] = data[origin]
        return node
    sub = data[origin[0]:origin[0]+size[0], origin[1]:origin[1]+size[1], origin[2]:origin[2]+size[2]]
    node['vmin'], node['vmax'] = sub.min(), sub.max()
    if node['vmax'] - node['vmin'] > threshold:
        half = size // 2
        node['children'] = []
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    child_origin = (origin[0] + dx*half, origin[1] + dy*half, origin[2] + dz*half)
                    node['children'].append(_build_octree(data, child_origin, half, threshold))
    else:
        node['eval_type'] = 'center'
        node['eval_pos'] = (origin[0] + size[0]//2, origin[1] + size[1]//2, origin[2] + size[2]//2)
    return node

def _process_nodes(node, vols, R, thres):
    if node['children'] is not None:
        for child in node['children']:
            _process_nodes(child, vols, R, thres)
    else:
        size = node['size'][0]
        origin = node['origin']
        if size > 2 and (node['vmax'] - node['vmin']) >= thres:
            node['eval_type'] = 'corners'
            node['eval_pos'] = [tuple(np.array(origin) + np.array(CORNER_OFFSETS) * size)]
        else:
            node['eval_type'] = 'center'
            node['eval_pos'] = [tuple(np.array(origin) + size//2)]
            
        # 5. Local PCA at selected positions
        positions = node['eval_pos']
        all_vecs = []
        for pos in positions:
            vecs, _ = _local_pca_single(pos, vols, R)
            all_vecs.append(vecs)
        node['eig_vecs'] = np.array(all_vecs)
        
        # 6. Store major eigenvector; pitfall: secondary from last corner
        node['sec_eig'] = node['eig_vecs'][-1, 1] if node['eig_vecs'].shape[1] > 1 else np.zeros(len(vols))

def _local_pca_single(pos, vols, R):
    max_cnt = 100
    rng = np.random.default_rng()
    dim = np.array(vols[0].shape)
    samples = rng.uniform(-R, R, size=(max_cnt, 3))
    coords = np.array(pos) + samples
    coords = np.clip(coords, 0, dim - 1)
    vals = np.array([np.interp1d(np.arange(d), v.flatten(), kind='linear')(c[0]*d[1]*d[2] + c[1]*d[2] + c[2]) for v, c in zip(vols, coords)])
    vals = vals.T
    xc = vals - vals.mean(axis=0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    coeff = vt.T
    idx = np.argmax(np.abs(coeff), axis=0)
    vals_sign = np.take_along_axis(coeff, idx[None, :], axis=0)
    coeff = coeff * np.sign(vals_sign)
    return coeff, np.diag(xc.T @ xc) / max_cnt

def _reconstruct_voxels(node, maj_eig, sec_eig):
    if node['children'] is not None:
        for child in node['children']:
            _reconstruct_voxels(child, maj_eig, sec_eig)
    else:
        origin = np.array(node['origin'])
        size = np.array(node['size'])
        voxels = [(origin[0]+x, origin[1]+y, origin[2]+z) for x in range(size[0]) for y in range(size[1]) for z in range(size[2])]
        
        if node['eval_type'] == 'center':
            for v in voxels:
                maj_eig[v[0], v[1], v[2]] = node['eig_vecs'][0]
                sec_eig[v[0], v[1], v[2]] = node['sec_eig']
        else:
            corner_eigs = node['eig_vecs']
            ds_pos = np.array(voxels) - origin
            d = ds_pos / size
            bc = np.stack([1.0 - d[:, 0], d[:, 0], 1.0 - d[:, 1], d[:, 1], 1.0 - d[:, 2], d[:, 2]]).T
            interp_eigs = eig_interp_3d(corner_eigs, bc)
            for i, v in enumerate(voxels):
                maj_eig[v[0], v[1], v[2]] = interp_eigs[:, i]
                sec_eig[v[0], v[1], v[2]] = node['sec_eig']

def eig_interp_3d(etri_list, bc):
    e = np.asarray(etri_list, dtype=np.float64)
    bc = np.asarray(bc, dtype=np.float64)
    single = bc.ndim == 1
    bc = bc.reshape(6, -1)
    theta = max_pairwise_angle(e)
    if theta == 0:
        out = np.repeat(e[0][None, :], bc.shape[1], axis=0)
        return out[0] if single else out
    w = np.sin(bc * theta) / np.sin(theta)
    w1, w2, w3, w4, w5, w6 = (wi[:, None] for wi in w)
    ex1 = w1 * e[0] + w2 * e[1]
    ex2 = w2 * e[2] + w1 * e[3]
    ex3 = w1 * e[4] + w2 * e[5]
    ex4 = w2 * e[6] + w1 * e[7]
    ex5 = w3 * ex1 + w4 * ex2
    ex6 = w5 * ex3 + w6 * ex4
    result = ex5 + ex6
    norms = np.linalg.norm(result, axis=0, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    result = result / norms
    return result[0] if single else result.T

def max_pairwise_angle(etri_list):
    e = np.asarray(etri_list, dtype=np.float64)
    dots = e @ e.T
    iu = np.triu_indices(8, k=1)
    dots = dots[iu]
    return float(np.max(np.arccos(np.clip(dots, -1.0, 1.0))))

CORNER_OFFSETS = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0], [0,1,1], [1,1,1], [1,0,1], [0,0,1]])
```

## Operating characteristics
Time and memory complexity are not given in the sources [S1, unofficial]. The method is significantly faster than gold-standard voxel-wise PCA, scaling with the number of octree nodes rather than total voxels [S1, unofficial]. Interpolation artifacts may occur at node boundaries; accuracy depends on `octree_val_diff` and `in_node_val_thres` settings [S1, unofficial].

## Background
The method was implemented in MATLAB and later ported to Python for comparison with gold-standard methods [S1, unofficial]. The Matlab code concerns the preprocessing of multivariate volumes and converting discrete indexed points to a continuous density representation [S1, unofficial].

## Sources
[S1] zhou-l/ContIndexPtVolRen, https://github.com/zhou-l/ContIndexPtVolRen, fetched 2026-12-26 (unofficial)
