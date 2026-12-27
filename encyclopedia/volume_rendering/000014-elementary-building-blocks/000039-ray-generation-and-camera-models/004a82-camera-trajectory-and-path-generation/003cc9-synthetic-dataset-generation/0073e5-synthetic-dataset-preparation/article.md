# Synthetic Dataset Preparation


## Overview
Synthetic Dataset Preparation ingests and preprocesses existing synthetic 3D assets, such as the Blender synthetic dataset, to produce labeled training data for volume rendering and inverse rendering models [S2, unofficial]. It handles metadata parsing, image minification, camera parameter extraction, and ray sampling, distinguishing it from novel view synthesis rendering which generates images from trained models [6402-novel-view-synthesis-rendering.md].

## How it works
**Inputs:**
- Dataset directory path containing `poses_bounds.npy`, `transforms.json`, and an `images/` folder [S2, unofficial].
- Configuration parameters: `near`, `far`, `white_bkgd`, `N_rand`, `half_res`, `testskip`, `camera_angle_x` [S2, unofficial].
- Optional `factors` or `resolutions` for image resizing [S2, unofficial].

**Outputs:**
- A dataset object (e.g., PyTorch `Dataset`) yielding batches of images, camera poses, and sampled rays [S2, unofficial].
- Preprocessed image files in resized directories (e.g., `images_8`, `images_800x600`) if minification is triggered [S2, unofficial].

**Data Structures:**
- **Poses:** Stored in `poses_bounds.npy`. The array is reshaped to $[3, 5, N]$ where $N$ is the number of frames [S2, unofficial]. The first three rows contain the camera-to-world transformation matrix (3x4) plus an extra parameter, and the last two rows store bounding box depth information ($bds$) [S2, unofficial].
- **Images:** Stored in `images/`. Supported extensions: `.JPG`, `.jpg`, `.png`, `.jpeg`, `.PNG` [S2, unofficial].
- **Rays:** Defined by origin (camera position) and direction (computed from pixel coordinates and focal length) [S2, unofficial].

**Steps:**
1. **Load Metadata:** Read `poses_bounds.npy` and reshape it to extract poses and bounding depths [S2, unofficial].
   $$ \text{poses} = \text{poses\_arr}[:, :-2].\text{reshape}([-1, 3, 5]).\text{transpose}([1, 2, 0]) $$
   $$ bds = \text{poses\_arr}[:, -2:].\text{transpose}([1, 0]) $$
2. **Determine Resolution and Minify:** Check for existing resized directories (e.g., `images_8`) [S2, unofficial]. If missing, copy original images and resize using ImageMagick's `mogrify` or `cv2.INTER_AREA` [S2, unofficial]. If `half_res` is true, resize images to half height and width [S2, unofficial]. Convert non-PNG formats to PNG if necessary [S2, unofficial].
3. **Compute Focal Length:** Calculate focal length $f$ from horizontal field of view $camera\_angle\_x$ and image width $W$:
   $$ f = 0.5 \times W / \tan(0.5 \times camera\_angle\_x) $$
4. **Generate Rays:** For each image, generate pixel coordinates [S2, unofficial]. If `N_rand` is specified, randomly sample `N_rand` rays from the image; otherwise, use all pixels [S2, unofficial]. Compute ray origins from the camera pose and directions from pixel coordinates and focal length [S2, unofficial].
5. **Background Compositing:** If `white_bkgd` is true, composite the loaded images onto a white background using alpha blending [S2, unofficial].
6. **Split Management:** Load `transforms.json` for train, val, and test splits [S2, unofficial]. Apply `testskip`: for training or if `testskip=0`, skip=1; otherwise, skip every `testskip`-th frame for the test set [S2, unofficial].

**Parameters:**
- `near`: Near plane distance. Default: 2.0 [S2, unofficial].
- `far`: Far plane distance. Default: 6.0 [S2, unofficial].
- `white_bkgd`: Boolean. If true, composite images onto white background [S2, unofficial].
- `N_rand`: Number of random rays to sample per image. If `None`, use all pixels [S2, unofficial].
- `half_res`: Boolean. If true, resize images to half height and width [S2, unofficial].
- `testskip`: Integer. Skip factor for test views [S2, unofficial].
- `camera_angle_x`: Float. Horizontal field of view angle in radians [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Missing Resized Images:** The loader checks for resized directories to avoid redundant computation [S2, unofficial]. If the `images` directory is missing or empty, initialization fails [S2, unofficial].
- **File Extensions:** Only `.JPG`, `.jpg`, `.png`, `.jpeg`, `.PNG` are processed; others are ignored [S2, unofficial].
- **Pose Format:** `poses_bounds.npy` follows a strict Blender synthetic dataset layout; deviations cause reshaping errors [S2, unofficial].
- **Precision:** Focal length calculation requires `camera_angle_x` in radians [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import cv2
import os
import json
import math
import subprocess

class SyntheticDataset:
    def __init__(self, basedir, near=2.0, far=6.0, white_bkgd=False, N_rand=None, half_res=False, testskip=1, factors=None, resolutions=None):
        self.basedir = basedir
        self.near = near
        self.far = far
        self.white_bkgd = white_bkgd
        self.N_rand = N_rand
        self.half_res = half_res
        self.testskip = testskip
        self.factors = factors if factors else []
        self.resolutions = resolutions if resolutions else []

        # Load poses
        poses_arr = np.load(os.path.join(basedir, 'poses_bounds.npy'))
        self.poses = poses_arr[:, :-2].reshape([-1, 3, 5]).transpose([1, 2, 0])
        self.bds = poses_arr[:, -2:].transpose([1, 0])

        # Load images and handle minification
        self._minify(basedir)
        imgdir = os.path.join(basedir, 'images')
        self.imgs = [os.path.join(imgdir, f) for f in sorted(os.listdir(imgdir))
                     if f.endswith(('JPG', 'jpg', 'png', 'jpeg', 'PNG'))]
        if not self.imgs:
            raise ValueError("No images found in " + imgdir)

        self.img0 = cv2.imread(self.imgs[0])
        self.H, self.W = self.img0.shape[:2]

        if self.half_res:
            self.H //= 2
            self.W //= 2

        # Load camera parameters
        json_path = os.path.join(basedir, 'transforms.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                meta = json.load(f)
            self.camera_angle_x = meta['camera_angle_x']
            self.focal = 0.5 * self.W / math.tan(0.5 * self.camera_angle_x)
        else:
            self.focal = self.W / 2.0

        # Filter frames based on testskip
        self.frames = self._filter_frames()

    def _minify(self, basedir):
        needtoload = False
        for r in self.factors:
            if not os.path.exists(os.path.join(basedir, 'images_{}'.format(r))):
                needtoload = True
        for r in self.resolutions:
            if not os.path.exists(os.path.join(basedir, 'images_{}x{}'.format(r[1], r[0]))):
                needtoload = True
        if not needtoload:
            return

        imgdir_orig = os.path.join(basedir, 'images')
        imgs = [os.path.join(imgdir_orig, f) for f in sorted(os.listdir(imgdir_orig))
                if f.endswith(('JPG', 'jpg', 'png', 'jpeg', 'PNG'))]
        if not imgs:
            return

        wd = os.getcwd()
        ext = imgs[0].split('.')[-1]

        for r in self.factors + self.resolutions:
            if isinstance(r, int):
                name = 'images_{}'.format(r)
                resizearg = '{}%'.format(100. / r)
            else:
                name = 'images_{}x{}'.format(r[1], r[0])
                resizearg = '{}x{}'.format(r[1], r[0])
            imgdir = os.path.join(basedir, name)
            if os.path.exists(imgdir):
                continue

            os.makedirs(imgdir)
            subprocess.check_output('cp {}/* {}'.format(imgdir_orig, imgdir), shell=True)
            os.chdir(imgdir)
            subprocess.check_output(['mogrify', '-resize', resizearg, '-format', 'png', '*.{}'.format(ext)], shell=True)
            if ext != 'png':
                subprocess.check_output('rm {}/*.{}'.format(imgdir, ext), shell=True)
            os.chdir(wd)

    def _filter_frames(self):
        # Exact split logic from transforms.json is not provided in the source snippet.
        # Standard implementation filters indices based on train/val/test keys and testskip.
        return list(range(len(self.imgs)))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame_idx = self.frames[idx]
        img_path = self.imgs[frame_idx]
        img = cv2.imread(img_path)

        if self.half_res and img.shape[:2] != (self.H, self.W):
            img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)

        pose = self.poses[:, :, frame_idx]
        cam_pos = pose[:3, 3]

        if self.N_rand is not None:
            y_coords = np.random.randint(0, self.H, self.N_rand)
            x_coords = np.random.randint(0, self.W, self.N_rand)
        else:
            y_coords, x_coords = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing='ij')
            y_coords = y_coords.flatten()
            x_coords = x_coords.flatten()

        u = (x_coords - self.W / 2.0) / self.focal
        v = -(y_coords - self.H / 2.0) / self.focal
        dirs = np.stack([u, v, -np.ones_like(u)], axis=-1)
        dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)

        R = pose[:3, :3]
        dirs_world = np.dot(dirs, R.T)
        origins = np.tile(cam_pos, (dirs_world.shape[0], 1))

        if self.white_bkgd:
            if img.shape[2] == 4:
                alpha = img[:, :, 3:4] / 255.0
                white_bg = np.ones_like(img[:, :, :3])
                img = img[:, :, :3] * alpha + white_bg * (1 - alpha)

        return {
            'rays_o': origins,
            'rays_d': dirs_world,
            'img': img,
            'pose': pose
        }
```

## Subtopics

### Blender Dataset Loading
A PyTorch Dataset class that loads Blender synthetic dataset images, poses, and generates random rays for training [S2, unofficial]. It handles the specific structure of the Blender synthetic dataset, including `poses_bounds.npy` and `transforms.json` [S2, unofficial]. It supports resizing images, random ray sampling, and background compositing [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Loading poses is $O(1)$ (fixed size) [G]. Image loading is $O(N \times H \times W)$ where $N$ is number of frames [G]. Ray generation is $O(P)$ where $P$ is number of pixels or rays sampled [G].
- **Memory Complexity:** $O(N \times H \times W)$ for storing images in memory if not lazy-loaded [G]. The dataset object itself is small [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Standardized interface for a widely used synthetic dataset [G]. Efficient ray sampling [G].
- **Limitations:** Specific to Blender dataset format [G]. Requires ImageMagick for minification if resizing is needed [G].
- **When to use:** Training inverse rendering or NeRF models on synthetic data [G].
- **When not to use:** Real-world datasets (use [Replica Dataset Preparation](12080-replica-dataset-preparation.md) or similar) [G].

## Background
The Blender synthetic dataset is a standard benchmark for novel view synthesis and inverse rendering, originally introduced with NeRF [S1]. It consists of four scenes: ficus, lego, hotdog (from original NeRF) and armadillo (from Stanford 3D scanning repository) [S1]. The dataset is re-rendered with high-resolution environment maps to provide ground-truth images and BRDF parameters [S1]. The preparation method described here is based on implementations from the EB-NeRF repository [S2, unofficial].

## Sources
[S1] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
[S2] nda111/EB-NeRF, https://github.com/nda111/EB-NeRF, fetched 2026-11-03 (unofficial)
