# dsolve roadmap

## What you can use today

dsolve refines camera poses, intrinsics and one inverse depth per matched pixel. Each pixel belongs to one image and can have matches in many others. The [dense bundle adjustment example](examples/dense_ba.py) starts with the image pairs, matches and an initial reconstruction.

- **Camera models.** Choose from [nine models](docs/dense-ba.md#cameras), including pinhole, radial and tangential distortion, fisheye and omnidirectional models. Views can share intrinsics. You can hold selected parameters fixed.
- **Rolling shutter.** DMap's dense bundle adjustment uses angular velocity to correct image coordinates for a candidate readout time. It can try several readout times on one prepared dsolve scene and keep the solution with the lowest cost.
- **Additional measurements and losses.** Add [your own factors and robust losses](docs/own-factors.md). The [worked example](examples/own_loss_and_factor.py) adds measured depths at selected pixels and changes how the solver weights large reprojection errors.
- **Reuse.** [Compile once](examples/many_scenes.py) for scenes with the same problem structure. When only the values change, reload them into a prepared scene. You can continue from a previous solution.
- **Sparse storage.** For large problems with few connections between cameras, the solver can [store only the nonzero blocks](docs/reuse.md) of the camera system and solve it with cuDSS. Assembly can run in windows to bound working memory.

At each iteration the solver reads the matches again, so moving those data from GPU memory can limit speed even when the camera system is small.

## Planned work

- **Camera rigs** to optimise a shared trajectory for cameras mounted together, with a fixed transform from the rig to each camera.
- **Global positioning** to estimate camera centres from relative translation directions before refining depths.
- **Differentiable bundle adjustment** to propagate gradients through a solve during training.
- **Sparse tracks** to optimise a shared 3D point from observations in several images.
