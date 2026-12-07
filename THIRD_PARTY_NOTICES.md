# Sources and licenses

`src/boq.py` and `src/backbones.py` are from Amar Ali-bey's
[Bag-of-Queries](https://github.com/amaralibey/Bag-of-Queries),
commit `1a4965ea7dfd9bd0dd846adf7a0e430f68101d12`. Their MIT license is
preserved in `LICENSE.boq`.

Local changes remove the unused ResNet wrapper, allow injecting an already
loaded DINOv2 backbone, correct the zero-unfrozen-block case, and optionally
omit attention maps during descriptor extraction. Parameter names remain
compatible with existing checkpoints; the descriptor-only attention kernels
can differ in floating-point roundoff from the original implementation.

The initial independent AsymVPR implementation in `reproduction/` and its
tests were copied from the user's local `../Bag-of-Queries` project.
`results/training_history.json` records the original file hashes and training
provenance. This project is not the unavailable authors' AsymVPR repository.

The frozen gallery model uses the official BoQ DINOv2-B checkpoint:
https://github.com/amaralibey/Bag-of-Queries/releases/download/v1.0/dinov2_12288.pth

DINOv2 source and pretrained model licenses apply separately; the local
configuration points to the existing DINOv2 checkout. MobileViTv2-1.0 is loaded
through timm's `mobilevitv2_100.cvnets_in1k` implementation and ImageNet weights.
Dataset licenses and access conditions apply to the existing local datasets.

The night audit adapts the user's WORKSPACE geometry and CLIP checks from
AdaptVPR. Its current DINO-only feature and user-fixed decision modules are
audit/features.py and audit/policy.py; the validation receipt binds their hashes. The audit runtime archive contains unmodified source files and original licenses
from DINOv2 (Meta), VisMatch and LightGlue for the calibrated runtime. Its DINOv2,
LightGlue, SuperPoint and CLIP model weights are external dependencies. Their identities and the calibration controls are recorded in
[audit/README.md](audit/README.md). The RobotCar parser snapshot comes from the
user's WeatherVPR project. The Tokyo metadata receipt identifies the NetVLAD
dataset source and archive member.
