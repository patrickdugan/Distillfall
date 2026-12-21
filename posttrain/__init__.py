"""Distillfall resumable post-training pipeline (Floodgates 04E/04F + BPD + optional FUSE + RLVR + EvalMath).

Built on Distillfall @ ebbc76b0e904e846649120636b5915faf6daccec (review branch).
Reuses existing upstream code rather than rebuilding BPD++ under a new name:
  - Floodgates DG-CUDA-04E observer (DataGoblin @ 35dbee7866d937a3fba14cb97337da4fb4bcc8ce)
  - Floodgates DG-CUDA-04F causal steering write path (DataGoblin @ afdf03c1de49e8535688e561f95d2a8ae0671612)
  - FUSE-13 optional residual/cast cache (BPD @ 7a0872632e345501bce81733db30800b2d7079ea, default OFF)
  - DORY-RLT-GPU-04 fixed/sham/RLT controls (BPD @ a258ffab752daf667b44ec1e2f223a21ffae5242)
  - Cyborg #431 visit-interface calibration reference (BPD @ 027cdb3c6185498ea0b33b4b11b318d3e3804eec)
  - Moonshiner minimal-repair queue & append-only receipts (greghavens/moonshiner @ 9443e3e5, Apache-2.0)
  - Dexy's NPU Runners background worker (patrickdugan/Dexys-NPU-Runners @ 78d76835)
  - Aleph SFT/RLVR & PG-RWS-03 receipts (DataGoblin @ f466694b, Distillfall @ de667cca)
"""

__all__ = ["SCHEMA_VERSION"]

SCHEMA_VERSION = "distillfall.posttrain.v1"
