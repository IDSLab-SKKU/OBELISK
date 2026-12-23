# FHE-MP-CNN (OBELISK port)

CKKS bootstrapping subsystem. The algorithm comes from
[snu-ccl/FHE-MP-CNN](https://github.com/snu-ccl/FHE-MP-CNN) (SEAL, CPU); the
code here is a GPU port of it to phantom-fhe/CUDA with OBELISK's
patches folded in — a **single tree**, no overlay mechanism, edit in place.

## Provenance

| Layer | Source |
|---|---|
| git base | snu-ccl upstream HEAD `a752630b` — the algorithm lineage. The SEAL/CPU code itself is unusable here and was removed from the tree |
| GPU port | phantom/CUDA rewrite of Bootstrapper / ModularReducer / RemezCos·Arcsin / MinicompFunc (common) / the Evaluator wrapper, from [MOAI_GPU](https://github.com/dtc2025ag/MOAI_GPU) (MIT, `../../LICENSE-MOAI`) |
| OBELISK patches | evaluator header instrumentation and related overrides |

Unlike the phantom-fhe port there is no file-level common ancestor with
upstream (SEAL → CUDA is a rewrite), so this was a **replacement commit** on
top of the upstream history rather than a merge. The CNN demo's weights, test
files, and applications are gone — OBELISK consumes only the bootstrap library.

## Dependencies and use

- Requires the `Phantom` target (add the phantom-fhe subdirectory first)
- System NTL and GMP (`libntl-dev`, `libgmp-dev`; for a local install, set the
  `-DFHE_MP_CNN_NTL_*` / `-DFHE_MP_CNN_GMP_*` cache variables)
- OBELISK calls into this only through the `server/1_blocks/bts/` adapter —
  blocks and pipeline code never reach it directly

## Notes

- The bootstrap precompute is **pinned to the 35-prime / total_level = 29 chain
  layout and the logp = 46 / logq = 51 scales**. Changing the CKKS parameters
  leads to range divergence or a scale mismatch.

## License

**The upstream repository publishes no license file and states no license
terms**, so the conditions for reuse of its original code are not formally
established (checked 2026-08: no LICENSE at snu-ccl/FHE-MP-CNN, and no
license shown on the repository page). snu-ccl/FHE-MP-CNN is itself a fork of
Microsoft SEAL, which is MIT.

This tree is redistributed on the understanding that the work is published
academic software. The algorithm and the reference implementation are the
authors' (Lee et al., "Low-Complexity Deep Convolutional Neural Networks on
Fully Homomorphic Encryption Using Multiplexed Parallel Convolutions"); no
ownership of their contribution is claimed here, and the port exists to
reproduce published results. If you intend to use this component beyond
research reproduction, contact the upstream authors for terms.
