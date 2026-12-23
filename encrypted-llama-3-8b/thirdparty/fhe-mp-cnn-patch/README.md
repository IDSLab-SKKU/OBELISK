# fhe-mp-cnn-patch/

This project's changes to the vendored CKKS bootstrapping (`../fhe-mp-cnn/`, never edited), with the same override rule as `../phantom-fhe-patch/`.

Files replaced:

- `source/bootstrapping/Bootstrapper.{cu,cuh}`: the bootstrapping driver, adapted to this project's parameter sets; its ModRaise runs under the ephemeral sparse secret when `OBELISK_SSE=1`.
- `source/bootstrapping/ModularReducer.{cu,cuh}`, `RemezCos.cuh`, `RemezArcsin.cuh`, `common/Remez.cuh`, `common/Polynomial.cuh`: the modular-reduction step and its polynomials.
- `source/ckks_evaluator_parallel.{cu,cuh}`: the evaluator wrapper the bootstrapping calls.
