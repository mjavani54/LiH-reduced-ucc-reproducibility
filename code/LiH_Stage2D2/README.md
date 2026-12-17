# Stage 2D-2 | Frozen LiH comparison and block diagnostics

Ubuntu/WSL, Python 3.12. In this directory run:

    python -m pip install -r requirements.txt
    python stage2d2.py smoke
    python report.py stage2d2_smoke.zip
    set -o pipefail
    python -u stage2d2.py full 2>&1 | tee stage2d2_run.log
    python report.py

Outputs: stage2d2_full.zip and stage2d2_run.log. Resume by repeating full
unchanged, or use --output repeat and python report.py repeat.zip for a new
run. Never run concurrent jobs in the same output directory. Smoke only
uses old geometries. No separate Stage 2D-1 download is required.

## Design

The top-level freeze.json is the prior WSL Stage 2D-1 selection record.
The output freeze.json is a separate, hashed plan saved before building new
Hamiltonians. A38 = RMS at 2.1, 2.5, 3.0 angstrom (also maximum); B40 =
single 1.595 angstrom. Compare their worst absolute errors vs exact sector
diagonalization on eight additional interpolation geometries only. Refit
parameters, never change operators. No preregistration or independent molecule.

Mechanism grid: 1.4, 1.595, 2.1, 2.5, 3.0 angstrom. drop_i removes
block i of the output freeze.json blocks array from A38, including seed
blocks. Blocks collect the same unordered virtual group labels, including
spin partners. mix_n adds a subset to the shared 32 operators: add 1 for
[4,13], 2 for [22,54], 4 for [32,33,41,42,64,65,73,74], 8 for [62,94].
Thus mix_11=A38, mix_4=B40. All 16 combinations are diagnostic and can
exceed the 40-operator cap. Compare energies at the same geometry before
interpreting effects. Repeated supports reuse identical fits.

Frozen-core 2e/10o LiH, ascending zero-based pool indices. Three deterministic
starts, L-BFGS-B followed by BFGS; use the lowest recorded energy. Joint
pass: maximum absolute energy error <=1.6 mHa and gradient infinity norm
<=1e-7. Inspect solver flags separately. Starts cannot certify global minima.
results.json stores errors in Ha; exact.json stores exact eigenvectors and
sums of squared coefficients for reference-excited determinants by block.
These weights are representation-dependent diagnostics, not energy shares.
Single generators act on more determinants than the reference. matrices.npz
contains all matrices. report.py reconstructs best-fit states and energies,
checks stored gradients against run records, and checks ground-state weights.
It does not independently regenerate integrals or prove orbital continuity.
