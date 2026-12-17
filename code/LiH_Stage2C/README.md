# Stage 2C | LiH block selection under orbital rotations

Run from this directory in Ubuntu/WSL, Python 3.12 (same numerical dependencies as Stage 2B):
 
    python -m pip install -r requirements.txt
    python stage2c.py smoke
    python report.py stage2c_smoke.zip
    set -o pipefail
    python -u stage2c.py full 2>&1 | tee stage2c_run.log
    python report.py

Smoke tests the machinery only (one geometry, two prefixes, four transforms).
Outputs: stage2c_full.zip and stage2c_run.log. Re-run full to resume, keeping
the same environment and files. For a clean repeat use --output repeat and
python report.py repeat.zip. Do not run concurrent jobs into one directory.
Inputs are bundled, including earlier WSL Hamiltonians. No network access
is needed after installation.

## Protocol

LiH frozen core, 2 active electrons in 10 spatial orbitals, 100 determinants.
All excitation indices are zero based. At 1.595 angstrom group virtual indices
1–4 and 5–9 separately, greedily requiring equal single-sector diagonal entries
and vanishing mutual off-diagonals within 1e-7 Ha. This detects scalar
coordinate blocks, not necessarily physical degeneracies. Complete every
block hit by the original ten seed operators (12 after closure). Only blocks
involving at least one external orbital can be appended.

Doubles blocks comprise Cartesian products of two groups and their transposes.
For every doubles block B, including internal ones, solve
(H_BB - H_00 I) u_B = -H_B0. For each singles group S (both spins), solve
(H_SS - H_00 I) u_S = -H_SD u_D using the concatenated doubles amplitudes.
Direct singles couplings are omitted from scoring, not from the physical
Hamiltonian. Reject gaps below 1e-8 Ha. Rank by descending Euclidean norm
rounded to 12 decimals, then by index list. Under orthogonal changes within
unchanged complete blocks, both the matrix and right side transform together,
so the norm is unchanged in exact arithmetic. This does not establish
invariance of an ordered product of exponentials.

Test all complete prefixes through the first reaching at least 47 operators.
Choose the first with worst absolute error <=1.6 mHa relative to exact
sector diagonalization and maximum gradient infinity norm <=1e-7 over
16 development bonds. This is not a minimum over arbitrary subsets.
At each bond use ascending pool order and the lowest energy of three
deterministic starts, each evaluated by L-BFGS-B then BFGS. Inspect solver
status separately: the pass criterion uses measured gradients, not SciPy
success flags. Starts do not certify global optimality.

Freeze support before generating six additional interpolation points.
Compare against Stage 2B mediated selection at the same cap and at 30.
Rebuild the anchor at three SCF tolerances and separately reselect at
five anchors, transferring indices to the original development grid.
Cap comparisons stop before exceeding the budget; check actual sizes.
Test eight single-pair rotations and 100 seeded simultaneous orthogonal
transformations (including possible reflections). Reoptimize only the
eight fixed and first four random cases, using the same transformation
across all 16 bonds. Compare support and full ranking separately from energy.

## Archive

freeze.json records selection and transforms. sweep.json, test.json,
sensitivity.json and rotations.json contain comparisons. fit_*.json stores
unique matrix/support fits with starts, gradients, spin and optimizer messages.
stats.json counts warnings for lowest-energy fits. environment.json records
versions and hashes. new.npz and audit.json describe the six new systems.
report.py checks archive integrity and consistency with recorded fits; it
does not independently recompute the quantum chemistry. This is exploratory
single-molecule evidence, not a preregistered or cross-system benchmark.
