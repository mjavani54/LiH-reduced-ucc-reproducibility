# Stage 3A | Same membership, different factor order

From the extracted directory on Ubuntu/WSL with Python 3.12:

    python -m pip install numpy==2.3.5 scipy==1.17.0
    python stage3a.py smoke 2
    python report.py stage3a_smoke.zip
    set -o pipefail
    python -u stage3a.py full 4 2>&1 | tee stage3a_run.log
    python report.py 2>&1 | tee stage3a_report.log

Outputs: stage3a_full.zip and both logs. The final integer specifies CPU workers.
Start with 2 if CPU resources are limited. No GPU, QPU or PySCF required.
Full may take several minutes or longer. Repeat the full command unchanged
to resume. Use fresh directories for independent runs. Never run two jobs
in the same output directory. Smoke uses one start and limited cases.
report.py accepts a raw results zip as its only argument; use on trusted
archives only. It creates or replaces full_orders.csv and full_summary.csv
in this directory (smoke_ prefix for smoke). Do not run the reference ZIP
as an input to stage3a.py.

## Design

Partner-47 comes from the archived phase7d support. Compare against the
three corresponding ADAPT selections, after asserting equal membership
and reconstructing archived energies. LiH38 is the stage 2D-2 A38 frozen
support; there is no matched ADAPT sequence for it. H4 and BeH2 use each
geometry's actual final Stage 2D-3 ADAPT support, NOT the Stage 2D-4
symmetry screen. These are fixed-sector classical simulations. No new
integrals, adaptive searches, support selection or quantum measurements.

Orders are application order, first listed generator first. Each same-set
comparison uses ascending, descending, two repeatable permutations and,
when available, the recorded ADAPT sequence. Compare reoptimizations
from consistent starts, not ADAPT's sequential warm-start trajectory.
For each ascending support, fix zero then two normal vectors (sigma 0.1)
using the original LiH main-benchmark seed rule 20261012 + round(1000 R)
+ support size. Two further normal vectors (sigma 0.35) stress initialization.
Permute each vector by operator ID, not by position. Use the same five-start
scheme for four electrons; this is a new controlled test, not a recreation
of their prior solver settings. Fit with L-BFGS-B then BFGS, retaining
the lower energy per start and lowest energy over starts. All outcomes
include solver status, gradients, parameters and function-call counts.
Best found does not imply a global minimum. Check gradients separately
from solver status, using 1e-7 as a diagnostic threshold.

## Reading the files

The raw archive has one JSON per case/order plus protocol.json with all
ordered IDs, initial vectors, input hashes, exact energies, gaps, and archived
energy checks. The log contains progress, not full precision output.
The report replays all fits and recomputes sector ground states.
Summary columns: range_mHa is the range across best energies for all tested
orders; adapt_minus_ascending_Ha uses only those two orders after refitting.
Optimized infidelity is 1-|<ascending|adapt>|^2, probe infidelity uses
identical unoptimized amplitudes (normal sigma 0.1, seed 719, remapped).
Worst infidelity uses ascending as reference. State comparisons below
roughly 1e-14 are close to floating point resolution. In orders.csv,
spread_Ha includes all starts; improvement_extra_Ha is best of first three
minus best of five. archived_E is the energy reconstructed from original
parameters where available. Compare like units (1 Ha = 1000 mHa).

fermion.py uses signed determinant rotations adapted from the project's
h4_transfer_validation.py. LiH: 1 alpha, 1 beta, ten spatial orbitals.
Linear H4 and frozen-core BeH2: two alpha, two beta, four and six spatial
orbitals respectively. This analysis does not depend on H4 ranking gaps.
