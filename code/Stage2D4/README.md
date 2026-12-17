# Stage 2D-4 | Symmetry filtering and restricted operator budgets

Use Ubuntu/WSL and Python 3.12. Only NumPy and SciPy are needed. From here:

    python -m pip install numpy==2.3.5 scipy==1.17.0
    python stage2d4.py smoke 2
    python report.py stage2d4_smoke.zip
    set -o pipefail
    python -u stage2d4.py full 4 2>&1 | tee stage2d4_run.log
    python report.py 2>&1 | tee stage2d4_report.log

The final integer is CPU workers (use 1–4 on a laptop). No GPU or QPU.
Run from a Linux directory for faster checkpoint I/O. Resume the same command
without changing code or environment. Do not launch concurrent runs into
the same directory. Use a fresh extraction if the environment changes.
Smoke is one geometry per molecule and a partial set of masks, not evidence.
Outputs: stage2d4_full.zip and both logs. The results ZIP contains raw checkpoints;
report.py regenerates full_fits.csv, full_controls.csv and full_ranking.csv.
To replay a separate reference ZIP, pass its absolute path to report.py.
The CSV files in this script directory are regenerated on each report.

## Inputs and comparison

Frozen Stage 2D-3 WSL inputs: stage2d3_full.zip and exploratory_full.json.
These include Hamiltonians, orbital audits, exact energies and archived
full-pool, ADAPT and earlier reduced fits. No integral regeneration or
new adaptive run. stage2d3.py is provenance, not a prerequisite to run;
do not run it here as its output name overlaps the bundled input. Its
original requirements are included. fermion.py implements signed rotations.

Linear STO-3G H4 (4e4o) and BeH2 (4e6o, Be core frozen), 2 alpha and 2 beta.
Reuse all five test geometries per system: retrospective diagnostics, not
independent confirmation. The three-anchor H4 scores include a negative
shifted gap at 1.9 angstrom, so that ranking remains diagnostic. Its first
anchor and the symmetry-only test do not need the negative-gap extension.

Use the Abelian D2h subgroup labels of the recorded linear orbitals.
For these specific labels (0,5,6,7) compute each determinant's irrep by XOR.
Retain generators that preserve the label on every nonzero matrix element.
Check that each supplied Hamiltonian couples sectors by less than 1e-9 Ha.
This is not a claim of full continuous rotational or spin adaptation.
Restrict each original spatial block to its allowed members. Preserve
nonempty groups as units. The RMS and first-anchor rules inherit the original
block scores, not scores recomputed in a new basis. At each complete prefix
compare to every subset of those units with exactly the same operator count.
A uniform draw over these masks is the random comparator. It is not uniform
over all individual excitation subsets or over permutations. A mask includes
block j when bit j is set (zero based); see protocol.json in the output.

Full enumeration: 127 H4 and 511 BeH2 masks. Ascending pool order; three
deterministic BFGS starts (zero and opposite seeded vectors), lowest observed
energy. No certificate of global optimality. Report solver flags and gradient
separately; threshold 1e-7 for gradient diagnostics. Primary rank: 1 plus
number strictly better in maximum error against sector FCI over all five
geometries (tie tolerance 1e-6 mHa). Also report max excess over full, chemical
accuracy counts (<=1.6 mHa), and ADAPT at the matched count in its own order.
ADAPT uses one warm start per step and no repeats. A different order can
change the energy. The first chemical crossing is retrospective; number of
objective calls is not hardware cost. The archived 22-operator result is
exploratory, not the same as the new symmetry-restricted ranking.

The report verifies input hashes, reconstructs each new lowest-energy state
and gradient, and checks all required masks. Exhaustive ranks are descriptive,
not p-values. Selecting the best mask from these results uses test energies.
