# Electronic supplementary data and code | Mohammad H. Javani
When excitation screening misses useful singles: a study of factorized unitary coupled cluster in LiH, H₄ and BeH₂


## Verify the published calculations from saved records

Extract revised_manuscript_code.zip into a new directory. Keep the ZIPs in
upload/ compressed. Open a terminal in the directory containing this README.
Use Python 3.10 or newer. On Linux, WSL or macOS:

    python3 verify_records.py
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install numpy matplotlib
    python replay.py
    python extract5c.py
    python Stage5C_figures/plot.py

The first command checks SHA-256 digests and selected numerical relationships
using the standard library. Run it before regenerating files. The installation
step requires access to packages; the checks themselves run offline.

The independent NumPy replay constructs determinant rotations from recorded
operators and evaluates energies using saved angles and Hamiltonians.
It checks 42 direct-screening, 543 frozen-support and interaction, 640 H4,
2560 BeH2 and 385 order records. A pass requires 4,170 energies and a maximum
absolute difference below 1e-10 Ha in each group. This does not repeat SCF,
optimization, timing or compilation, or certify a global minimum.

The final two commands regenerate six numerical CSVs and sources.csv, then
Figures 1-4 in PNG, PDF and SVG under Stage5C_figures/. These commands
overwrite working copies. Keep the distributed ZIP unchanged.

## Repeating the calculations

Each code subdirectory is a self-contained working directory. Follow its README and install the stated dependencies in a separate clean environment. Use the full mode, not smoke, for scientific results. Keep reruns separate from upload/ (original run records). Python 3.12 examples in individual guides are distinct from the recorded environment. No upload or transfer is required. The recorded runs used Linux under WSL with Python 3.14.6; consult environment.json or protocol.json inside each result ZIP for versions and hashes. For compilation use the supplied 3.14.6 script and both Qiskit environments. This is not a single shared environment. Do not infer identical timings across hosts or identical solutions in near ties. Several steps bundle frozen upstream inputs; rerunning an upstream step does not replace them automatically.

## Map from results to files
- Figure 1a: code/LiH_Stage1 → upload/results_full.zip. summary.json keys 0 and 2. Rankings use the identical Hamiltonian for optimization. Historical source commit 044a7ea69fb648b500348b2328859611edde4a13 in https://github.com/mjavani54/LiH-reduced-ucc-reproducibility.
- Rotation and cap checks: LiH_Stage2C → stage2c_full.zip. Anchor development: LiH_Stage2D1 → stage2d1_full.zip. These are development records, not additional validation cases.
- Figures 1b and 2: LiH_Stage2D2 → stage2d2_full.zip. results.json A38/B40 and mechanism. In interaction.csv mask 0 = common support; 4 adds the eight-factor block, 8 the pair {62,94}, 12 both. Within each background add 1 for S and 2 for D. Energies in JSON are Ha; plotted errors in CSV are mHa. Distances are Å.
- Figure 3: Stage2D3 → stage2d3_full.zip (full reference); Stage2D4 → stage2d4_full.zip (subsets, errors in mHa). RMS prefixes are mask lists in protocol.json. H4 violates the positive-gap screen. Exploratory records are not confirmatory results.
- Order controls: Stage3A → stage3a_full.zip. Run report.py on that ZIP from its code directory to regenerate the overlap and order tables.
- Cost: Stage3B → stage3b_full.zip. Add setup once per repeat for fixed selection. Use the median of totals over repeats, not a sum of per-geometry medians. ADAPT crossings are retrospective.
- Figure 4: Stage3C_Py3146 → Stage3C_WSL_results.zip. Use full_*_paired.csv for matched comparisons, full_*_raw.csv for CX and depth, ladder_* for the alternative synthesis. Each topology/version/threshold at level 3 has 8 LiH geometries × 3 seeds. Comparisons share geometries.
 
Input snapshots and legacy controls are retained for provenance. No credentials, quantum hardware, or hardware measurements are needed. See the supplied licence files for source terms.

## Provenance

This release adds an independent replay adapted to read extracted files.
The calculation programs, frozen inputs and nine result ZIPs are unchanged
from the Stage 5E supplement (original archive SHA-256: 89cefecccc0b6697e5c198ee2378d5aff9258808897b83c001ce47874ac6d090).
The historical repository had a truncated lih_reference_failure_diagnostics.py.
The bundled working copy is a reconstruction, not a byte-identical recovery
of the original historical source. Use the bundled versions for these runs.
Internal stage names identify experiments; they do not require downloading
earlier releases. This archive focuses on the revised manuscript, not every
exploratory script used during development.
