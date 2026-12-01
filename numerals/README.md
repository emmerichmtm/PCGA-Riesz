# Continuous numeral experiment

Anonymous companion data and code for Figure 3 and Appendix F of
*Parameterized Complexity and Geometric Approximation of Riesz Energy Subset Selection*.
Section and figure numbers may change; the source labels are `fig:numerals` and
`app:numerals`.

## Numerical inputs and scope

The inputs are the frozen rational triangle unions in `data/digit-*-triangles.json`
and `reference/data/{five,eight,ten}-triangles.json`. All their points are feasible;
this is continuous optimization, not selection from mesh vertices. Exact returned
coordinates, energies, search scope, and lower-bound witnesses are in the adjacent
certificate JSON files. The six is a completed outline; its guarantee applies to
that stored polygon, not an unknown photographed shape. The ten is disconnected.

All nontrivial runs use s=2 and epsilon=1. The reference grids were solved for
numerals 2 through 8. For 9 and 10 only 64 coarser-grid witnesses were searched;
independent lower bounds certify these runs. Refinement tests finite feasible
candidate pools with exact decreasing energy. It does not certify continuum local
optimality. The reported gaps bound energy relative to the global continuous
minimum, not distance to an optimal configuration. The one-site problem is trivial.

The improved bounds for 5 and 8 are in `data/digit-{5,8}-supplement.json`.
Coordinates for 5 and 8 use three working units per original pixel. Scale-free
energy ratios are unaffected. `scripts/check_points.py` verifies conversions.

## Hardware and informal runtimes

The reported runs used a Lenovo Legion 5 15ACH6H with an AMD Ryzen 7 5800H
(eight cores, sixteen logical processors), 16 GB RAM and Windows 11 Home.
The Python drivers invoke a CPU-based C++17/OpenMP subset search.
The author reports that each complete numeral run finished within roughly five
minutes, often substantially sooner. These are informal wall-clock observations,
not controlled benchmark measurements; no per-run timing logs were archived.
The energy certificates and their verification do not depend on these observations.

## Verify the reported intervals

Use Python 3.12. The original dependency pins are in `requirements.txt`; the
verification was also checked with NumPy 1.26.4, SciPy 1.14.1, Matplotlib 3.8.3,
and Pillow 10.2.0. After installing dependencies, run from this directory:

```
python verify_numerals.py
```

This verifies SHA-256 integrity, mesh consistency, all 55 sites, exact energies and
sweep logs, the one-site centroid, two-site diameter, the boundary-triple proof for
3, the triangle-product certificate for 4, and the continuous kernel lower bounds
for 5 through 10. It does not rerun every discrete branch-and-bound search.
Those longer searches are reproducible separately:

```
python scripts/solve_digits.py 2 3 4 6 7 9
python reference/scripts/five_epas.py
python reference/scripts/eight_epas.py
python reference/scripts/ten_epas.py
python scripts/check_reference_bounds.py --verify-only
```

These commands require a C++17 compiler supporting 128-bit integers (GCC or
Clang); set CXX if needed. OMP_NUM_THREADS controls native search parallelism.
The full eight-site solve and the ten-site auxiliary box certificate can be
substantial. Run on a working copy: solver commands overwrite result records.
Hash checks refer to the supplied records, not newly generated ones.

## Regenerate the picture

```
python scripts/gallery.py
```

The output is `figures/gallery-1-to-10.pdf`. It draws the exact returned positions
on the stored triangulations, registered to the cleaned numeral artwork. The
disk centres, not disk boundaries, specify sites. Display scales differ between
panels. The source photograph and cleaned crops are included only to reproduce
the display; frozen triangle lists determine every numerical computation.
