# PCGA-Riesz

**Parameterized Complexity and Geometric Approximation of Riesz Energy Subset Selection**  
Michael Emmerich and Soumen Atta · Faculty of Information Technology, University of Jyväskylä, Finland

The **2 December 2026 arXiv revision** has **38 pages including appendices and seven figures**. It brings the named-author manuscript up to date with the latest checked paper, including the complete proofs, continuous numeral-domain experiment, individual certificates, and reproducibility instructions. Michael Emmerich and Soumen Atta are both affiliated with the Faculty of Information Technology, University of Jyväskylä, Finland.

[Read the current PDF](main_arxiv_v2.pdf) · [LaTeX source](main_arxiv_v2.tex) · [Complete reproducibility ZIP](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v2/riesz-reproducibility-v2.zip) · [arXiv source ZIP](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v2/arxiv-source-v2.zip) · [Release notes](https://github.com/emmerichmtm/PCGA-Riesz/releases/tag/arxiv-v2) · [arXiv record](https://arxiv.org/abs/2611.13600)

The latest anonymous SoCG version remains available separately: [PDF](main-socg-v5-anonymous.pdf) · [LaTeX](main-socg-v5-anonymous.tex). It has 39 pages and 462 counted main-text lines (468 including the AI statement). The arXiv revision has the same mathematical content, in A4 12-point PRIMEarxiv format.

The self-contained [`numerals/`](numerals/) folder contains the frozen polygonal domains, all 55 sites, rational certificates, solver and verification code, and gallery assets. The other studies retain their existing replay in [`anc/`](anc/). [Checksums of the current paper and reproducibility files](arxiv-v2-SHA256SUMS.txt)

![Computed inverse-square placements on the ten numeral domains](numerals/figures/gallery-preview.png)

The domains are filled triangle unions: sites may lie anywhere in the domain, including its boundary. The numeral k contains k sites. Disk centres denote locations; display scales differ. The completed outline of the six is part of the frozen input.

The earlier 35-page arXiv manuscript and its data remain available: [PDF](main_arxiv_v1.pdf) · [LaTeX](main_arxiv_v1.tex) · [arXiv submission release](https://github.com/emmerichmtm/PCGA-Riesz/releases/tag/arxiv-submission-8351874-r1) · [Original experimental data release](https://github.com/emmerichmtm/PCGA-Riesz/releases/tag/arxiv-v1).

## Reproduce the results

From the repository root, with Python 3.12 and NumPy, run

```sh
python -m pip install -r requirements.txt
python anc/reproduce.py --swiss
```

This command rebuilds the benchmark summaries and fixed-input grids, checks the geometric examples, and reruns both reduced Swiss searches and the independent full-input search. The hybrid grid should retain **706 of 5,403 sites**. Eight within-cell replacements recover the full optimum. The Swiss search needs about 1 GB of free memory. Use `python anc/reproduce.py` for the shorter replay. Both commands work offline once NumPy is installed.

## Continuous numeral study

Use a separate Python 3.12 environment for the numeral dependencies. From the repository root:

```sh
python -m pip install -r numerals/requirements.txt
cd numerals
python verify_numerals.py
python scripts/gallery.py
```

The checker verifies file integrity, triangle meshes, all 55 feasible sites, exact energies and refinement logs, and the continuous lower bounds. It certifies the following relative energy gaps: 1 (exact), 2 (exact), 3 (exact), 4 (at most 0.000101%), 5 (10.02%), 6 (5.97%), 7 (11.78%), 8 (10.24%), 9 (9.31%), and 10 (11.31%). Every positive percentage is an upper bound rounded upward. The four-site run uses an independently computed good placement as a witness. These bounds concern energy on the stored domains, not positional error or tracing accuracy.

The full reference grids were solved for k = 2 through 8. For 9 and 10 only 64 coarser-grid witnesses were searched; independent continuous bounds certify those runs. `verify_numerals.py` checks the resulting intervals without rerunning every discrete subset search. The [numeral README](numerals/README.md) provides the longer search commands and compiler requirements. Its directory can be copied and run independently of the rest of the repository. The author reports completion within roughly five minutes per complete numeral run on a Lenovo Legion 5 with a Ryzen 7 5800H and 16 GB RAM. These are informal CPU timings, without archived per-run timing logs; the Python drivers also use a native C++/OpenMP search.

The [single complete ZIP](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v2/riesz-reproducibility-v2.zip) contains the paper PDF and source, the existing experiments in their manuscript directory layout, and this numeral study. No additional archive is required for replay; the large benchmark-array caches linked below remain optional.

## Data by experiment

| Experiment | Inputs | Recorded results |
| --- | --- | --- |
| Numeral domains, Fig. 3 and Appendix F | [Frozen domains and certificates](numerals/data/) · [Inputs for 5, 8 and 10](numerals/reference/data/) | [Certificate verifier](numerals/verify_numerals.py) · [Gallery PDF](numerals/figures/gallery-1-to-10.pdf) · [Protocol](numerals/README.md) |
| Swiss facilities, Fig. 1 | [5,403 sites in CSV](anc/swiss-candidate-sites.csv) · [1,801 seed sites](anc/swiss-baseline-1801.csv) · [map outline](anc/swiss-boundary-lv95.json) | [Exact energies, selected sites and refinement steps](anc/swiss-dense-results.json) · [data provenance](anc/swiss-guide.md) |
| Scale and refinement | [141 point arrays, up to one million sites](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v1/scale-points.npz) · [configurations](anc/scale-configs.json) | [156 run records](anc/scale.jsonl) · [full logs with all representative indices](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v1/raw-scale.jsonl.gz) |
| Paired certificate comparison, Fig. 2 | [99 point arrays](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v1/paired-points.npz) · [configurations](anc/paired-configs.json) | [114 comparisons of five methods](anc/paired.jsonl) · [full logs with all representative indices](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v1/raw-paired.jsonl.gz) |
| Varying cardinality on fixed sites, Table 8 | [Six frozen arrays in JSON](anc/fixed-input-points.json) | [171 grids, completed solves and timeouts](anc/fixed-input-runs.json) · [all 171 representative lists](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v1/fixed-grid-representatives.jsonl.gz) |
| Validation and occupancy | [Validation and fixed-input arrays](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v1/validation-and-fixed-points.npz) · [input index](anc/points-index.csv) | [Validation](anc/validation.json) · [grid occupancy](anc/occupancy.json) · [geometric checks](anc/geometry-checks-v3.json) |
| Worked examples, Appendix C | [Five of ten](anc/epas_gallery_input.json) · [100 spread sites](anc/epas_100_input.json) · [100 clustered sites](anc/compressed_hundred_v2.json) | [Ten-site walkthrough](anc/epas_gallery_results.json) · [100-site walkthrough](anc/epas_100_results.json) |

The [point index](anc/points-index.csv) maps each benchmark case to its archive, array key, coordinate denominator and SHA-256 hash. Cases that share the same ordered sites can reuse an array. Each NumPy array stores two integer coordinate numerators per row. For example, after downloading `scale-points.npz`, read the first scale input with

```python
import numpy as np

with np.load("scale-points.npz", allow_pickle=False) as inputs:
    xy = inputs["v3-half-000"].astype(np.float64) / 2**20
```

The recorded input hashes use the integer numerators in row order as little-endian signed 64-bit integers. The Switzerland CSV uses integer metres in the Swiss LV95 projection (EPSG:2056). Its candidates are artificial locations displaced from registered addresses. The data-generation record gives the seed, source hashes and minimum distance from registered coordinates. Geodata © Federal Office of Topography swisstopo. [Generation record](anc/swiss-generation.json) · [Official directory of building addresses](https://www.swisstopo.admin.ch/en/official-directory-of-building-addresses) · [January 2026 boundary edition](https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.swissboundaries3d/items/swissboundaries3d_2026-01) · [Geodata terms](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices)

## Build the paper or rerun a study

For the current arXiv revision, run from the repository root:

```sh
pdflatex -interaction=nonstopmode -halt-on-error main_arxiv_v2.tex
bibtex main_arxiv_v2
pdflatex -interaction=nonstopmode -halt-on-error main_arxiv_v2.tex
pdflatex -interaction=nonstopmode -halt-on-error main_arxiv_v2.tex
```

Alternatively use `latexmk -pdf main_arxiv_v2.tex`. Keep `references.bib`,
`plainurl.bst`, `PRIMEarxiv.sty`, and `numerals-gallery-v5.pdf` alongside the source.
The compiled `.bbl` and arXiv `00README.json` are included. Figures other than the
numeral gallery are inline; no shell escape is needed. [Style attribution](style-notices.txt)

For the anonymous SoCG version, use the same four commands with the job name
`main-socg-v5-anonymous`. Its unmodified SoCG and LIPIcs classes, supporting assets
and [class licence](LICENSE-LIPIcs.md) are included.

The `anc/` directory retains the existing discrete-study code and records. To work with the individual commands and paths printed in the arXiv manuscript’s Appendix H, export them to a new directory beside the checkout. This also checks the archived file hashes.

```sh
python anc/reproduce.py --export ../riesz-paper
cd ../riesz-paper/anc/benchmarks
python code/fixed_inputs.py --check
```

The [complete reproducibility ZIP](https://github.com/emmerichmtm/PCGA-Riesz/releases/download/arxiv-v2/riesz-reproducibility-v2.zip) supplies these studies in their manuscript directory layout, the separate `numerals/` folder, and the current paper in `paper/`. The smaller arXiv source ZIP contains the typesetting sources and a pointer to this release. The [benchmark guide](anc/benchmarks-guide.md) gives the commands for fresh timed runs. Wall-clock results can vary by machine. To recreate the downloadable coordinate arrays from the published generators, run `python anc/export_points.py ../riesz-points` in the checkout. [Experimental release checksums](anc/release-SHA256SUMS.txt)
