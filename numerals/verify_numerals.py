"""Verify stored continuous energy intervals without repeating subset search."""
import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'reference/scripts')]
from check_points import run, read_result
from three_global import verify as three_verify
from four_bound import warm_start
from continuous_bound import verify_witness
from check_reference_bounds import reference_interval
from five_epas import cell_representatives
from ten_continuous_bound import verify as ten_verify


def main():
    manifest = ROOT/'SHA256SUMS'
    if manifest.exists():
        for line in manifest.read_text(encoding='utf-8').splitlines():
            digest, name = line.split('  ', 1)
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
        print('SHA-256 integrity: passed', flush=True)
    run()
    for k in range(2, 11):
        mesh, points, c = read_result(k)
        mesh = tuple(tuple(tuple(p) for p in tri) for tri in mesh)
        u, v = F(c['exact_refined_energy']), F(c['exact_reduced_energy'])
        if k == 2:
            lower = u  # run() independently checked the mesh diameter.
        elif k == 3:
            lower, detail = three_verify(mesh, u)
            assert detail == c['continuous_proofs']['boundary_segment_proof']
        elif k == 4:
            sites, lower, detail = warm_start(mesh)
            assert detail == c['continuous_proofs']['triangle_product_proof']
        elif k in (5,8):
            reference_interval(k, True)
            lower = F(json.loads((ROOT/f'data/digit-{k}-supplement.json').read_text())['lower_exact'])
        elif k == 10:
            h = F(c['reference_grid_width'])
            fine = cell_representatives(mesh, h)
            assert len(fine) == c['reference_witnesses']
            lower, detail = ten_verify(mesh, fine, h, v)
            assert detail == c['continuous_kernel_proof']
        else:
            proof = c['continuous_proofs']['continuous_bound']
            lower = verify_witness(mesh, k, u, proof['kernel_witness'])
            assert lower == F(proof['lower_exact'])
        expected = lower if k in (5,8) else F(c['continuous_lower_exact'])
        assert lower == expected and 0 < lower <= u <= v <= 2*lower, k
        print(f'{k}: verified continuous excess <= {float(100*(u/lower-1)):.9f}%; '
              f'refinement gain {float(100*(v-u)/v):.6f}%', flush=True)
    print('All ten numeral intervals verified.', flush=True)


if __name__ == '__main__':
    main()
