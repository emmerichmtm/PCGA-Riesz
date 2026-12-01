"""Tighten the continuous energy intervals for the archived five and eight."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from check_points import contains, energy
from continuous_bound import certify, verify_witness

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {5: ("five", "certified_lower_exact"), 8: ("eight", "geometric_lower_exact")}


def reference_interval(k, verify_only):
    name, lower_field = ARCHIVES[k]
    mesh_path = ROOT / "reference" / "data" / f"{name}-triangles.json"
    certificate_path = mesh_path.with_name(f"{name}-epas-certificate.json")
    archived = json.loads(certificate_path.read_text())
    mesh = json.loads(mesh_path.read_text(), parse_float=F, parse_int=F)
    points = [tuple(map(F, point)) for point in archived["refined_points_exact"]]
    if len(set(points)) != k or not all(any(contains(t,p) for t in mesh) for p in points):
        raise ValueError(f"Unexpected or infeasible archived sites for {k}")
    upper = energy(points)
    reduced = F(archived["exact_reduced_energy"])
    original_lower = F(archived[lower_field])
    if upper != F(archived["exact_refined_energy"]):
        raise ValueError(f"Archived energy and coordinates disagree for {k}")

    output = ROOT / "data" / f"digit-{k}-supplement.json"
    if verify_only:
        supplement = json.loads(output.read_text())
        proof = supplement["continuous_proof"]
    else:
        _, proof = certify(mesh,k,upper)

    # The independently verified lower bound uses U to bound possible pair
    # distances at an optimum. The exact reduced solve still meets epsilon=1.
    checked = verify_witness(mesh,k,upper,proof["kernel_witness"])
    if checked != F(proof["lower_exact"]) or not 0 < original_lower < checked <= upper <= reduced <= 2*checked:
        raise ValueError(f"Supplementary interval failed its exact check for {k}")
    result = {
        "k": k,
        "method": "Supplementary continuous certificate for an archived refined placement",
        "coordinate_frame": "upright working crop with three units per original photograph pixel",
        "mesh": mesh_path.relative_to(ROOT).as_posix(),
        "mesh_sha256": sha256(mesh_path.read_bytes()).hexdigest(),
        "original_certificate": certificate_path.relative_to(ROOT).as_posix(),
        "original_certificate_sha256": sha256(certificate_path.read_bytes()).hexdigest(),
        "original_lower_field": lower_field,
        "original_lower_exact": str(original_lower),
        "original_ratio_exact": str(upper/original_lower),
        "reduced_energy_exact": str(reduced),
        "feasible_incumbent": "archived exact refined energy",
        "refined_energy_exact": str(upper),
        "lower_exact": str(checked),
        "lower": float(checked),
        "ratio_exact": str(upper/checked),
        "ratio": float(upper/checked),
        "continuous_proof": proof,
    }
    if verify_only:
        if result != supplement:
            raise ValueError(f"Saved supplementary certificate disagrees for {k}")
    else:
        output.write_text(json.dumps(result, indent=2) + "\n")
    return float(upper/checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="check the saved rational witnesses without fitting new weights")
    options = parser.parse_args()
    for k in ARCHIVES:
        print(f"Digit {k}, refined energy / continuous lower bound = {reference_interval(k,options.verify_only):.12f}")


if __name__ == "__main__":
    main()
