"""Read-only audit of final physics using Kronecker operators and SciPy EVR.

These are the same registered points, not new experimental data. No snapshots
are generated and no fitting/training occurs. Original arrays stay untouched.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.linalg import eigh
from quantum_latent.protocol import write_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kron_at(site, operator):
    value = np.array([[1.]])
    for position in reversed(range(8)):
        value = np.kron(value, operator if position == site else np.eye(2))
    return value


def main():
    start = time.perf_counter()
    source = ROOT / 'data/final-stage7-20261101/arrays.npz'
    before = sha(source)
    with np.load(source, allow_pickle=False) as bank:
        a = {key: bank[key] for key in bank.files}
    protocol = json.loads((ROOT / 'work/stage4-frozen-v1.0/protocol-v1.0.json').read_text())
    coordinates = {(-1., p['j2'], p['h']) for p in protocol['data']['final']['points']}
    assert set(map(tuple, a['parameters'])) == coordinates and len(coordinates) == len(a['parameters']) == 36
    z = [kron_at(site, np.diag([1., -1.])) for site in range(8)]
    x = [kron_at(site, np.array([[0., 1.], [1., 0.]])) for site in range(8)]
    nn = sum(z[i] @ z[(i + 1) % 8] for i in range(8))
    nnn = sum(z[i] @ z[(i + 2) % 8] for i in range(8))
    field = sum(x)
    magnetization = sum(z) / 8
    observables = np.column_stack((np.diag(nn) / 8, np.diag(nnn) / 8,
                                   np.diag(magnetization @ magnetization)))
    maxima = dict(energy=0., gap=0., probabilities=0., targets=0., residual=0.)
    for row, (j1, j2, h) in enumerate(a['parameters']):
        matrix = j1 * nn + j2 * nnn + h * field
        energies, states = eigh(matrix, subset_by_index=[0, 1], driver='evr', check_finite=True)
        psi = states[:, 0]
        probabilities = psi ** 2
        targets = probabilities @ observables
        values = {'energy': abs(energies[0] - a['energies'][row]),
                  'gap': abs((energies[1] - energies[0]) - a['gaps'][row]),
                  'probabilities': np.max(np.abs(probabilities - a['probabilities'][row])),
                  'targets': np.max(np.abs(targets - a['targets'][row])),
                  'residual': np.linalg.norm(matrix @ psi - energies[0] * psi)}
        for name, value in values.items():
            maxima[name] = max(maxima[name], float(value))
            if value > 2e-12:
                raise AssertionError((row, name, value))
        assert energies[1] - energies[0] > 1e-8
    assert sha(source) == before
    report = {'purpose': 'stage7_readonly_physics_audit', 'status': 'verified',
              'point_count': 36, 'new_points_generated': False, 'snapshots_resampled': False,
              'hamiltonian': 'independent dense Kronecker assembly; periodic Pauli operators, site 0 least significant bit',
              'solver': 'scipy.linalg.eigh, EVR, first two eigenpairs; original used numpy.linalg.eigh',
              'maximum_absolute_differences': maxima, 'absolute_acceptance_tolerance': 2e-12,
              'all_gaps_above_registered_threshold': True, 'arrays_sha256': before,
              'script_sha256': sha(__file__), 'wall_seconds': time.perf_counter() - start,
              'limitations': 'Different construction and eigensolver driver, both standard floating-point LAPACK; not an analytic proof.'}
    output = Path(__file__).with_name('physics-review.json')
    if output.exists(): raise FileExistsError(output)
    write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
