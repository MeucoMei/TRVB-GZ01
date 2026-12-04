"""Exact fixed-normal physical RCI certificates for CG01C.

This module never imports the search core and never calls an optimizer.  It
interprets physical input floats as exact binary rationals, forms L=N/sx
exactly, and rebuilds all inverses/products/supports with gmpy2.mpq.
The resulting interval concerns one fixed-normal inner LP, not the nonconvex
outer normal-design optimum.  Reference validation uses literal saved F and
already-scaled w; it never rescales operating uncertainty a second time.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
import numpy as np
import gmpy2

Q = gmpy2.mpq


def q(value):
    if isinstance(value, Q):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, str) for v in value):
        return Q(int(value[0]), int(value[1]))
    if isinstance(value, (int, np.integer)):
        return Q(int(value))
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        return Q(int(value.numerator), int(value.denominator))
    f = float(value)
    if not math.isfinite(f):
        raise ValueError("Nonfinite physical parameter or witness")
    return Q(f)


def pack(value):
    value = q(value)
    return [str(value.numerator), str(value.denominator)]


def unpack(value):
    return Q(int(value[0]), int(value[1]))


def up(value):
    value = q(value); f = float(value)
    if not math.isfinite(f):
        raise ArithmeticError("Certificate value cannot be displayed finitely")
    return float(np.nextafter(f, np.inf)) if q(f) < value else f


def down(value):
    value = q(value); f = float(value)
    if not math.isfinite(f):
        raise ArithmeticError("Certificate value cannot be displayed finitely")
    return float(np.nextafter(f, -np.inf)) if q(f) > value else f


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Q(0))


def transpose(a):
    return list(map(list, zip(*a)))


def mm(a, b):
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def mv(a, x):
    return [dot(row, x) for row in a]


def identity(n):
    return [[Q(int(i == j)) for j in range(n)] for i in range(n)]


def exact_matrix(a):
    return [[q(v) for v in row] for row in a]


def solve_square(a, b):
    """Exact elimination with deterministic magnitude row pivoting."""
    n = len(b); work = [list(row) + [rhs] for row, rhs in zip(a, b)]
    if any(len(row) != n + 1 for row in work):
        raise ValueError("Square solve dimensions disagree")
    for k in range(n):
        candidates = [i for i in range(k, n) if work[i][k]]
        if not candidates:
            raise ArithmeticError("Exactly singular frame/basis")
        pivot = max(candidates, key=lambda i: abs(work[i][k]))
        work[k], work[pivot] = work[pivot], work[k]
        for i in range(k + 1, n):
            if work[i][k]:
                factor = work[i][k] / work[k][k]
                work[i][k] = Q(0)
                for j in range(k + 1, n + 1):
                    work[i][j] -= factor * work[k][j]
    answer = [Q(0)] * n
    for i in range(n - 1, -1, -1):
        answer[i] = (work[i][-1] - dot(work[i][i + 1:n], answer[i + 1:])) / work[i][i]
    return answer


def inverse(a):
    # Separate Gauss-Jordan inverse for assembly; direct replay below solves
    # each active-face intersection anew with solve_square instead.
    n = len(a); work = [list(row) + unit for row, unit in zip(a, identity(n))]
    for k in range(n):
        pivot = next((i for i in range(k, n) if work[i][k]), None)
        if pivot is None:
            raise ArithmeticError("Exactly singular physical normal matrix")
        work[k], work[pivot] = work[pivot], work[k]
        scale = work[k][k]; work[k] = [v / scale for v in work[k]]
        for i in range(n):
            if i != k and work[i][k]:
                factor = work[i][k]
                work[i] = [v - factor * w for v, w in zip(work[i], work[k])]
    result = [row[n:] for row in work]
    if mm(a, result) != identity(n) or mm(result, a) != identity(n):
        raise ArithmeticError("Exact inverse identity failed")
    return result


def rank(a):
    a = [list(row) for row in a]
    if not a:
        return 0
    row = 0
    for col in range(len(a[0])):
        pivot = next((j for j in range(row, len(a)) if a[j][col]), None)
        if pivot is None:
            continue
        a[row], a[pivot] = a[pivot], a[row]
        for j in range(row + 1, len(a)):
            if a[j][col]:
                factor = a[j][col] / a[row][col]
                for k in range(col, len(a[0])):
                    a[j][k] -= factor * a[row][k]
        row += 1
        if row == len(a):
            break
    return row


def sparse(row):
    return [(j, v) for j, v in enumerate(row) if v]


def apply(row, vector):
    return sum((value * vector[j] for j, value in row), Q(0))


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _physical_data(data):
    A = exact_matrix(_get(data, "A")); n = len(A)
    Braw = np.asarray(_get(data, "B"), dtype=object)
    if Braw.ndim == 1:
        Braw = Braw[:, None]
    B = exact_matrix(Braw); nu = len(B[0])
    D = exact_matrix(_get(data, "D")); w = list(map(q, _get(data, "w")))
    hx = list(map(q, _get(data, "hx")))
    hu_raw = _get(data, "hu")
    if hu_raw is None:
        hu_raw = list(_get(data, "hu_plus")) + list(_get(data, "hu_minus"))
    hu = list(map(q, hu_raw))
    sx_raw = _get(data, "sx", _get(data, "coordinate_scale", [1] * n))
    sx = list(map(q, sx_raw))
    if any(len(row) != n for row in A) or len(B) != n or len(D) != n:
        raise ValueError("Physical dynamics dimensions disagree")
    if any(len(row) != nu for row in B) or any(len(row) != len(w) for row in D):
        raise ValueError("Input/disturbance dimensions disagree")
    if len(hx) != n or len(sx) != n or len(hu) != 2 * nu:
        raise ValueError("Bound dimensions disagree")
    if min(hx + sx + hu) <= 0 or min(w) < 0:
        raise ValueError("Physical state/input bounds must be positive; widths nonnegative")
    return {"A": A, "B": B, "D": D, "w": w, "hx": hx, "hu": hu, "sx": sx,
            "n": n, "nu": nu}


def _packed_tree(value):
    if isinstance(value, Q):
        return pack(value)
    if isinstance(value, dict):
        return {key: _packed_tree(val) for key, val in value.items()}
    if isinstance(value, (tuple, list)):
        return [_packed_tree(v) for v in value]
    return value


def digest_tree(value):
    return hashlib.sha256(json.dumps(_packed_tree(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def program_digest(rows, rhs, variables):
    h = hashlib.sha256(f"variables={variables}\n".encode())
    for row, bound in zip(rows, rhs):
        h.update(";".join(f"{j}:{v.numerator}/{v.denominator}" for j, v in row).encode())
        h.update(f"|{bound.numerator}/{bound.denominator}\n".encode())
    return h.hexdigest()


@dataclass
class ExactProblem:
    data: dict
    N: list
    L: list
    F: list
    rows: list
    b: list
    labels: list
    bounds: list
    support: list
    nvar: int
    paired_controls: bool
    input_sha256: str
    program_sha256: str

    @property
    def n(self):
        return self.data["n"]

    @property
    def nu(self):
        return self.data["nu"]


def build_exact_problem(data, N, *, paired_controls=True):
    """Rebuild physical H from exact original arrays; no normalized A is read."""
    d = _physical_data(data); n, nu = d["n"], d["nu"]
    N = exact_matrix(N)
    if len(N) != n or any(len(row) != n for row in N):
        raise ValueError("Frame dimensions disagree")
    if paired_controls and d["hu"][:nu] != d["hu"][nu:]:
        raise ValueError("Antisymmetric control reduction is invalid for asymmetric U")
    L = [[N[i][j] / d["sx"][j] for j in range(n)] for i in range(n)]
    F = L + [[-v for v in row] for row in L]
    inv = inverse(L)
    FA, FB, FD = mm(F, d["A"]), mm(F, d["B"]), mm(F, d["D"])
    support = [dot([abs(v) for v in row], d["w"]) for row in FD]
    nv = 2 ** n; pairs = nv // 2 if paired_controls else nv
    nvar = n + pairs * nu + 1
    rows, rhs, labels = [], [], []
    for vertex, bits in enumerate(product((0, 1), repeat=n)):
        signs = [1 - 2 * bit for bit in bits]
        V = [[inv[i][j] * signs[j] for j in range(n)] for i in range(n)]
        pair = min(vertex, nv - 1 - vertex) if paired_controls else vertex
        usign = 1 if not paired_controls or vertex < nv // 2 else -1
        FAV = mm(FA, V)
        for face in range(2 * n):
            row = FAV[face][:] + [Q(0)] * (nvar - n)
            row[face % n] -= 1
            for j in range(nu):
                row[n + pair * nu + j] = usign * FB[face][j]
            row[-1] = support[face]
            rows.append(sparse(row)); rhs.append(Q(0))
            labels.append({"kind": "propagation", "vertex": vertex, "face": face})
        for sign in (1, -1):
            for coord in range(n):
                row = [sign * v for v in V[coord]] + [Q(0)] * (nvar - n)
                rows.append(sparse(row)); rhs.append(d["hx"][coord])
                labels.append({"kind": "state", "vertex": vertex, "coordinate": coord, "sign": sign})
        for sign in (1, -1):
            for j in range(nu):
                rows.append([(n + pair * nu + j, Q(sign * usign))])
                rhs.append(d["hu"][j + (0 if sign == 1 else nu)])
                labels.append({"kind": "input", "vertex": vertex, "coordinate": j, "sign": sign})
    for j in range(n):
        rows.append([(j, Q(-1))]); rhs.append(Q(0)); labels.append({"kind": "origin_core", "face": j})
    rows.append([(nvar - 1, Q(-1))]); rhs.append(Q(0)); labels.append({"kind": "scale_nonnegative"})
    coordinate_support = [dot([abs(v) for v in row], d["w"]) for row in d["D"]]
    finite_scale_bounds = [h / s for h, s in zip(d["hx"], coordinate_support) if s > 0]
    if not finite_scale_bounds:
        raise ValueError("Cannot derive a finite scale box from a zero disturbance")
    bounds = [dot([abs(v) for v in row], d["hx"]) for row in L]
    bounds += [max(d["hu"][j], d["hu"][j + nu]) for _ in range(pairs) for j in range(nu)]
    bounds += [min(finite_scale_bounds)]
    inputs = {**d, "N": N, "paired_controls": bool(paired_controls), "frame_semantics": "exact_N_divided_by_exact_sx"}
    return ExactProblem(d, N, L, F, rows, rhs, labels, bounds, support, nvar,
                        bool(paired_controls), digest_tree(inputs), program_digest(rows, rhs, nvar))


def exact_residuals(problem, x):
    return [apply(row, x) - bound for row, bound in zip(problem.rows, problem.b)]


def repair_primal(problem, initial, allow_repair=True):
    x0 = list(map(q, initial))
    if len(x0) != problem.nvar:
        raise ValueError("Primal dimensions disagree")
    before = exact_residuals(problem, x0)
    if max(before) <= 0:
        return x0, {"method": "original_dyadic_witness", "lambda_inset_exact": pack(0),
                    "whole_vector_scale_exact": pack(1), "clamped_width_indices": [],
                    "initial_max_residual_exact": pack(max(before)), "final_max_residual_exact": pack(max(before))}
    if not allow_repair:
        raise ArithmeticError("Original candidate is not exactly physically feasible")
    x = x0[:]; clamped = []
    for j in range(problem.n):
        if x[j] < 0:
            x[j] = Q(0); clamped.append(j)
    if x[-1] < 0:
        raise ArithmeticError("Original scale is negative")
    delta = Q(0)
    for residual, tag in zip(exact_residuals(problem, x), problem.labels):
        if tag["kind"] == "propagation" and residual > 0:
            d = problem.support[tag["face"]]
            if d <= 0:
                raise ArithmeticError("A zero-support propagation violation cannot be repaired by scale inset")
            delta = max(delta, residual / d)
    x[-1] -= delta
    if x[-1] < 0:
        raise ArithmeticError("Necessary exact scale inset would make lambda negative")
    scale = Q(1)
    for row, bound, tag in zip(problem.rows, problem.b, problem.labels):
        lhs = apply(row, x)
        if tag["kind"] in ("state", "input") and lhs > bound:
            if bound <= 0 or lhs <= 0:
                raise ArithmeticError("Invalid physical-bound scaling premise")
            scale = min(scale, bound / lhs)
    repaired = [value * scale for value in x]
    after = exact_residuals(problem, repaired)
    if max(after) > 0:
        raise ArithmeticError("Exact primal repair failed an original physical row")
    return repaired, {"method": "lambda_inset_then_homogeneous_full_vector_scaling",
                      "lambda_inset_exact": pack(delta), "whole_vector_scale_exact": pack(scale),
                      "clamped_width_indices": clamped, "initial_max_residual_exact": pack(max(before)),
                      "final_max_residual_exact": pack(max(after)),
                      "total_scale_loss_exact": pack(x0[-1] - repaired[-1])}


def convert_dual(problem, dual, coordinates="normalized"):
    mu = [max(Q(0), q(v)) for v in dual]
    if len(mu) != len(problem.rows):
        raise ValueError("Dual row count differs from the centered physical LP")
    if coordinates not in ("normalized", "physical"):
        raise ValueError("dual_coordinates must be normalized or physical")
    if coordinates == "normalized":
        for i, tag in enumerate(problem.labels):
            if tag["kind"] == "state":
                mu[i] /= problem.data["sx"][tag["coordinate"]]
    return mu


def upper_bound(problem, mu):
    if len(mu) != len(problem.rows) or any(v < 0 for v in mu):
        raise ValueError("Upper certificate requires a nonnegative multiplier for every row")
    residual = [Q(0)] * problem.nvar; residual[-1] = 1
    level = Q(0)
    for row, rhs, weight in zip(problem.rows, problem.b, mu):
        if weight:
            level += rhs * weight
            for j, value in row:
                residual[j] -= value * weight
    correction = dot(problem.bounds, [abs(v) for v in residual])
    return level + correction, level, correction, residual


def repair_dual_stationarity(problem, mu):
    """Optional exact algebraic refinement; never calls an LP solver."""
    from scipy.linalg import qr
    residual = upper_bound(problem, mu)[3]
    if not any(residual):
        return list(mu)
    columns = [dict(row) for row in problem.rows]
    numerical = np.array([[float(col.get(j, Q(0))) for col in columns] for j in range(problem.nvar)])
    eqscale = np.maximum(np.max(np.abs(numerical), axis=1), 1e-300)
    weights = np.sqrt(np.maximum(np.array([float(v) for v in mu]), 1e-14))
    weights /= max(float(np.max(weights)), 1e-300)
    _, _, pivots = qr(numerical / eqscale[:, None] * weights[None, :], pivoting=True, mode="economic")
    selected = list(map(int, pivots[:problem.nvar]))
    basis = [[columns[col].get(row, Q(0)) for col in selected] for row in range(problem.nvar)]
    try:
        correction = solve_square(basis, residual)
    except ArithmeticError:
        return None
    candidate = list(mu)
    for index, value in zip(selected, correction):
        candidate[index] += value
    if any(v < 0 for v in candidate) or any(upper_bound(problem, candidate)[3]):
        return None
    return candidate


def _full_controls(problem, x):
    n, nu, nv = problem.n, problem.nu, 2 ** problem.n
    controls = []
    for v in range(nv):
        pair = min(v, nv - 1 - v) if problem.paired_controls else v
        sign = 1 if not problem.paired_controls or v < nv // 2 else -1
        controls.append([sign * x[n + pair * nu + j] for j in range(nu)])
    return controls


def direct_vertex_check(A, B, D, w, hx, hu, F, y, controls, scale=Q(1)):
    """Independent active-face solves and direct inequalities; no H/V reuse."""
    n = len(A); nu = len(B[0]); nv = 2 ** n
    if len(F) != 2 * n or len(y) != 2 * n or len(controls) != nv:
        raise ValueError("Direct vertex dimensions disagree")
    if F[n:] != [[-v for v in row] for row in F[:n]]:
        raise ValueError("Reference is not a paired-normal parallelotope")
    support = [scale * dot([abs(v) for v in row], w) for row in mm(F, D)]
    counts = {"configuration": 0, "state": 0, "input": 0, "propagation": 0}
    maxima = {kind: None for kind in counts}; bad = []; vertices = []

    def check(kind, residual, vertex, detail):
        counts[kind] += 1
        maxima[kind] = residual if maxima[kind] is None else max(maxima[kind], residual)
        if residual > 0 and len(bad) < 20:
            bad.append({"kind": kind, "vertex": vertex, "detail": detail, "residual_exact": pack(residual)})

    active_identities = 0
    for vertex, bits in enumerate(product((0, 1), repeat=n)):
        active = [j + n * bit for j, bit in enumerate(bits)]
        point = solve_square([F[j] for j in active], [y[j] for j in active])
        if any(dot(F[j], point) != y[j] for j in active):
            raise ArithmeticError("Active-face identity failed")
        active_identities += n; vertices.append(point)
        for face in range(2 * n):
            check("configuration", dot(F[face], point) - y[face], vertex, face)
        for j in range(n):
            check("state", point[j] - hx[j], vertex, [j, 1])
            check("state", -point[j] - hx[j], vertex, [j, -1])
        u = controls[vertex]
        for j in range(nu):
            check("input", u[j] - hu[j], vertex, [j, 1])
            check("input", -u[j] - hu[j + nu], vertex, [j, -1])
        successor = [a + b for a, b in zip(mv(A, point), mv(B, u))]
        for face in range(2 * n):
            check("propagation", dot(F[face], successor) + support[face] - y[face], vertex, face)
    all_pass = not bad
    result = {"all_exact_inequalities_pass": all_pass, "vertices_checked": nv,
              "active_face_identities_exact": active_identities,
              "inequality_counts": counts, "inequalities_checked": sum(counts.values()),
              "maximum_residual_by_kind_exact": {k: pack(v) for k, v in maxima.items()},
              "maximum_residual_by_kind": {k: up(v) for k, v in maxima.items()},
              "origin_strictly_inside": all(v > 0 for v in y),
              "full_dimensional_reference": all(y[i] + y[i + n] > 0 for i in range(n)),
              "disturbance_full_rank_exact": rank([[a * b for a, b in zip(row, w)] for row in D]) == n,
              "first_violations": bad,
              "vertices_sha256": digest_tree(vertices)}
    return result


def _direct_design(problem, x):
    d = problem.data; n = problem.n
    return direct_vertex_check(d["A"], d["B"], d["D"], d["w"], d["hx"], d["hu"],
                                problem.F, x[:n] + x[:n], _full_controls(problem, x), x[-1])


def certify_design(data, N, x, dual, *, paired_controls=True, gap_limit=1e-6,
                   repair=True, dual_coordinates="normalized", exact_dual_refinement=True):
    p = build_exact_problem(data, N, paired_controls=paired_controls)
    # A protocol decimal threshold is not a physical binary64 coefficient.
    limit = Q(str(gap_limit)) if isinstance(gap_limit, (float, np.floating)) else q(gap_limit)
    raw_x = list(map(q, x)); mu0 = convert_dual(p, dual, dual_coordinates)
    primal, primal_log = repair_primal(p, raw_x, allow_repair=repair)
    lower = primal[-1]
    mu = mu0; upper, level, correction, residual = upper_bound(p, mu)
    attempts = [{"method": "nonnegative_dyadic_dual_with_exact_box_correction",
                 "upper_exact": pack(upper), "correction_exact": pack(correction), "selected": True}]
    if exact_dual_refinement and upper - lower > limit:
        refined = repair_dual_stationarity(p, mu0)
        if refined is not None:
            candidate = upper_bound(p, refined)
            chosen = candidate[0] < upper
            attempts.append({"method": "exact_stationarity_algebraic_refinement", "success": True,
                             "upper_exact": pack(candidate[0]), "selected": chosen})
            if chosen:
                attempts[0]["selected"] = False
                mu = refined; upper, level, correction, residual = candidate
        else:
            attempts.append({"method": "exact_stationarity_algebraic_refinement", "success": False, "selected": False})
    gap = upper - lower
    if gap < 0:
        raise ArithmeticError("Physical weak-duality contradiction")
    direct = _direct_design(p, primal)
    if not direct["all_exact_inequalities_pass"]:
        raise ArithmeticError("Independent direct physical replay failed")
    return {"format": "cg01c-exact-physical-design-v1", "completed_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS" if gap <= limit else "FAIL_GAP", "gap_limit_exact": pack(limit),
            "scope": "Exact optimum interval for this fixed-normal centered inner RCI LP; no outer normal-design global-optimality claim.",
            "physical_parameter_semantics": "Stored original physical A/B/D/w/hx/hu/sx/N floats are exact binary rationals; L=N/sx, inverse, products and supports are exact.",
            "input_sha256": p.input_sha256, "physical_program_sha256": p.program_sha256,
            "paired_controls": p.paired_controls, "rows": len(p.rows), "variables": p.nvar,
            "lower": down(lower), "upper": up(upper), "gap": up(gap),
            "lower_exact": pack(lower), "upper_exact": pack(upper), "gap_exact": pack(gap),
            "primal_original_exact": [pack(v) for v in raw_x], "primal_exact": [pack(v) for v in primal],
            "primal_repair": primal_log,
            "all_primal_rows_exact": max(exact_residuals(p, primal)) <= 0,
            "dual_source_coordinates": dual_coordinates,
            "dual_coordinate_conversion": "For normalized core state rows, physical multiplier = normalized multiplier / fixed sx_j; all other rows unchanged.",
            "dual_original_physical_exact_sparse": [[i, *pack(v)] for i, v in enumerate(mu0) if v],
            "dual_physical_exact_sparse": [[i, *pack(v)] for i, v in enumerate(mu) if v],
            "all_dual_multipliers_nonnegative": all(v >= 0 for v in mu),
            "dual_stationarity_exact": not any(residual),
            "dual_rhs_value_exact": pack(level), "dual_residual_correction_exact": pack(correction),
            "dual_residual_correction": up(correction),
            "stationarity_residual_exact": [pack(v) for v in residual],
            "exact_variable_bounds": [pack(v) for v in p.bounds],
            "variable_bound_proof": {
                "width": "Each centered face has a generated vertex in the physical box, so 0<=r_i<=sum_j|L_ij|hx_j.",
                "control": "Every representative/control vertex obeys its physical positive/negative input limits; |u_j|<=max(hu_plus_j,hu_minus_j).",
                "scale": "A robust successor translate of lambda*W lies in P subset X. Coordinate widths imply lambda*h_W(e_j)<=hx_j; take the minimum over positive coordinate supports."},
            "upper_attempts": attempts, "direct_vertex_replay": direct,
            "physical_normals_exact": [[pack(v) for v in row] for row in p.F],
            "certifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def replay_design(data, N, certificate):
    p = build_exact_problem(data, N, paired_controls=certificate["paired_controls"])
    if p.input_sha256 != certificate["input_sha256"] or p.program_sha256 != certificate["physical_program_sha256"]:
        raise ValueError("Physical input/program identity mismatch")
    primal = [unpack(v) for v in certificate["primal_exact"]]
    if len(primal) != p.nvar or max(exact_residuals(p, primal)) > 0:
        raise ArithmeticError("Saved physical primal is not exact feasible")
    mu = [Q(0)] * len(p.rows)
    for row, num, den in certificate["dual_physical_exact_sparse"]:
        mu[int(row)] = Q(int(num), int(den))
    upper, level, correction, residual = upper_bound(p, mu)
    lower = primal[-1]; gap = upper - lower
    for key, value in (("lower_exact", lower), ("upper_exact", upper), ("gap_exact", gap),
                       ("dual_rhs_value_exact", level), ("dual_residual_correction_exact", correction)):
        if value != unpack(certificate[key]):
            raise ArithmeticError("Saved exact value mismatch: " + key)
    if [unpack(v) for v in certificate["exact_variable_bounds"]] != p.bounds:
        raise ArithmeticError("Variable-bound derivation mismatch")
    if [unpack(v) for v in certificate["stationarity_residual_exact"]] != residual:
        raise ArithmeticError("Stationarity residual mismatch")
    direct = _direct_design(p, primal)
    if not direct["all_exact_inequalities_pass"] or gap < 0:
        raise ArithmeticError("Direct physical weak-duality/replay failure")
    return {"all_exact_checks_pass": True, "gap_pass": gap <= unpack(certificate["gap_limit_exact"]),
            "gap": up(gap), "origin_strictly_inside": direct["origin_strictly_inside"],
            "vertices_checked": direct["vertices_checked"], "inequalities_checked": direct["inequalities_checked"],
            "physical_program_sha256": p.program_sha256}


def _reference_arrays(reference):
    d = _physical_data(reference); n = d["n"]
    F = exact_matrix(_get(reference, "F")); y = list(map(q, _get(reference, "y")))
    controls = exact_matrix(_get(reference, "vertex_inputs"))
    if len(F) != 2 * n or len(y) != 2 * n or len(controls) != 2 ** n:
        raise ValueError("Reference dimensions disagree")
    if any(len(row) != d["nu"] for row in controls):
        raise ValueError("Reference input dimensions disagree")
    return d, F, y, controls


def _reference_direct(d, F, y, controls):
    return direct_vertex_check(d["A"], d["B"], d["D"], d["w"], d["hx"], d["hu"], F, y, controls)


def _reference_scale_interval(d, F, y, controls):
    """Admissible uniform y/u shrink interval at unchanged operating W."""
    n, nu = d["n"], d["nu"]
    support = [dot([abs(v) for v in row], d["w"]) for row in mm(F, d["D"])]
    low, high = Q(0), Q(1)
    for vertex, bits in enumerate(product((0, 1), repeat=n)):
        active = [j + n * bit for j, bit in enumerate(bits)]
        point = solve_square([F[j] for j in active], [y[j] for j in active])
        for val, bound in zip(point, d["hx"]):
            if val:
                high = min(high, bound / abs(val))
        u = controls[vertex]
        for j, val in enumerate(u):
            if val > 0:
                high = min(high, d["hu"][j] / val)
            elif val < 0:
                high = min(high, d["hu"][j + nu] / -val)
        successor = [a + b for a, b in zip(mv(d["A"], point), mv(d["B"], u))]
        for face in range(2 * n):
            margin = y[face] - dot(F[face], successor)
            if margin < 0 or (margin == 0 and support[face] > 0):
                raise ArithmeticError("No positive uniform scaling can satisfy fixed-W propagation")
            if margin > 0:
                low = max(low, support[face] / margin)
    return low, high


def certify_reference(reference, *, allow_repair=False):
    """Certify literal saved physical F/y/u and already-scaled w, at fixed W.

    If optional uniform-shrink repair succeeds, a replacement is proposed and
    explicitly NOT silently applied.  The runner must save the returned
    dyadic replacement and call again with allow_repair=False before use.
    """
    d, F, y, controls = _reference_arrays(reference)
    original_digest = digest_tree({**d, "F": F, "y": y, "vertex_inputs": controls})
    direct = _reference_direct(d, F, y, controls)
    original_pass = direct["all_exact_inequalities_pass"] and direct["origin_strictly_inside"]
    result = {"format": "cg01c-exact-operating-reference-v1",
              "scope": "Literal stored physical reference at fixed operating W; robust invariance and strict origin inclusion, no stability or flight claim.",
              "disturbance_semantics": "The supplied w already contains the common operating scale; metadata disturbance_scale is not multiplied again.",
              "status": "PASS" if original_pass else "FAIL_ORIGINAL_REFERENCE",
              "certifies_original_float_reference": bool(original_pass),
              "requires_controller_reference_replacement": False,
              "original_reference_sha256": original_digest,
              "original_y_exact": [pack(v) for v in y],
              "original_vertex_inputs_exact": [[pack(v) for v in row] for row in controls],
              "direct_vertex_replay": direct, "repair_attempts": [],
              "certifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if original_pass or not allow_repair:
        return result
    if not direct["origin_strictly_inside"]:
        result["repair_error"] = "Uniform positive scaling cannot create strict origin inclusion when y has a nonpositive entry"
        return result
    try:
        low, high = _reference_scale_interval(d, F, y, controls)
        result["uniform_scale_interval_exact"] = [pack(low), pack(high)]
        if not (Q(0) < high and low <= high <= 1):
            raise ArithmeticError("No feasible uniform shrink at unchanged operating W; more design guard is required")
        for alpha in ((low + high) / 2, (2 * low + high) / 3, (low + 2 * high) / 3, high):
            yr = [v * alpha for v in y]; ur = [[v * alpha for v in row] for row in controls]
            # Certify the actual candidate binary64 arrays the controller can save.
            yf = [float(v) for v in yr]; uf = [[float(v) for v in row] for row in ur]
            yq = list(map(q, yf)); uq = exact_matrix(uf)
            check = _reference_direct(d, F, yq, uq)
            success = check["all_exact_inequalities_pass"] and check["origin_strictly_inside"]
            result["repair_attempts"].append({"scale_exact": pack(alpha), "rounded_candidate_pass": success,
                                               "maximum_residual_by_kind_exact": check["maximum_residual_by_kind_exact"]})
            if success:
                result.update(status="REPAIRED_FEASIBLE_REPLACEMENT_REQUIRED",
                              requires_controller_reference_replacement=True,
                              repaired_y=yf, repaired_vertex_inputs=uf,
                              repaired_y_exact=[pack(v) for v in yq],
                              repaired_vertex_inputs_exact=[[pack(v) for v in row] for row in uq],
                              repaired_direct_vertex_replay=check,
                              repaired_reference_sha256=digest_tree({**d, "F": F, "y": yq, "vertex_inputs": uq}))
                return result
        result["repair_error"] = "Uniform exact candidates did not survive literal binary64 rounding"
    except ArithmeticError as exc:
        result["repair_error"] = str(exc)
    return result


def write_new(path, certificate):
    """Preserve all prior certificate attempts; a different path is required."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(certificate, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
