def solve_hybrid_certified(int_coeffs):
    sf = exact_square_free_part_c99(int_coeffs)
    res = solve_and_certify_v6(sf)
    res["square_free_degree"] = len(sf) - 1
    return res


def certify_cluster_rouche(P_coeffs, center, radius, num_arcs=128):
    P_orig = np.asarray(P_coeffs, dtype=np.float64)
    P_norm = np.ascontiguousarray(P_orig / P_orig[0], dtype=np.float64)
    c = complex(center)
    margin = float(_LIB.certify_cluster_rouche_c99(P_norm, len(P_norm) - 1, c.real, c.imag, float(radius), int(num_arcs)))
    roots = solve_and_certify_v6(P_norm)["roots"]
    count = int(np.sum(np.abs(roots - c) < radius))
    return {"certified_cluster": margin > 0.0, "multiplicity": count, "boundary_margin_lo": margin}
