"""
Standalone tests for the Frenet planner math — no nuplan import chain required.
Tests: cartesian_to_frenet, frenet_to_cartesian, interpolate_reference,
       create_movement_polynomials, create_cost_function, polynomials.
"""
import math
import sys
import unittest
import numpy as np
sys.path.insert(0, '/Users/markuskoukal/nuplan-devkit')

# ── Re-implement only the pure-math parts so we don't drag in the full nuplan stack ──

from nuplan.planning.simulation.planner.polynoms import QuinticPolynomial, QuarticPolynomial

def normalize_angle(angle):
    a = math.fmod(angle + math.pi, 2.0 * math.pi)
    if a < 0.0:
        a += 2.0 * math.pi
    return a - math.pi

def cartesian_to_frenet(rs, rx, ry, rtheta, rkappa, rdkappa, x, y, v, a, theta, kappa):
    dx = x - rx
    dy = y - ry
    cos_theta_r = math.cos(rtheta)
    sin_theta_r = math.sin(rtheta)
    cross_rd_nd = cos_theta_r * dy - sin_theta_r * dx
    d = math.copysign(math.hypot(dx, dy), cross_rd_nd)
    delta_theta = theta - rtheta
    cos_delta_theta = math.cos(delta_theta)
    one_minus_kappa_r_d = 1 - rkappa * d
    d_dot = v * math.sin(delta_theta)
    kappa_r_d_prime = rdkappa * d + rkappa * d_dot
    s = rs
    s_dot = v * cos_delta_theta / one_minus_kappa_r_d
    delta_theta_prime = one_minus_kappa_r_d / cos_delta_theta * kappa - rkappa
    s_ddot = (a * cos_delta_theta -
              s_dot * s_dot * (d_dot * delta_theta_prime - kappa_r_d_prime)) / one_minus_kappa_r_d
    d_ddot = a * math.sin(delta_theta) + v * (v * kappa - s_dot * rkappa) * math.cos(delta_theta)
    return [s, s_dot, s_ddot], [d, d_dot, d_ddot]

def frenet_to_cartesian(rs, rx, ry, rtheta, rkappa, rdkappa, s_condition, d_condition):
    if abs(rs - s_condition[0]) >= 1.0e-6:
        raise ValueError("rs and s_condition[0] don't match")
    cos_theta_r = math.cos(rtheta)
    sin_theta_r = math.sin(rtheta)
    x = rx - sin_theta_r * d_condition[0]
    y = ry + cos_theta_r * d_condition[0]
    one_minus_kappa_r_d = 1 - rkappa * d_condition[0]
    tan_delta_theta = d_condition[1] / one_minus_kappa_r_d
    delta_theta = math.atan2(d_condition[1], one_minus_kappa_r_d)
    cos_delta_theta = math.cos(delta_theta)
    theta = normalize_angle(delta_theta + rtheta)
    kappa_r_d_prime = rdkappa * d_condition[0] + rkappa * d_condition[1]
    kappa = (((d_condition[2] + kappa_r_d_prime * tan_delta_theta) *
              cos_delta_theta * cos_delta_theta) / one_minus_kappa_r_d + rkappa) * \
            cos_delta_theta / one_minus_kappa_r_d
    d_dot = d_condition[1] * s_condition[1]
    v = math.sqrt(one_minus_kappa_r_d ** 2 * s_condition[1] ** 2 + d_dot ** 2)
    delta_theta_prime = one_minus_kappa_r_d / cos_delta_theta * kappa - rkappa
    a = (s_condition[2] * one_minus_kappa_r_d / cos_delta_theta +
         s_condition[1] ** 2 / cos_delta_theta *
         (d_condition[1] * delta_theta_prime - kappa_r_d_prime))
    return x, y, theta, kappa, v, a

def interpolate_reference(reference_path, s):
    if s <= reference_path[0]['rs']:
        return dict(reference_path[0], rs=s)
    if s >= reference_path[-1]['rs']:
        return dict(reference_path[-1], rs=s)
    for i in range(len(reference_path) - 1):
        if reference_path[i]['rs'] <= s <= reference_path[i + 1]['rs']:
            ref1, ref2 = reference_path[i], reference_path[i + 1]
            break
    ratio = (s - ref1['rs']) / (ref2['rs'] - ref1['rs'])
    dtheta = normalize_angle(ref2['rtheta'] - ref1['rtheta'])
    return {
        'rs':      s,
        'rx':      ref1['rx']      + ratio * (ref2['rx']      - ref1['rx']),
        'ry':      ref1['ry']      + ratio * (ref2['ry']      - ref1['ry']),
        'rtheta':  normalize_angle(ref1['rtheta'] + ratio * dtheta),
        'rkappa':  ref1['rkappa']  + ratio * (ref2['rkappa']  - ref1['rkappa']),
        'rdkappa': ref1['rdkappa'] + ratio * (ref2['rdkappa'] - ref1['rdkappa']),
    }

# ─── Planner config (mirrors AbstractFrenetPlanner defaults) ──────────────────
TARGET_SPEED = 10.0
MAX_ROAD_WIDTH = 3.5
D_ROAD_W = 1.0
MIN_T = 2.0
MAX_T = 5.0
DT = 0.1
D_T_S = 2.0
N_S_SAMPLE = 2
MAX_SPEED = TARGET_SPEED * 1.5
MAX_ACCEL = 3.0
K_J, K_T, K_D, K_S_DOT, K_LAT, K_LON = 0.1, 0.1, 1.0, 1.0, 1.0, 1.0

def create_movement_polynomials(s_conditions, d_conditions):
    frenet_paths = []
    s0, s_dot0, s_ddot0 = s_conditions
    d0, d_dot0, d_ddot0 = d_conditions
    n_lat = int(MAX_ROAD_WIDTH / D_ROAD_W)
    for d_T in [i * D_ROAD_W for i in range(-n_lat, n_lat + 1)]:
        for T in np.arange(MIN_T, MAX_T + DT, DT):
            lat_poly = QuinticPolynomial(d0, d_dot0, d_ddot0, d_T, v1=0.0, a1=0.0, T=T)
            for tv in np.arange(TARGET_SPEED - D_T_S * N_S_SAMPLE,
                                 TARGET_SPEED + D_T_S * N_S_SAMPLE + D_T_S, D_T_S):
                long_poly = QuarticPolynomial(s0, s_dot0, s_ddot0, v1=tv, a1=0.0, T=T)
                t_vals = np.arange(0.0, T + DT / 2, DT)
                path = {
                    'lat_poly': lat_poly, 'long_poly': long_poly, 't_vals': t_vals,
                    's':       [long_poly.calc_position(t) for t in t_vals],
                    's_dot':   [long_poly.calc_velocity(t) for t in t_vals],
                    's_ddot':  [long_poly.calc_acceleration(t) for t in t_vals],
                    'd':       [lat_poly.calc_position(t) for t in t_vals],
                    'd_dot':   [lat_poly.calc_velocity(t) for t in t_vals],
                    'd_ddot':  [lat_poly.calc_acceleration(t) for t in t_vals],
                    'T': T, 'd_T': d_T, 'tv': tv,
                }
                frenet_paths.append(path)
    return frenet_paths

def create_cost_function(frenet_paths):
    for path in frenet_paths:
        lat_poly, long_poly = path['lat_poly'], path['long_poly']
        T, t_vals = path['T'], path['t_vals']
        s_dot, s_ddot = path['s_dot'], path['s_ddot']
        d_ddot = path['d_ddot']
        if any(v < 0.0 or v > MAX_SPEED for v in s_dot):
            path['cost'] = float('inf'); continue
        if any(abs(a) > MAX_ACCEL for a in s_ddot):
            path['cost'] = float('inf'); continue
        if any(abs(a) > MAX_ACCEL for a in d_ddot):
            path['cost'] = float('inf'); continue
        jerk_d = sum(lat_poly.calc_jerk(t) ** 2 for t in t_vals) * DT
        jerk_s = sum(long_poly.calc_jerk(t) ** 2 for t in t_vals) * DT
        J_lat  = K_J * jerk_d + K_T * T + K_D * path['d_T'] ** 2
        J_long = K_J * jerk_s + K_T * T + K_S_DOT * (path['tv'] - TARGET_SPEED) ** 2
        path['cost'] = K_LAT * J_lat + K_LON * J_long
    valid = [p for p in frenet_paths if p['cost'] < float('inf')]
    return sorted(valid, key=lambda p: p['cost'])


# ═══════════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestPolynomials(unittest.TestCase):
    """Polynomial boundary conditions and derivatives."""

    def test_quintic_boundary_conditions(self):
        p = QuinticPolynomial(0.0, 0.0, 0.0, 5.0, 0.0, 0.0, T=3.0)
        self.assertAlmostEqual(p.calc_position(0.0), 0.0, places=6)
        self.assertAlmostEqual(p.calc_velocity(0.0), 0.0, places=6)
        self.assertAlmostEqual(p.calc_position(3.0), 5.0, places=6)
        self.assertAlmostEqual(p.calc_velocity(3.0), 0.0, places=6)
        self.assertAlmostEqual(p.calc_acceleration(3.0), 0.0, places=6)

    def test_quintic_trivial(self):
        """Start == end → position stays constant."""
        p = QuinticPolynomial(2.0, 0.0, 0.0, 2.0, 0.0, 0.0, T=4.0)
        for t in np.linspace(0, 4, 20):
            self.assertAlmostEqual(p.calc_position(t), 2.0, places=6)

    def test_quartic_boundary_conditions(self):
        p = QuarticPolynomial(0.0, 5.0, 0.0, v1=10.0, a1=0.0, T=3.0)
        self.assertAlmostEqual(p.calc_position(0.0), 0.0, places=6)
        self.assertAlmostEqual(p.calc_velocity(0.0), 5.0, places=6)
        self.assertAlmostEqual(p.calc_velocity(3.0), 10.0, places=5)
        self.assertAlmostEqual(p.calc_acceleration(3.0), 0.0, places=5)

    def test_quintic_velocity_is_derivative_of_position(self):
        p = QuinticPolynomial(0.0, 2.0, 0.5, 8.0, 0.0, 0.0, T=4.0)
        dt = 1e-5
        for t in [0.5, 1.5, 2.5, 3.5]:
            numerical = (p.calc_position(t + dt) - p.calc_position(t - dt)) / (2 * dt)
            self.assertAlmostEqual(p.calc_velocity(t), numerical, places=4)

    def test_quartic_acceleration_is_derivative_of_velocity(self):
        p = QuarticPolynomial(0.0, 5.0, 0.0, v1=8.0, a1=0.0, T=3.0)
        dt = 1e-5
        for t in [0.3, 1.0, 2.0]:
            numerical = (p.calc_velocity(t + dt) - p.calc_velocity(t - dt)) / (2 * dt)
            self.assertAlmostEqual(p.calc_acceleration(t), numerical, places=4)


class TestCartesianFrenetRoundtrip(unittest.TestCase):
    """cartesian → frenet → cartesian must recover the original state."""

    def _roundtrip(self, rs, rx, ry, rtheta, rkappa, rdkappa, x, y, v, a, theta, kappa):
        s_cond, d_cond = cartesian_to_frenet(rs, rx, ry, rtheta, rkappa, rdkappa,
                                              x, y, v, a, theta, kappa)
        s_dot = s_cond[1]
        d_prime  = d_cond[1] / s_dot if abs(s_dot) > 1e-6 else 0.0
        d_pprime = d_cond[2] / s_dot if abs(s_dot) > 1e-6 else 0.0
        x2, y2, theta2, kappa2, v2, a2 = frenet_to_cartesian(
            rs, rx, ry, rtheta, rkappa, rdkappa,
            s_cond, [d_cond[0], d_prime, d_pprime]
        )
        return x2, y2, theta2, v2

    def test_straight_road_on_center(self):
        x2, y2, th2, v2 = self._roundtrip(10.0, 10.0, 0.0, 0.0, 0.0, 0.0,
                                            10.0, 0.0, 5.0, 0.5, 0.0, 0.0)
        self.assertAlmostEqual(x2, 10.0, places=4)
        self.assertAlmostEqual(y2,  0.0, places=4)
        self.assertAlmostEqual(v2,  5.0, places=4)

    def test_lateral_offset_left(self):
        x2, y2, th2, v2 = self._roundtrip(10.0, 10.0, 0.0, 0.0, 0.0, 0.0,
                                            10.0, 1.0, 8.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(x2, 10.0, places=4)
        self.assertAlmostEqual(y2,  1.0, places=4)
        self.assertAlmostEqual(v2,  8.0, places=4)

    def test_lateral_offset_right(self):
        x2, y2, th2, v2 = self._roundtrip(10.0, 10.0, 0.0, 0.0, 0.0, 0.0,
                                            10.0, -1.5, 6.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(x2, 10.0, places=4)
        self.assertAlmostEqual(y2, -1.5, places=4)

    def test_heading_45_degrees(self):
        th_ref = math.pi / 4
        x2, y2, th2, v2 = self._roundtrip(5.0, 5.0, 5.0, th_ref, 0.0, 0.0,
                                            5.0, 5.0, 10.0, 0.0, th_ref, 0.0)
        self.assertAlmostEqual(x2, 5.0, places=3)
        self.assertAlmostEqual(y2, 5.0, places=3)
        self.assertAlmostEqual(v2, 10.0, places=3)

    def test_d_sign_positive_left(self):
        """d > 0 when vehicle is to the LEFT of the reference direction."""
        _, d_cond = cartesian_to_frenet(10.0, 10.0, 0.0, 0.0, 0.0, 0.0,
                                         10.0, 1.0, 5.0, 0.0, 0.0, 0.0)
        self.assertGreater(d_cond[0], 0.0)

    def test_d_sign_negative_right(self):
        """d < 0 when vehicle is to the RIGHT."""
        _, d_cond = cartesian_to_frenet(10.0, 10.0, 0.0, 0.0, 0.0, 0.0,
                                         10.0, -1.0, 5.0, 0.0, 0.0, 0.0)
        self.assertLess(d_cond[0], 0.0)

    def test_curved_road_roundtrip(self):
        """Roundtrip on curved road: define consistent state via frenet→cartesian first."""
        rs, rx, ry, rtheta, rkappa, rdkappa = 5.0, 5.0, 0.0, 0.0, 0.05, 0.0
        s_cond_in = [rs, 7.0, 0.2]
        d_cond_in = [0.3, 0.0, 0.0]   # d_prime / d_pprime (w.r.t. s)
        x, y, theta, kappa, v, a = frenet_to_cartesian(
            rs, rx, ry, rtheta, rkappa, rdkappa, s_cond_in, d_cond_in
        )
        x2, y2, _, v2 = self._roundtrip(rs, rx, ry, rtheta, rkappa, rdkappa,
                                          x, y, v, a, theta, kappa)
        self.assertAlmostEqual(x2, x, places=3)
        self.assertAlmostEqual(y2, y, places=3)
        self.assertAlmostEqual(v2, v, places=3)


class TestInterpolateReference(unittest.TestCase):
    """Reference-path interpolation."""

    def setUp(self):
        self.ref = [
            {'rs': 0.0,  'rx': 0.0,  'ry': 0.0,  'rtheta': 0.0, 'rkappa': 0.0, 'rdkappa': 0.0},
            {'rs': 10.0, 'rx': 10.0, 'ry': 0.0,  'rtheta': 0.0, 'rkappa': 0.0, 'rdkappa': 0.0},
            {'rs': 20.0, 'rx': 20.0, 'ry': 0.0,  'rtheta': 0.0, 'rkappa': 0.0, 'rdkappa': 0.0},
        ]

    def test_midpoint(self):
        r = interpolate_reference(self.ref, 5.0)
        self.assertAlmostEqual(r['rs'], 5.0)
        self.assertAlmostEqual(r['rx'], 5.0)
        self.assertAlmostEqual(r['ry'], 0.0)

    def test_exact_node(self):
        r = interpolate_reference(self.ref, 10.0)
        self.assertAlmostEqual(r['rx'], 10.0)

    def test_clamp_before_start(self):
        r = interpolate_reference(self.ref, -5.0)
        self.assertAlmostEqual(r['rx'], 0.0)

    def test_clamp_after_end(self):
        r = interpolate_reference(self.ref, 100.0)
        self.assertAlmostEqual(r['rx'], 20.0)

    def test_three_quarter_point(self):
        r = interpolate_reference(self.ref, 15.0)
        self.assertAlmostEqual(r['rx'], 15.0)

    def test_rs_field_equals_queried_s(self):
        for s in [0.0, 3.7, 10.0, 17.2, 20.0]:
            r = interpolate_reference(self.ref, s)
            self.assertAlmostEqual(r['rs'], s, places=9)

    def test_curved_path_theta_interpolation(self):
        curved = [
            {'rs': 0.0, 'rx': 0.0, 'ry': 0.0, 'rtheta': 0.0,         'rkappa': 0.1, 'rdkappa': 0.0},
            {'rs': 5.0, 'rx': 4.9, 'ry': 0.5, 'rtheta': math.pi / 6, 'rkappa': 0.1, 'rdkappa': 0.0},
        ]
        r = interpolate_reference(curved, 2.5)
        expected_theta = normalize_angle(math.pi / 12)
        self.assertAlmostEqual(r['rtheta'], expected_theta, places=5)


class TestMovementPolynomials(unittest.TestCase):
    """Trajectory sampling."""

    def test_output_not_empty(self):
        paths = create_movement_polynomials([0.0, 10.0, 0.0], [0.0, 0.0, 0.0])
        self.assertGreater(len(paths), 0)

    def test_required_keys(self):
        paths = create_movement_polynomials([0.0, 10.0, 0.0], [0.0, 0.0, 0.0])
        for key in ['s', 's_dot', 's_ddot', 'd', 'd_dot', 'd_ddot', 'T', 'd_T', 'tv']:
            self.assertIn(key, paths[0])

    def test_t_vals_length_matches_s(self):
        paths = create_movement_polynomials([0.0, 10.0, 0.0], [0.0, 0.0, 0.0])
        for p in paths[:10]:
            self.assertEqual(len(p['t_vals']), len(p['s']))

    def test_s_starts_at_s0(self):
        s0 = 5.0
        paths = create_movement_polynomials([s0, 10.0, 0.0], [0.0, 0.0, 0.0])
        for p in paths[:5]:
            self.assertAlmostEqual(p['s'][0], s0, places=5)

    def test_d_starts_at_d0(self):
        d0 = -0.5
        paths = create_movement_polynomials([0.0, 10.0, 0.0], [d0, 0.0, 0.0])
        for p in paths[:5]:
            self.assertAlmostEqual(p['d'][0], d0, places=5)

    def test_lateral_targets_span_road_width(self):
        paths = create_movement_polynomials([0.0, 10.0, 0.0], [0.0, 0.0, 0.0])
        d_T_values = set(round(p['d_T'], 3) for p in paths)
        n_lat = int(MAX_ROAD_WIDTH / D_ROAD_W)
        max_d_T = n_lat * D_ROAD_W
        self.assertIn(round(-max_d_T, 3), d_T_values)
        self.assertIn(round( max_d_T, 3), d_T_values)
        self.assertIn(0.0, d_T_values)


class TestCostFunction(unittest.TestCase):
    """Cost evaluation and filtering."""

    def setUp(self):
        self.paths = create_movement_polynomials([0.0, 10.0, 0.0], [0.0, 0.0, 0.0])

    def test_sorted_ascending(self):
        valid = create_cost_function(self.paths)
        costs = [p['cost'] for p in valid]
        self.assertEqual(costs, sorted(costs))

    def test_no_inf_in_result(self):
        valid = create_cost_function(self.paths)
        for p in valid:
            self.assertLess(p['cost'], float('inf'))

    def test_center_lane_preferred(self):
        """d_T=0 (center lane) should appear near the top of sorted results."""
        valid = create_cost_function(self.paths)
        top10_d_T = [round(p['d_T'], 2) for p in valid[:10]]
        self.assertIn(0.0, top10_d_T)

    def test_target_speed_preferred(self):
        """tv == TARGET_SPEED should appear in the best paths."""
        valid = create_cost_function(self.paths)
        best_tvs = [round(p['tv'], 2) for p in valid[:5]]
        self.assertIn(round(TARGET_SPEED, 2), best_tvs)

    def test_cost_is_non_negative(self):
        valid = create_cost_function(self.paths)
        for p in valid:
            self.assertGreaterEqual(p['cost'], 0.0)


class TestNormalizeAngle(unittest.TestCase):
    def test_range(self):
        for deg in range(-360, 361, 15):
            a = normalize_angle(math.radians(deg))
            self.assertGreaterEqual(a, -math.pi - 1e-9)
            self.assertLessEqual(a,   math.pi + 1e-9)

    def test_zero(self):
        self.assertAlmostEqual(normalize_angle(0.0), 0.0)

    def test_pi_boundary(self):
        self.assertAlmostEqual(abs(normalize_angle(math.pi)), math.pi, places=9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
