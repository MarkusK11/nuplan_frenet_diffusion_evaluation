import math
import unittest
import numpy as np
from nuplan.planning.simulation.planner.abstract_frenet_planner import AbstractFrenetPlanner


class TestCartesianFrenetConversion(unittest.TestCase):
    """Test 1: Roundtrip cartesian → frenet → cartesian muss identisch sein."""

    def setUp(self):
        # Einfacher Referenzpunkt: gerader Weg, keine Krümmung
        self.rs     = 10.0
        self.rx     = 10.0
        self.ry     = 0.0
        self.rtheta = 0.0
        self.rkappa = 0.0
        self.rdkappa = 0.0

    def test_roundtrip_straight_road(self):
        """Fahrzeug auf gerader Strecke, kein lateraler Versatz."""
        x, y, theta, v, a, kappa = 10.0, 0.0, 0.0, 5.0, 0.5, 0.0

        s_cond, d_cond = AbstractFrenetPlanner.cartesian_to_frenet(
            self.rs, self.rx, self.ry, self.rtheta, self.rkappa, self.rdkappa,
            x, y, v, a, theta, kappa
        )

        # dd/dt → dd/ds Korrektur
        s_dot = s_cond[1]
        d_prime  = d_cond[1] / s_dot if abs(s_dot) > 1e-6 else 0.0
        d_pprime = d_cond[2] / s_dot if abs(s_dot) > 1e-6 else 0.0
        d_cond_normalized = [d_cond[0], d_prime, d_pprime]

        x2, y2, theta2, kappa2, v2, a2 = AbstractFrenetPlanner.frenet_to_cartesian(
            self.rs, self.rx, self.ry, self.rtheta, self.rkappa, self.rdkappa,
            s_cond, d_cond_normalized
        )

        self.assertAlmostEqual(x2, x, places=4)
        self.assertAlmostEqual(y2, y, places=4)
        self.assertAlmostEqual(v2, v, places=4)

    def test_roundtrip_lateral_offset(self):
        """Fahrzeug mit 1m lateralem Versatz links."""
        x, y, theta, v, a, kappa = 10.0, 1.0, 0.0, 8.0, 0.0, 0.0

        s_cond, d_cond = AbstractFrenetPlanner.cartesian_to_frenet(
            self.rs, self.rx, self.ry, self.rtheta, self.rkappa, self.rdkappa,
            x, y, v, a, theta, kappa
        )

        s_dot = s_cond[1]
        d_prime  = d_cond[1] / s_dot if abs(s_dot) > 1e-6 else 0.0
        d_pprime = d_cond[2] / s_dot if abs(s_dot) > 1e-6 else 0.0
        d_cond_normalized = [d_cond[0], d_prime, d_pprime]

        x2, y2, theta2, kappa2, v2, a2 = AbstractFrenetPlanner.frenet_to_cartesian(
            self.rs, self.rx, self.ry, self.rtheta, self.rkappa, self.rdkappa,
            s_cond, d_cond_normalized
        )

        self.assertAlmostEqual(x2, x, places=4)
        self.assertAlmostEqual(y2, y, places=4)
        self.assertAlmostEqual(d_cond[0], 1.0, places=4)  # d = 1m links


class TestInterpolateReference(unittest.TestCase):
    """Test 2: Interpolation auf dem Referenzpfad."""

    def setUp(self):
        # Einfacher gerader Referenzpfad mit 3 Punkten
        self.reference_path = [
            {'rs': 0.0,  'rx': 0.0,  'ry': 0.0, 'rtheta': 0.0, 'rkappa': 0.0, 'rdkappa': 0.0},
            {'rs': 10.0, 'rx': 10.0, 'ry': 0.0, 'rtheta': 0.0, 'rkappa': 0.0, 'rdkappa': 0.0},
            {'rs': 20.0, 'rx': 20.0, 'ry': 0.0, 'rtheta': 0.0, 'rkappa': 0.0, 'rdkappa': 0.0},
        ]
        # Dummy-Instanz (nur für Methodenzugriff)
        self.planner = AbstractFrenetPlanner.__new__(AbstractFrenetPlanner)

    def test_interpolation_midpoint(self):
        """s=5.0 muss genau zwischen Punkt 0 und 1 liegen."""
        ref = self.planner.interpolate_reference(self.reference_path, 5.0)
        self.assertAlmostEqual(ref['rs'], 5.0)
        self.assertAlmostEqual(ref['rx'], 5.0)
        self.assertAlmostEqual(ref['ry'], 0.0)

    def test_interpolation_before_start(self):
        """s < rs[0] → ersten Punkt zurückgeben."""
        ref = self.planner.interpolate_reference(self.reference_path, -5.0)
        self.assertAlmostEqual(ref['rx'], 0.0)

    def test_interpolation_after_end(self):
        """s > rs[-1] → letzten Punkt zurückgeben."""
        ref = self.planner.interpolate_reference(self.reference_path, 100.0)
        self.assertAlmostEqual(ref['rx'], 20.0)


class TestCreateMovementPolynomials(unittest.TestCase):
    """Test 3: Polynome werden korrekt generiert."""

    def setUp(self):
        from nuplan.planning.simulation.planner.frenet_planner import FrenetPlanner
        self.planner = FrenetPlanner(
            target_velocity=10.0,
            min_gap_to_lead_agent=3.0,
            headway_time=1.5,
            accel_max=3.0,
            decel_max=5.0,
        )

    def test_output_not_empty(self):
        """Mindestens ein Pfad muss generiert werden."""
        s_cond = [0.0, 10.0, 0.0]
        d_cond = [0.0, 0.0,  0.0]
        paths = self.planner.create_movement_polynomials(s_cond, d_cond)
        self.assertGreater(len(paths), 0)

    def test_path_keys_exist(self):
        """Jeder Pfad muss alle benötigten Keys enthalten."""
        s_cond = [0.0, 10.0, 0.0]
        d_cond = [0.0, 0.0,  0.0]
        paths = self.planner.create_movement_polynomials(s_cond, d_cond)
        required_keys = ['s', 's_dot', 's_ddot', 'd', 'd_dot', 'd_ddot', 'T', 'd_T', 'tv']
        for key in required_keys:
            self.assertIn(key, paths[0])

    def test_t_vals_length_matches_s(self):
        """t_vals und s müssen gleich lang sein."""
        s_cond = [0.0, 10.0, 0.0]
        d_cond = [0.0, 0.0,  0.0]
        paths = self.planner.create_movement_polynomials(s_cond, d_cond)
        for p in paths[:5]:  # erste 5 prüfen
            self.assertEqual(len(p['t_vals']), len(p['s']))


class TestCreateCostFunction(unittest.TestCase):
    """Test 4: Kostenfunktion sortiert und filtert korrekt."""

    def setUp(self):
        from nuplan.planning.simulation.planner.frenet_planner import FrenetPlanner
        self.planner = FrenetPlanner(
            target_velocity=10.0,
            min_gap_to_lead_agent=3.0,
            headway_time=1.5,
            accel_max=3.0,
            decel_max=5.0,
        )

    def test_sorted_by_cost(self):
        """Ergebnis muss aufsteigend nach Kosten sortiert sein."""
        s_cond = [0.0, 10.0, 0.0]
        d_cond = [0.0, 0.0,  0.0]
        paths = self.planner.create_movement_polynomials(s_cond, d_cond)
        valid = self.planner.create_cost_function(paths)

        costs = [p['cost'] for p in valid]
        self.assertEqual(costs, sorted(costs))

    def test_no_inf_costs_in_result(self):
        """Ungültige Pfade (cost=inf) dürfen nicht im Ergebnis sein."""
        s_cond = [0.0, 10.0, 0.0]
        d_cond = [0.0, 0.0,  0.0]
        paths = self.planner.create_movement_polynomials(s_cond, d_cond)
        valid = self.planner.create_cost_function(paths)

        for p in valid:
            self.assertLess(p['cost'], float('inf'))


if __name__ == '__main__':
    unittest.main()