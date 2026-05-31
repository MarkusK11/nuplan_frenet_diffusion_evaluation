from nuplan.planning.simulation.planner.abstract_frenet_planner import AbstractFrenetPlanner
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization
from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
import math
import logging
logger = logging.getLogger(__name__)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory

class FrenetPlanner(AbstractFrenetPlanner):
    """
    Frenet planner that plans in the Frenet frame of a reference path.
    """

    def __init__(self,
                target_velocity: float,
                min_gap_to_lead_agent: float,
                headway_time: float,
                accel_max: float,
                decel_max: float,
                num_poses: int = 80,
                interval_s: float = 0.1,
                ):
        """
        Initializes the Frenet planner.

        :param target_velocity: Target cruising velocity in m/s.
        :param min_gap_to_lead_agent: Minimum gap to the lead agent in m.
        :param headway_time: Time headway in s.
        :param accel_max: Maximum acceleration in m/s².
        :param decel_max: Maximum deceleration in m/s².
        :param num_poses: Number of trajectory poses to output.
        :param interval_s: Time interval between poses in seconds.
        """
        super(FrenetPlanner, self).__init__(
            target_velocity,
            min_gap_to_lead_agent,
            headway_time,
            accel_max,
            decel_max,
        )
        self._num_poses = num_poses
        self._interval_s = interval_s

    def initialize(self, initialization: PlannerInitialization) -> None:
        """
        Initializes the Frenet planner with the given initialization.

        :param initialization: The initialization for the Frenet planner.
        """
        self._map_api = initialization.map_api
        self._initialize_route_plan(initialization.route_roadblock_ids)
        self._mission_goal = initialization.mission_goal
        # Provisional reference path without an ego anchor — the first
        # roadblock's edge defaults to edges[0], which may not match the lane
        # the ego actually starts in.  We rebuild this on the first call to
        # compute_planner_trajectory() once an ego_state is available.
        self._reference_path = self._build_reference_path()
        self._rs_vals = [pt['rs'] for pt in self._reference_path]
        self._reference_path_anchored = False

    def compute_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """Inherited, see superclass."""
        return self.compute_planner_trajectory(current_input)

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """
        Computes the planner trajectory based on the current input.
        Function to extract current ego state and to use it for conversion from cartesian to frenet
        """
        ego_state, observations = current_input.history.current_state

        # Rebuild the reference path on the first step now that the ego pose
        # is known.  This snaps the first roadblock's edge to the lane the ego
        # currently occupies, instead of the placeholder edges[0] used during
        # initialize().
        if not self._reference_path_anchored:
            self._reference_path = self._build_reference_path(ego_state=ego_state)
            self._rs_vals = [pt['rs'] for pt in self._reference_path]
            self._reference_path_anchored = True

        start_time = ego_state.time_point  # ← current time point in the simulation
        # extract cartesian state
        x     = ego_state.rear_axle.x
        y     = ego_state.rear_axle.y
        theta = ego_state.rear_axle.heading
        v     = ego_state.dynamic_car_state.rear_axle_velocity_2d.x
        v     = max(v, 1e-6)  # Avoid division by zero in curvature calculation
        a     = ego_state.dynamic_car_state.rear_axle_acceleration_2d.x
        # Clamp to planner limits — real ego accel can exceed these (e.g. hard braking at -10 m/s²),
        # which would cause all polynomial candidates to fail the feasibility check at t=0.
        a     = max(min(a, self.MAX_ACCEL), -self.MAX_DECEL)
        kappa = ego_state.dynamic_car_state.angular_velocity / v if v > 1e-6 else 0.0

#TODO: get reference line from route plan and further steps to get trajectory
        # create occupancy map from observations
        # Use map speed limit when available; otherwise apply a conservative
        # urban fallback so the planner doesn't cruise at TARGET_SPEED through
        # speed-limited zones where the map lacks an annotation (e.g. some
        # lane connectors). This is what closed-loop speed_limit_compliance
        # actually rewards.
        speed_limit = self._get_speed_limit(ego_state)
        if speed_limit is None:
            speed_limit = self.DEFAULT_SPEED_FALLBACK
        self._effective_target = min(self.TARGET_SPEED, speed_limit)

        occupancy_map, unique_observations = self._construct_occupancy_map(ego_state, observations)
        self._annotate_occupancy_map(current_input.traffic_light_data, occupancy_map)
        nearest = min(self._reference_path, key=lambda r: (r['rx'] - x)**2 + (r['ry'] - y)**2)

        s_conditions, d_conditions = self.cartesian_to_frenet(
            nearest['rs'], nearest['rx'], nearest['ry'], nearest['rtheta'],
            nearest['rkappa'], nearest['rdkappa'], x, y, v, a, theta, kappa,
        )

        # On tight lane connectors the (1 − κ·d) denominator amplifies
        # s_ddot0 far beyond MAX_ACCEL (e.g. real −3 m/s² → −12 m/s²).
        # Unclamped, every polynomial candidate fails the feasibility check
        # at t=DT → all infeasible → emergency hold mid-turn.
        s_conditions[2] = max(min(s_conditions[2], self.MAX_ACCEL), -self.MAX_DECEL_EMERGENCY)
        d_conditions[2] = max(min(d_conditions[2], self.MAX_ACCEL), -self.MAX_ACCEL)

        # Werling §IV-A allows v_des per candidate; we apply a curvature-based
        # cap globally so velocity-keeping samples ≤ v_kappa_max. The cap
        # comes from the lateral-acceleration limit:
        #     v² · κ ≤ a_lat_max  ⇒  v ≤ sqrt(a_lat_max / |κ_max|)
        # where κ_max is the peak reference curvature over the next ~50 m
        # (a typical Werling longitudinal planning horizon). Without this,
        # the planner cruises through curves and intersection lane-connectors
        # at full speed and overshoots laterally before re-entering the lane.
        a_lat_max = 1.5  # m/s², comfort threshold (Werling-style soft cap)
        lookahead_m = 50.0
        s_now = s_conditions[0]
        max_kappa = 0.0
        for ref_pt in self._reference_path:
            ds = ref_pt['rs'] - s_now
            if ds < 0.0:
                continue
            if ds > lookahead_m:
                break
            k = abs(ref_pt['rkappa'])
            if k > max_kappa:
                max_kappa = k
        if max_kappa > 1e-3:
            v_kappa_cap = math.sqrt(a_lat_max / max_kappa)
            self._effective_target = min(self._effective_target, v_kappa_cap)

        # Cross-traffic yield on lane connectors (starting_left/right_turn).
        #
        # Problem: on a left-turn connector, cross-traffic moving perpendicular
        # to ego's reference path is not represented in the Frenet collision
        # check (it has a large Frenet-d and is gated by _in_lane). If ego
        # proceeds at the kappa-capped speed, it can enter the crossing path
        # of a fast perpendicular vehicle → collision. In reactive mode the
        # IDM agents don't always yield to turning ego.
        #
        # Fix: detect agents within YIELD_RADIUS whose velocity is mostly
        # perpendicular to ego's heading (cross-traffic signature) and cap
        # _effective_target to YIELD_SPEED (slow creep). This keeps ego at the
        # edge of the conflict zone until a gap appears, then proceeds.
        #
        # Only active on LaneConnectors; regular roads are unaffected.
        # The v_par / v_perp criterion avoids triggering for parallel lead
        # vehicles (following_lane_with_lead, stopping_with_lead).
        _YIELD_RADIUS = 18.0   # m — Cartesian detection range
        _YIELD_SPEED  =  2.0   # m/s — creep speed while cross-traffic present
        _YIELD_PERP_RATIO = 0.7  # |v_perp| / |v_par| threshold
        if self._map_api is not None:
            try:
                _ego_pt_yield = Point2D(x, y)
                _lane_yield = self._resolve_ego_lane(_ego_pt_yield)
                if isinstance(_lane_yield, LaneConnector):
                    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks as _DT
                    if isinstance(observations, _DT):
                        for _ag in observations.tracked_objects.tracked_objects:
                            _adx = _ag.center.x - x
                            _ady = _ag.center.y - y
                            if _adx * _adx + _ady * _ady > _YIELD_RADIUS ** 2:
                                continue
                            _aspeed = math.hypot(_ag.velocity.x, _ag.velocity.y)
                            if _aspeed < 1.0:
                                continue
                            # Project agent velocity onto ego heading
                            _v_par  =  _ag.velocity.x * math.cos(theta) + _ag.velocity.y * math.sin(theta)
                            _v_perp = -_ag.velocity.x * math.sin(theta) + _ag.velocity.y * math.cos(theta)
                            if abs(_v_perp) > abs(_v_par) * _YIELD_PERP_RATIO:
                                self._effective_target = min(self._effective_target, _YIELD_SPEED)
                                logger.debug(
                                    f"[yield] cross-traffic at dist={math.hypot(_adx,_ady):.1f}m "
                                    f"v_par={_v_par:.1f} v_perp={_v_perp:.1f} — yield cap={_YIELD_SPEED} m/s"
                                )
                                break
            except Exception:
                pass

        # Detect the nearest lead vehicle. Lane width is relaxed when the ego is
        # inside a lane connector (intersection) so the lead does not get lost
        # there.
        lead = self._detect_lead_vehicle(
            observations, s_conditions[0],
            ego_state=ego_state,
            history=current_input.history,
        )

        # Detect the nearest hard stop line ahead (red traffic light). Activates
        # the Werling stopping-mode polynomial in create_movement_polynomials.
        s_stop = self._detect_stop_line(occupancy_map, self._reference_path, s_conditions[0])

        frenet_paths = self.create_movement_polynomials(
            s_conditions, d_conditions, lead=lead, s_stop=s_stop,
            ego_state=ego_state,
        )
        sorted_valid_paths = self.create_cost_function(frenet_paths, lead=lead)

        return self.create_trajectory(
            self._reference_path, sorted_valid_paths, start_time, ego_state,
            occupancy_map, unique_observations=unique_observations,
            num_poses=self._num_poses, interval_s=self._interval_s, lead=lead,
        )
    
