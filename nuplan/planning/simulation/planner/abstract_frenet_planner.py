import bisect
import logging
import math
from typing import List, Optional, Tuple, Type, Dict

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.geometry.base import CAP_STYLE
from shapely.affinity import translate as shapely_translate

import numpy as np
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.scene_object import SceneObject
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.abstract_map_objects import RoadBlockGraphEdgeMapObject, LaneConnector
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusData, TrafficLightStatusType
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.occupancy_map.abstract_occupancy_map import OccupancyMap
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMapFactory
from nuplan.planning.simulation.planner.abstract_idm_planner import UniqueObjects
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.planner.polynoms import QuinticPolynomial, QuarticPolynomial
logger = logging.getLogger(__name__)


class AbstractFrenetPlanner(AbstractPlanner):
    """
    Abstract Frenet planner class.
    """

    def __init__(self,
                 target_velocity: float,
                 min_gap_to_lead_agent: float,
                 headway_time: float,
                 accel_max: float,
                 decel_max: float,
                 ):
        """
        Initializes the abstract Frenet planner.
        """
        # Lateral
        self.MAX_ROAD_WIDTH = 3.5    # m — half lane width (one side)
        self.D_ROAD_W       = 1.0    # m — step size for lateral offset

        # time horizon
        self.MIN_T = 4.0             # s
        self.MAX_T = 8.0             # s
        # Longitudinal
        self.TARGET_SPEED  = target_velocity    # m/s — desired speed
        self.D_T_S         = 2.0     # m/s — step size for speed

        # time resolution for evaluation
        self.DT            = 0.2     # s — time step for t_vals

        # Feasability limits
        self.MAX_SPEED=target_velocity*1.5
        self.MAX_ACCEL=accel_max
        self.MAX_DECEL=decel_max
        # Higher deceleration limit applied ONLY to Following and Stopping
        # quintics. Werling distinguishes "comfort" decel (Cruise) from the
        # urgency-aware decel used when approaching a stop target. A typical
        # quintic profile has peak |a| ≈ 1.5–2× the average; even a moderate
        # avg decel of 3.5 m/s² (e.g. stopping from 15 m/s in 4 s) hits a
        # peak above 5 m/s² and would be rejected at the standard MAX_DECEL.
        # Bumping to 7 m/s² unlocks those candidates without making Cruise
        # uncomfortable.
        self.MAX_DECEL_EMERGENCY = max(decel_max, 7.0)
        #TODO => how can the weights be tuned? => can be used to tune the behavior of the planner, e.g. more aggressive or more comfortable
        # Cost weights
        self.K_J     = 0.5           # was 0.1 — penalise jerky overshoot profiles in Following mode
        self.K_T     = 0.05          # was 0.1 — lower weight so the optimiser stops biasing toward very short T
        self.K_D     = 10.0          # was 5.0, originally 1.0 — strong lane-keeping bias. With a lead in
                                     # front, the optimiser would otherwise prefer a "swerve past"
                                     # candidate (small lateral overlap with side obstacles) over a
                                     # "stop straight" one. Werling's K_D ∈ [1,10] depending on use case;
                                     # urban / mixed-traffic profiles favour the upper end so a lane
                                     # change is only chosen when its J_lon savings clearly dominate
                                     # K_D · d_T² (e.g. blocked lead in front).
        self.K_S_DOT = 1.0
        self.K_LAT   = 1.0
        self.K_LON   = 1.0

        # Lead vehicle following weights and thresholds
        # Werling distance term: J_follow penalises gap violations; the optimiser
        # naturally outranks any tv that would pierce d_des. No explicit speed match.
        self.K_FOLLOW        = 200.0  # was 50 — stronger penalty for closing-on-lead
                                      # candidates. Makes Cruise tv=v_lead with tight
                                      # gap expensive enough that Stopping-Quintic
                                      # (J_follow ≈ 0) wins earlier → ego starts
                                      # braking when the gap is still safe.
        self.D_MIN_LEAD      = min_gap_to_lead_agent  # minimum safe gap [m] from config
        self.HEADWAY_TIME    = headway_time           # time headway [s], d_des = D_MIN + HEADWAY*v_ego
        self.MAX_LEAD_DIST   = 80.0  # detection range ahead [m]
        self.LANE_HALF_WIDTH = 2.0   # lateral threshold for same-lane classification [m]

        # Stopping mode (Werling §IV-A3): endpoint position with v_T=0
        self.D_MIN_STOP      = 3.0   # minimum *edge-to-edge* gap to a hard stop line [m]
        self.STOP_DETECT_AHEAD = 60.0  # only consider stop lines within this s-range

        # Vehicle-length accounting. D_MIN_LEAD, D_MIN_STOP, and HEADWAY-based
        # gaps are meant edge-to-edge (bumper-to-bumper). Polynomial endpoints
        # and the J_follow soft penalty work with center-to-center s. Therefore
        # the sum of half-lengths must be added when computing endpoints from a
        # hard center-to-center target.
        _pacifica = get_pacifica_parameters()
        self._ego_half_length: float = _pacifica.length / 2.0      # ~2.5 m
        self.LEAD_HALF_LEN_APPROX: float = 2.5  # generic lead vehicle half-length

        # Speed-limit fallback: applied when the map API returns no annotated
        # speed limit (typical in lane connectors / intersections). Conservative
        # urban default ~50 km/h — prevents cruising at TARGET_SPEED through
        # speed-limited zones, which dominates closed-loop speed_limit_compliance.
        self.DEFAULT_SPEED_FALLBACK = 18.0

        # Lead-acceleration estimation: clamp finite-difference estimates of the
        # lead's longitudinal acceleration to physically plausible values.
        # Pacifica peak ≈ ±5 m/s²; tighter clamp protects against single-frame
        # detection noise without losing the genuine braking signal.
        self.MAX_LEAD_ACCEL_CLAMP = 5.0  # m/s²

        self._effective_target: float = target_velocity  # updated each step via _get_speed_limit
        self._rs_vals: List[float] = []  # sorted rs values for binary search in interpolate_reference

        self._occupancy_map_radius: float = 50.0
        self._map_api: Optional[AbstractMap] = None
        self._candidate_lane_edge_ids: Optional[List[str]] = None
        self._route_roadblocks: List[RoadBlockGraphEdgeMapObject] = []
        self._red_light_token = "red_light"

        #*
        # A converter between Cartesian and Frenet coordinate systems
        # author: Wang Zheng (@Aglargil)
        # Reference:
        # - [Optimal Trajectory Generation for Dynamic Street Scenarios in a Frenet Frame]
        # (https://www.researchgate.net/profile/Moritz_Werling/publication/224156269_Optimal_Trajectory_Generation_for_Dynamic_Street_Scenarios_in_a_Frenet_Frame/links/54f749df0cf210398e9277af.pdf)

        
    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def observation_type(self) -> Type[Observation]:
        """Inherited, see superclass."""
        return DetectionsTracks  # type: ignore
    
    def _initialize_route_plan(self, route_roadblock_ids: List[str]) -> None:
        """
        Initializes the route plan with roadblocks.
        :param route_roadblock_ids: A list of roadblock ids that make up the ego's route
        """
        assert self._map_api, "_map_api has not yet been initialized. Please call the initialize() function first!"
        self._route_roadblocks = []
        for id_ in route_roadblock_ids:
            block = self._map_api.get_map_object(id_, SemanticMapLayer.ROADBLOCK)
            block = block or self._map_api.get_map_object(id_, SemanticMapLayer.ROADBLOCK_CONNECTOR)
            self._route_roadblocks.append(block)
        
        self._candidate_lane_edge_ids = [
            edge.id for block in self._route_roadblocks if block for edge in block.interior_edges
        ]

        assert (
            self._route_roadblocks
        ), "Cannot create route plan. No roadblocks were extracted from the given route_roadblock_ids!"


    def _get_speed_limit(self, ego_state: EgoState) -> Optional[float]:
        """
        Queries the speed limit [m/s] of the current lane from the map API.

        Searches both LANE and LANE_CONNECTOR layers (the latter covers
        intersections where regular lane queries return nothing). Prefers
        lanes on the planned route; falls back to any nearby segment.

        Returns None if no speed-limited segment is found near the ego — the
        caller is responsible for substituting a safe default.
        """
        if self._map_api is None:
            return None
        point = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
        # Larger radius: ego may sit off-centre in its lane (e.g. d≈0.3m
        # in nuPlan recordings) and a 2m radius can miss the lane polygon.
        nearby = self._map_api.get_proximal_map_objects(
            point,
            radius=5.0,
            layers=[SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR],
        )
        lanes = list(nearby.get(SemanticMapLayer.LANE, [])) + \
                list(nearby.get(SemanticMapLayer.LANE_CONNECTOR, []))
        if not lanes:
            return None
        if self._candidate_lane_edge_ids:
            route_lanes = [l for l in lanes if l.id in self._candidate_lane_edge_ids]
            candidates = route_lanes if route_lanes else lanes
        else:
            candidates = lanes
        limits = [l.speed_limit_mps for l in candidates if l.speed_limit_mps is not None]
        return min(limits) if limits else None

    def _resolve_ego_lane(self, ego_pt: Point2D):
        """
        Returns the most plausible lane / lane-connector object at the ego
        position, robust against the case where multiple map objects overlap
        at the query point (typical at intersections, where lane-connector
        polygons overlap each other or with regular lanes).

        Selection order:
          1. If exactly one LANE is at the point, use it.
          2. If multiple LANEs overlap, prefer one whose id is on the planned
             route; otherwise fall back to the first.
          3. If no LANE matches, repeat the same logic for LANE_CONNECTOR.
          4. Return None if neither layer yields any object.

        Avoids ``get_one_map_object`` which asserts ≤ 1 match — that assertion
        fires on overlap and crashes the planner.
        """
        if self._map_api is None:
            return None

        def _pick(layer):
            try:
                objs = self._map_api.get_all_map_objects(ego_pt, layer)
            except Exception:
                return None
            objs = list(objs) if objs else []
            if not objs:
                return None
            if len(objs) == 1:
                return objs[0]
            # Prefer the one on the planned route, if known.
            if self._candidate_lane_edge_ids:
                on_route = [o for o in objs if o.id in self._candidate_lane_edge_ids]
                if on_route:
                    return on_route[0]
            return objs[0]

        return _pick(SemanticMapLayer.LANE) or _pick(SemanticMapLayer.LANE_CONNECTOR)

    def _estimate_lead_acceleration(
        self,
        history,
        lead_track_token: str,
        current_v_world,
    ) -> Tuple[float, float]:
        """
        Estimate the lead's world-frame acceleration via finite difference on the
        SimulationHistoryBuffer's past observations.

        Looks up the same `track_token` in the second-most-recent observation and
        computes (v_now − v_prev) / sample_interval. Falls back to (0, 0) when:
          - history is missing or contains fewer than 2 frames
          - the track is not present in the past frame (detection drop)
          - any error occurs during projection

        The result is clamped to ±MAX_LEAD_ACCEL_CLAMP to protect against
        single-frame detection noise.

        :return: (a_world_x, a_world_y) in m/s²
        """
        if history is None:
            return 0.0, 0.0
        dt = getattr(history, 'sample_interval', None)
        if dt is None or dt <= 0.0:
            return 0.0, 0.0
        try:
            past_obs = history.observations
        except Exception:
            return 0.0, 0.0
        if len(past_obs) < 2:
            return 0.0, 0.0

        prev_obs = past_obs[-2]
        if not isinstance(prev_obs, DetectionsTracks):
            return 0.0, 0.0

        prev_v = None
        for past_agent in prev_obs.tracked_objects.tracked_objects:
            if past_agent.track_token == lead_track_token:
                prev_v = past_agent.velocity
                break
        if prev_v is None:
            return 0.0, 0.0

        try:
            a_x = (current_v_world.x - prev_v.x) / dt
            a_y = (current_v_world.y - prev_v.y) / dt
        except Exception:
            return 0.0, 0.0

        cap = self.MAX_LEAD_ACCEL_CLAMP
        a_x = max(-cap, min(cap, a_x))
        a_y = max(-cap, min(cap, a_y))
        return a_x, a_y

    def _detect_lead_vehicle(
        self, observations: Observation, s_ego: float,
        ego_state: Optional[EgoState] = None,
        history=None,
    ) -> Optional[Tuple[float, float, float, str]]:
        """
        Detects the nearest vehicle ahead of the ego on the reference path.

        For each tracked agent the method approximates its Frenet coordinates
        using a linear projection onto the closest reference point.  Filters:
          - the agent must be ahead of the ego  (gap > 0)
          - the agent must be within range      (gap <= MAX_LEAD_DIST)
          - the agent must occupy the ego lane.  Either:
            (a) its centroid is within ±LANE_HALF_WIDTH of the reference, OR
            (b) its centroid is in an adjacent lane BUT its bbox reaches into
                the ego corridor AND it is moving laterally toward the
                reference (a real cut-in, not a parallel-driving neighbour).

        When no qualifying agent is found (e.g. complex geometry, intersection,
        lane change) the method returns None, which disables J_follow and lets
        the planner fall back to its standard behaviour — the safe default.

        :param observations: Current DetectionsTracks observation.
        :param s_ego: Frenet s-coordinate of the ego vehicle.
        :param ego_state: Current EgoState — used to relax the lateral lane
                          corridor when the ego is inside an intersection.
        :param history: Optional SimulationHistoryBuffer — when supplied, the
                        lead's longitudinal acceleration is estimated by finite
                        difference over the last two observation frames.
        :return: (s_lead, v_lead, a_lead, track_token) of the nearest lead vehicle,
                 or None. a_lead (m/s²) is the lead's predicted longitudinal
                 acceleration in the Frenet frame; 0 when no history is available.
        """
        if not isinstance(observations, DetectionsTracks):
            return None

        # Inside a lane connector (intersection) the strict ±LANE_HALF_WIDTH
        # corridor would drop the lead vehicle because connector geometry
        # overlaps neighbouring trajectories. Relax laterally there so that
        # an in-route lead in front of us through an intersection stays
        # tracked. (Werling treats the path as a smooth corridor — this just
        # mirrors that in nuPlan's roadblock/connector data structure.)
        lane_half_width = self.LANE_HALF_WIDTH
        if ego_state is not None and self._map_api is not None:
            try:
                ego_pt = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
                ego_lane_obj = self._resolve_ego_lane(ego_pt)
                # Relax lateral corridor when ego is on a lane connector
                # (intersection); strict LANE-membership is missing there.
                if ego_lane_obj is not None and getattr(ego_lane_obj, 'id', None) is not None:
                    # Heuristic: if it came back as a connector, relax. We can't
                    # easily distinguish without the layer info, so use the
                    # presence of LANE_CONNECTOR objects at this point as the
                    # gate (cheap re-query, returns list).
                    all_lanes = self._map_api.get_all_map_objects(ego_pt, SemanticMapLayer.LANE)
                    if not all_lanes:
                        lane_half_width = self.LANE_HALF_WIDTH * 1.6
            except Exception:
                pass

        best_gap: float = float('inf')
        best: Optional[Tuple[float, float, float, str]] = None

        for agent in observations.tracked_objects.tracked_objects:
            ax = agent.center.x
            ay = agent.center.y

            # Find the reference point closest to this agent
            nearest = min(
                self._reference_path,
                key=lambda r: (r['rx'] - ax) ** 2 + (r['ry'] - ay) ** 2,
            )

            # Linear projection into Frenet coordinates
            dx    = ax - nearest['rx']
            dy    = ay - nearest['ry']
            cos_t = math.cos(nearest['rtheta'])
            sin_t = math.sin(nearest['rtheta'])

            s_agent =  cos_t * dx + sin_t * dy + nearest['rs']  # longitudinal position
            d_agent = -sin_t * dx + cos_t * dy                  # lateral offset

            gap = s_agent - s_ego

            # --- Filters ---
            if gap <= 0.0:                           # agent is behind or at ego position
                continue
            if gap > self.MAX_LEAD_DIST:             # agent is too far ahead to be relevant
                continue

            # Lane-membership test.  Two cases are accepted:
            #   1. The agent's centroid is already in the ego lane
            #      (|d_centroid| <= LANE_HALF_WIDTH).  Normal lead-following.
            #   2. The centroid is in an adjacent lane, but the agent's bbox
            #      reaches into the ego lane AND the agent is moving laterally
            #      toward the ego lane (a real cut-in).  This catches
            #      cut-in vehicles early while ignoring vehicles that simply
            #      drive parallel in the next lane (their bboxes may overlap
            #      the corridor at small angles without ever entering it).
            centroid_in_lane = abs(d_agent) <= lane_half_width
            if not centroid_in_lane:
                try:
                    agent_half_width = agent.box.width / 2.0
                except AttributeError:
                    agent_half_width = 1.0
                near_edge_d = abs(d_agent) - agent_half_width
                bbox_overlaps_lane = near_edge_d <= lane_half_width
                # Lateral velocity in Frenet d-direction.
                d_dot = -sin_t * agent.velocity.x + cos_t * agent.velocity.y
                # Cut-in: d_dot has opposite sign to d_agent (vehicle moving
                # toward the reference line).  Require a minimum lateral speed
                # to avoid noise triggering false positives.
                cutting_in = (d_dot * d_agent < -0.2)
                if not (bbox_overlaps_lane and cutting_in):
                    continue

            # Keep the closest qualifying agent
            if gap < best_gap:
                # Project agent velocity onto the reference direction
                v_lead = cos_t * agent.velocity.x + sin_t * agent.velocity.y
                v_lead = max(v_lead, 0.0)  # treat a reversing lead vehicle as stationary

                # Estimate lead acceleration via finite difference on history.
                a_world_x, a_world_y = self._estimate_lead_acceleration(
                    history, agent.track_token, agent.velocity,
                )
                a_lead = cos_t * a_world_x + sin_t * a_world_y

                best_gap = gap
                best = (s_agent, v_lead, a_lead, agent.track_token)

        return best

    def _detect_stop_line(
        self,
        occupancy_map: OccupancyMap,
        reference_path: List[Dict[str, float]],
        ego_s: float,
    ) -> Optional[float]:
        """
        Find the s-coordinate of the nearest red-light stop line ahead of the ego.

        Red-light lane-connector polygons are inserted into the occupancy map by
        :meth:`_annotate_occupancy_map`. This helper projects each polygon to Frenet
        and returns the *earliest* (smallest-s) vertex that lies ahead of the ego —
        i.e. the line at which the ego must come to a stop. Used to activate the
        Werling stopping-mode polynomial.

        :return: smallest s of a red-light polygon vertex ahead of ego, or None.
        """
        best_s: Optional[float] = None
        for tok in occupancy_map.get_all_ids():
            if not tok.startswith(self._red_light_token):
                continue
            try:
                geom = occupancy_map.get(tok)
                min_s_ahead = float('inf')
                for (vx, vy) in geom.exterior.coords:
                    nr = min(
                        reference_path,
                        key=lambda r, vx=vx, vy=vy: (r['rx'] - vx) ** 2 + (r['ry'] - vy) ** 2,
                    )
                    dx = vx - nr['rx']
                    dy = vy - nr['ry']
                    ct = math.cos(nr['rtheta'])
                    st = math.sin(nr['rtheta'])
                    s_v = ct * dx + st * dy + nr['rs']
                    if ego_s < s_v < min_s_ahead:
                        min_s_ahead = s_v
                if min_s_ahead < float('inf'):
                    if best_s is None or min_s_ahead < best_s:
                        best_s = min_s_ahead
            except Exception:
                continue
        # Ignore stop lines beyond the activation horizon — they get picked up
        # later as the ego approaches.
        if best_s is not None and (best_s - ego_s) > self.STOP_DETECT_AHEAD:
            return None
        return best_s

    def _build_reference_path(self, ego_state: Optional[EgoState] = None) -> List[Dict[str, float]]:
        """
        Builds a continuous reference path from the full route plan.
        For each roadblock, the interior edge geometrically closest to the
        previous edge's end point (or to the ego position for the first block)
        is selected, ensuring a smooth and connected path.

        :param ego_state: Optional current ego state used to anchor the first edge selection.
        :return: A list of dicts with keys (rs, rx, ry, rtheta, rkappa, rdkappa).
        """
        assert self._route_roadblocks, (
            "_route_roadblocks has not yet been initialized. "
            "Please call the initialize() function first!"
        )

        discrete_path = []
        last_endpoint: Optional[Tuple[float, float]] = None
        first_block = True
        # Roadblock ID up to and including which we skip blocks in the route
        # loop below (because their geometry is already covered by the
        # prepended ego lane).  None means "do not skip anything".
        skip_through_rb_id: Optional[str] = None
        # Track the previously chosen edge ID for connectivity-based selection.
        # Initialised from the ego lane so that even when the ego-block is
        # skipped the first *real* block (often a connector) can use backward
        # connectivity to pick the right edge.
        _prev_best_edge_id: Optional[str] = None

        # Anchor for the very first edge: ego position or first edge centroid
        if ego_state is not None:
            last_endpoint = (ego_state.rear_axle.x, ego_state.rear_axle.y)

            # If the route's first roadblock is far ahead of the ego, the Frenet
            # frame would otherwise project the ego at a large lateral offset
            # (chasing the wrong lane).  Prepend the ego's current lane (or
            # lane-connector) so the reference path actually starts where the
            # ego is.
            ego_pt = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
            ego_lane = self._resolve_ego_lane(ego_pt)
            if ego_lane is not None:
                _ep = ego_lane.baseline_path.discrete_path
                _ego_rb = (ego_lane.get_roadblock_id()
                           if hasattr(ego_lane, 'get_roadblock_id') else None)
                _route_rb_ids = [b.id for b in self._route_roadblocks if b is not None]
                in_route = _ego_rb in _route_rb_ids
                logger.warning(
                    f"[ref-anchor] ego_lane id={ego_lane.id} rb={_ego_rb} "
                    f"in_route={in_route} pts={len(_ep)}"
                )
                if _ep:
                    # Trim the lane baseline to only include points AHEAD of
                    # (or very close to) the ego. Prepending the full baseline
                    # includes points behind ego which:
                    #   a) confuse nearest-s lookup (wrong Frenet s₀)
                    #   b) can include junction geometry that drifts off-road
                    # Also validate heading alignment: if the lane's baseline
                    # at the closest point runs opposite to ego's heading, the
                    # map returned a lane oriented against traffic — skip it.
                    _ego_x = ego_state.rear_axle.x
                    _ego_y = ego_state.rear_axle.y
                    _ego_hdg = ego_state.rear_axle.heading
                    _best_i = min(range(len(_ep)),
                                  key=lambda i: (_ep[i].x - _ego_x)**2 + (_ep[i].y - _ego_y)**2)
                    _lane_hdg = _ep[_best_i].heading
                    _hdg_dot = math.cos(self.normalize_angle(_lane_hdg - _ego_hdg))
                    if _hdg_dot < -0.1:
                        # Lane baseline anti-parallel to ego — do not prepend.
                        # Route-based edge selection (below) will find the
                        # correct forward-facing lane.
                        logger.warning(
                            f"[ref-anchor] ego lane id={ego_lane.id} "
                            f"heading anti-parallel (dot={_hdg_dot:.2f}) — skip prepend"
                        )
                        _ep = []
                    else:
                        # Keep a small look-behind (up to 5 pts) for smooth
                        # interpolation at s=0; drop all earlier points.
                        _ep = _ep[max(0, _best_i - 5):]

                if _ep:
                    discrete_path.extend(_ep)
                    last_endpoint = (_ep[-1].x, _ep[-1].y)
                    # Seed the connectivity chain so that the first non-skipped
                    # block (often a LaneConnector block) knows which lane came
                    # before it and can pick the correct connector direction.
                    _prev_best_edge_id = getattr(ego_lane, 'id', None)
                    # If the ego lane belongs to a roadblock that is part of
                    # the route, skip *every* roadblock up to and including
                    # that one.  Earlier roadblocks lie spatially behind the
                    # ego (already driven through); the matching one is
                    # already covered by the prepended ego-lane baseline.
                    if in_route:
                        skip_through_rb_id = _ego_rb

        for block in self._route_roadblocks:
            if block is None:
                continue

            edges = block.interior_edges
            if not edges:
                continue

            if skip_through_rb_id is not None:
                # Drop every roadblock up to and including the one that
                # contains the ego's current lane — those are either behind
                # the ego or already represented by the prepended ego lane.
                if block.id == skip_through_rb_id:
                    skip_through_rb_id = None  # stop skipping after this
                first_block = False
                continue

            if last_endpoint is not None:
                if first_block and ego_state is not None:
                    # Debug log: see how many lanes are available in the first
                    # roadblock and which one we end up choosing relative to ego.
                    _candidates = []
                    for _idx, _e in enumerate(edges):
                        _pts = _e.baseline_path.discrete_path
                        if not _pts:
                            continue
                        _d2 = min(
                            (p.x - last_endpoint[0]) ** 2 + (p.y - last_endpoint[1]) ** 2
                            for p in _pts
                        )
                        _candidates.append((_idx, math.sqrt(_d2), getattr(_e, 'id', '?')))
                    logger.warning(
                        f"[ref-anchor] block edges: {_candidates} | "
                        f"ego=({last_endpoint[0]:.1f},{last_endpoint[1]:.1f})"
                    )

                if first_block:
                    # For the very first roadblock the anchor is the ego pose.
                    # The ego may be anywhere along the block, so comparing to an
                    # edge's start point is meaningless when parallel lanes share
                    # roughly the same start x/y — pick the edge whose *closest
                    # baseline point* is nearest to the ego.  This selects the
                    # lane the ego currently occupies.
                    def _min_pt_dist(edge):
                        pts = edge.baseline_path.discrete_path
                        if not pts:
                            return float('inf')
                        return min(
                            (p.x - last_endpoint[0]) ** 2 + (p.y - last_endpoint[1]) ** 2
                            for p in pts
                        )

                    best_edge = min(edges, key=_min_pt_dist)
                else:
                    # Werling-style continuation: prefer the edge that is
                    # graph-connected to the previously chosen edge. This is
                    # critical for turn/intersection scenarios where two
                    # geometrically-close edges may belong to different
                    # connectors (e.g. straight vs. left-turn). Falls back to
                    # geometric proximity if connectivity info is unavailable.
                    def _start_dist(edge):
                        pts = edge.baseline_path.discrete_path
                        if not pts:
                            return float('inf')
                        p = pts[0]
                        return (p.x - last_endpoint[0]) ** 2 + (p.y - last_endpoint[1]) ** 2

                    prev_edge_id = _prev_best_edge_id  # set before loop or updated each iteration
                    connected: List = []
                    if prev_edge_id is not None:
                        for _e in edges:
                            _incoming = getattr(_e, 'incoming_edges', None)
                            if _incoming is None:
                                continue
                            try:
                                _ids = {ie.id for ie in _incoming}
                            except Exception:
                                continue
                            if prev_edge_id in _ids:
                                connected.append(_e)

                    if connected:
                        best_edge = min(connected, key=_start_dist)
                    else:
                        # Geometry fallback: pick edge whose start-point is
                        # closest to last_endpoint, BUT exclude edges whose
                        # baseline runs anti-parallel to the current direction
                        # of travel. Without this filter the planner can pick
                        # an oncoming-lane connector or wrong-turn connector
                        # that is geometrically close yet goes backwards,
                        # causing driving_direction=0 or drivable_area=0.
                        _forward_edges: List = []
                        if len(discrete_path) >= 2:
                            _prev_hdg = math.atan2(
                                discrete_path[-1].y - discrete_path[-2].y,
                                discrete_path[-1].x - discrete_path[-2].x,
                            )
                            for _e in edges:
                                _pts = _e.baseline_path.discrete_path
                                if len(_pts) < 2:
                                    continue
                                _eh = math.atan2(
                                    _pts[1].y - _pts[0].y,
                                    _pts[1].x - _pts[0].x,
                                )
                                _hdiff = abs(math.atan2(
                                    math.sin(_eh - _prev_hdg),
                                    math.cos(_eh - _prev_hdg),
                                ))
                                if _hdiff < math.pi * 0.75:  # <135° — forward-ish
                                    _forward_edges.append(_e)
                        best_edge = min(
                            _forward_edges if _forward_edges else edges,
                            key=_start_dist,
                        )
            else:
                best_edge = edges[0]  # fallback: first edge

            first_block = False
            _prev_best_edge_id = getattr(best_edge, 'id', None)

            edge_path = best_edge.baseline_path.discrete_path
            if not edge_path:
                continue

            # Avoid duplicating the junction point between two roadblocks
            if discrete_path:
                edge_path = edge_path[1:]

            discrete_path.extend(edge_path)

            # Update anchor to the end of the chosen edge
            if edge_path:
                last_pt = edge_path[-1]
                last_endpoint = (last_pt.x, last_pt.y)

        if len(discrete_path) < 2:
            raise ValueError(
                "Reference path is too short — check route_roadblock_ids and map data."
            )

        # Compute cumulative arc length
        rs_vals = [0.0]
        for i in range(1, len(discrete_path)):
            ds = math.hypot(
                discrete_path[i].x - discrete_path[i - 1].x,
                discrete_path[i].y - discrete_path[i - 1].y,
            )
            rs_vals.append(rs_vals[-1] + ds)

        n = len(discrete_path)

        # Compute curvature (rkappa) via central differences on heading / arc-length
        kappa = [0.0] * n
        for i in range(1, n - 1):
            ds = rs_vals[i + 1] - rs_vals[i - 1]
            if ds > 1e-9:
                dtheta = self.normalize_angle(discrete_path[i + 1].heading - discrete_path[i - 1].heading)
                kappa[i] = dtheta / ds
        kappa[0] = kappa[1]
        kappa[-1] = kappa[-2]

        # Compute curvature rate (rdkappa) via central differences on kappa / arc-length
        dkappa = [0.0] * n
        for i in range(1, n - 1):
            ds = rs_vals[i + 1] - rs_vals[i - 1]
            if ds > 1e-9:
                dkappa[i] = (kappa[i + 1] - kappa[i - 1]) / ds
        dkappa[0] = dkappa[1]
        dkappa[-1] = dkappa[-2]

        return [
            {
                'rs':      rs_vals[i],
                'rx':      discrete_path[i].x,
                'ry':      discrete_path[i].y,
                'rtheta':  discrete_path[i].heading,
                'rkappa':  kappa[i],
                'rdkappa': dkappa[i],
            }
            for i in range(n)
        ]


    def _construct_occupancy_map(
        self, ego_state: EgoState, observation: Observation
        ) -> Tuple[OccupancyMap, UniqueObjects]:
        """
        Constructs an OccupancyMap from Observations.
        :param ego_state: Current EgoState
        :param observation: Observations of other agents and static objects in the scene.
        :return:
            - OccupancyMap.
            - A mapping between the object token and the object itself.
        """
        if isinstance(observation, DetectionsTracks):
            unique_observations = {
                detection.track_token: detection
                for detection in observation.tracked_objects.tracked_objects
                if np.linalg.norm(ego_state.center.array - detection.center.array) < self._occupancy_map_radius
            }
            return (
                STRTreeOccupancyMapFactory.get_from_boxes(list(unique_observations.values())),
                unique_observations,
            )
        else:
            raise ValueError(f"Frenet planner only supports DetectionsTracks. Got {observation.detection_type()}")
    def _annotate_occupancy_map(
        self, traffic_light_data: List[TrafficLightStatusData], occupancy_map: OccupancyMap
    ) -> None:
        """
        Add red light lane connectors on the route plan to the occupancy map. Note: the function works inline, hence,
        the occupancy map will be modified in this function.
        :param traffic_light_data: A list of all available traffic status data.
        :param occupancy_map: The occupancy map to be annotated.
        """
        assert self._map_api, "_map_api has not yet been initialized. Please call the initialize() function first!"
        assert (
            self._candidate_lane_edge_ids is not None
        ), "_candidate_lane_edge_ids has not yet been initialized. Please call the initialize() function first!"
        for data in traffic_light_data:
            if (
                data.status == TrafficLightStatusType.RED
                and str(data.lane_connector_id) in self._candidate_lane_edge_ids
            ):
                id_ = str(data.lane_connector_id)
                lane_conn = self._map_api.get_map_object(id_, SemanticMapLayer.LANE_CONNECTOR)
                occupancy_map.insert(f"{self._red_light_token}_{id_}", lane_conn.polygon)

    @staticmethod
    def cartesian_to_frenet(rs, rx, ry, rtheta, rkappa, rdkappa, x, y, v, a, theta, kappa):
        """
        Convert state from Cartesian coordinate to Frenet coordinate
        Parameters
        ----------
            rs: reference line s-coordinate
            rx, ry: reference point coordinates
            rtheta: reference point heading
            rkappa: reference point curvature
            rdkappa: reference point curvature rate
            x, y: current position
            v: velocity
            a: acceleration
            theta: heading angle
            kappa: curvature

        Returns
        -------
            s_condition: [s(t), s'(t), s''(t)]
            d_condition: [d(s), d'(s), d''(s)]
        """
        dx = x - rx
        dy = y - ry

        cos_theta_r = math.cos(rtheta)
        sin_theta_r = math.sin(rtheta)

        cross_rd_nd = cos_theta_r * dy - sin_theta_r * dx # cross product of reference point direction and vector from reference point to current position; <0 vehicle is right; >0 vehicle is left
        d = math.copysign(math.hypot(dx, dy), cross_rd_nd) # signed distance from current position to reference point

        delta_theta = theta - rtheta
        #tan_delta_theta = math.tan(delta_theta)
        cos_delta_theta = math.cos(delta_theta)

        one_minus_kappa_r_d = 1 - rkappa * d
        d_dot= v*math.sin(delta_theta)
        kappa_r_d_prime = rdkappa * d + rkappa * d_dot

        
        s = rs
        s_dot = v * cos_delta_theta / one_minus_kappa_r_d
        
        delta_theta_prime = one_minus_kappa_r_d / cos_delta_theta * kappa - rkappa

        s_ddot = (a * cos_delta_theta -
                  s_dot * s_dot *
                  (d_dot * delta_theta_prime - kappa_r_d_prime)) / one_minus_kappa_r_d

        d_ddot=a*math.sin(delta_theta) + v * (v * kappa - s_dot * rkappa) * math.cos(delta_theta)

        return [s, s_dot, s_ddot], [d, d_dot, d_ddot]

    @ staticmethod
    def frenet_to_cartesian(rs, rx, ry, rtheta, rkappa, rdkappa, s_condition, d_condition):
            """
            Convert state from Frenet coordinate to Cartesian coordinate

            Parameters
            ----------
                rs: reference line s-coordinate
                rx, ry: reference point coordinates
                rtheta: reference point heading
                rkappa: reference point curvature
                rdkappa: reference point curvature rate
                s_condition: [s(t), s'(t), s''(t)]
                d_condition: [d(t), d'(t), d''(t)]

            Returns
            -------
                x, y: position
                theta: heading angle
                kappa: curvature
                v: velocity
                a: acceleration
            """
            if abs(rs - s_condition[0]) >= 1.0e-6:
                raise ValueError(
                    "The reference point s and s_condition[0] don't match")

            cos_theta_r = math.cos(rtheta)
            sin_theta_r = math.sin(rtheta)

            x = rx - sin_theta_r * d_condition[0]
            y = ry + cos_theta_r * d_condition[0]

            one_minus_kappa_r_d = 1 - rkappa * d_condition[0]

            tan_delta_theta = d_condition[1] / one_minus_kappa_r_d
            delta_theta = math.atan2(d_condition[1], one_minus_kappa_r_d)
            cos_delta_theta = math.cos(delta_theta)

            theta = AbstractFrenetPlanner.normalize_angle(delta_theta + rtheta)

            kappa_r_d_prime = rdkappa * d_condition[0] + rkappa * d_condition[1]

            kappa = (((d_condition[2] + kappa_r_d_prime * tan_delta_theta) *
                    cos_delta_theta * cos_delta_theta) / one_minus_kappa_r_d + rkappa) * \
                cos_delta_theta / one_minus_kappa_r_d

            d_dot = d_condition[1] * s_condition[1]
            v = math.sqrt(one_minus_kappa_r_d * one_minus_kappa_r_d *
                        s_condition[1] * s_condition[1] + d_dot * d_dot)

            delta_theta_prime = one_minus_kappa_r_d / cos_delta_theta * kappa - rkappa

            a = (s_condition[2] * one_minus_kappa_r_d / cos_delta_theta +
                s_condition[1] * s_condition[1] / cos_delta_theta *
                (d_condition[1] * delta_theta_prime - kappa_r_d_prime))

            return x, y, theta, kappa, v, a

    @ staticmethod
    def normalize_angle(angle):
            """
            Normalize angle to [-pi, pi]
            """
            a = math.fmod(angle + math.pi, 2.0 * math.pi)
            if a < 0.0:
                a += 2.0 * math.pi
            return a - math.pi
        
    def seperate_movements(self, trajectory):
        """
        Separates the longitudinal and lateral movements in the trajectory.
        :param trajectory: The trajectory to separate.
        :return: A tuple of (longitudinal_movements, lateral_movements).
        """
        #=> not currently needed, but can be used to separate the longitudinal and lateral movements for the cost function
        raise NotImplementedError("seperate_movements method must be implemented by subclass.")

    def create_movement_polynomials(self, s_conditions, d_conditions, lead=None, s_stop=None, ego_state=None):
        """
        Creates polynomials for the given movements.

        Implements Werling §IV-A: three longitudinal modes share the same lateral
        sampling. Each (d_T, T) combination spawns:

          1. **Velocity-keeping** (cruise) — Quartic with endpoint velocity tv,
             samples a grid of tv ∈ [0, effective_target]. Used on free road.
          2. **Following** — Quintic with endpoint position s_T = s_lead(T) - d_des
             and endpoint velocity v_lead. Active only when ``lead`` is provided.
          3. **Stopping** — Quintic with endpoint position s_T = s_stop - D_MIN_STOP
             and endpoint velocity 0. Active only when ``s_stop`` is provided.

        The cost function evaluates all modes on a common scale and the optimiser
        picks the lowest-cost feasible, collision-free candidate.

        :param s_conditions: Frenet longitudinal state [s, s_dot, s_ddot].
        :param d_conditions: Frenet lateral state [d, d_dot, d_ddot].
        :param lead: Optional (s_lead, v_lead, a_lead, track_token) from _detect_lead_vehicle.
        :param s_stop: Optional absolute s coordinate of a hard stop line ahead.
        :return: A list of candidate path dicts, each tagged with 'mode'.
        """
        frenet_paths = []
        s0, s_dot0, s_ddot0 = s_conditions
        d0, d_dot0, d_ddot0 = d_conditions

        # Velocity-keeping speed grid
        speed_samples = list(np.arange(0.0, self._effective_target, self.D_T_S))
        if not speed_samples or speed_samples[-1] < self._effective_target - 1e-6:
            speed_samples.append(self._effective_target)

        n_lat = int(self.MAX_ROAD_WIDTH / self.D_ROAD_W)
        # Lateral d_T sampling is graded by lead proximity:
        #   gap < 15 m → only d_T = 0 (strict centerline, no swerve at all).
        #                Any lead in front of ego close enough to need braking
        #                should be approached straight; even a small d_T offset
        #                lets the optimiser pick a "barely-miss-the-lead-side"
        #                candidate that visually looks like swerving.
        #   gap < 30 m → narrow band {-1, 0, +1} m, mild tolerance only.
        #   no lead, or gap ≥ 30 m → full range (lane-change capable).
        if lead is not None:
            _gap = lead[0] - s_conditions[0]
            if _gap < 15.0:
                d_T_samples = [0.0]
            elif _gap < 30.0:
                n_lat_eff = min(n_lat, 1)
                d_T_samples = [i * self.D_ROAD_W for i in range(-n_lat_eff, n_lat_eff + 1)]
            else:
                d_T_samples = [i * self.D_ROAD_W for i in range(-n_lat, n_lat + 1)]
        else:
            d_T_samples = [i * self.D_ROAD_W for i in range(-n_lat, n_lat + 1)]

        # Werling §IV-A: at a lane connector (intersection) the reference path
        # is a single connector segment — there are NO adjacent lanes to change
        # into.  Any d_T ≠ 0 on a tight connector can push ego outside the
        # drivable area (observed: soft-fallback with d_T=±1m caused
        # drivable_area=0 because the connector width < 2×d_T on narrow arcs).
        # Restrict to d_T=0 only; the s_ddot-clamping and connector severity-
        # relaxation (applied in create_trajectory) ensure d_T=0 candidates
        # remain feasible and non-severe in normal left/right turn scenarios.
        if ego_state is not None and self._map_api is not None:
            ego_pt = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
            _lane_obj = self._resolve_ego_lane(ego_pt)
            if isinstance(_lane_obj, LaneConnector):
                d_T_samples = [0.0]
                logger.debug("[frenet] on lane connector — d_T restricted to [0.0]")

        T_samples = list(np.arange(self.MIN_T, self.MAX_T + self.DT, self.DT))

        # Virtual stop line from the lead — ALWAYS sampled when a lead is
        # present, regardless of whether the lead is decelerating or still
        # cruising. The Stopping-Quintic targets a fixed position behind the
        # lead's *current* projected stop point:
        #
        #   - If the lead is braking: stop point = where the lead will halt
        #     (predicted via constant-acceleration with stop-clamp).
        #   - If the lead is stationary: stop point = lead's current position.
        #   - If the lead is cruising steadily: stop point = lead's current
        #     position (conservative "if the lead suddenly stopped" plan).
        #
        # The optimiser picks Stopping over Cruise/Following only when J_follow
        # makes Cruise expensive (i.e., gap is getting tight). For far-away
        # leads, Cruise still wins on cost — so this doesn't hurt those cases.
        s_stop_lead_virtual: Optional[float] = None
        if lead is not None:
            _s_l0, _v_l, _a_l, _ = lead
            if _a_l < -0.3 and (-_v_l / _a_l) < self.MAX_T + 2.0:
                _t_stop = -_v_l / _a_l
                s_stop_lead_virtual = _s_l0 + _v_l * _t_stop + 0.5 * _a_l * _t_stop * _t_stop
            else:
                # Lead is either cruising or already stopped — treat current
                # position as the stop target. This gives the planner a
                # "ready to stop behind the lead" option at every step.
                s_stop_lead_virtual = _s_l0

        # Aggregate hard-stop targets with the half-length offset that applies
        # to each obstacle category:
        #   - red-light line is a geometric stop line (no opposing vehicle),
        #     so only the ego half-length is subtracted on top of D_MIN_STOP.
        #   - lead virtual stop is the lead's *center* when stopped — we need
        #     both half-lengths so the ego stops D_MIN_STOP behind the lead's
        #     rear bumper.
        stop_targets: List[Tuple[float, float]] = []
        if s_stop is not None:
            stop_targets.append((s_stop, self._ego_half_length))
        if s_stop_lead_virtual is not None:
            stop_targets.append((s_stop_lead_virtual,
                                 self._ego_half_length + self.LEAD_HALF_LEN_APPROX))

        def _build(long_poly, lat_poly, T, d_T, mode, tv=None, s_target=None):
            t_vals = np.arange(0.0, T + self.DT / 2, self.DT)
            return {
                'lat_poly': lat_poly,
                'long_poly': long_poly,
                't_vals': t_vals,
                's':       [long_poly.calc_position(t) for t in t_vals],
                's_dot':   [long_poly.calc_velocity(t) for t in t_vals],
                's_ddot':  [long_poly.calc_acceleration(t) for t in t_vals],
                'd':       [lat_poly.calc_position(t) for t in t_vals],
                'd_dot':   [lat_poly.calc_velocity(t) for t in t_vals],
                'd_ddot':  [lat_poly.calc_acceleration(t) for t in t_vals],
                'T':        T,
                'd_T':      d_T,
                'tv':       tv if tv is not None else 0.0,
                's_target': s_target,
                'mode':     mode,
            }

        for d_T in d_T_samples:
            for T in T_samples:
                lat_poly = QuinticPolynomial(d0, d_dot0, d_ddot0, d_T, v1=0.0, a1=0.0, T=T)

                # Mode 1: velocity-keeping (cruise) — always sampled
                for tv in speed_samples:
                    long_poly = QuarticPolynomial(s0, s_dot0, s_ddot0, v1=tv, a1=0.0, T=T)
                    frenet_paths.append(_build(long_poly, lat_poly, T, d_T, 'cruise', tv=tv))

                # Mode 2: following — quintic onto desired-gap behind lead.
                # Predict lead position at T with constant-acceleration model,
                # clamped at the lead's stopping point. Endpoint velocity is
                # max(0, v_lead + a_lead·T). The target s subtracts BOTH the
                # desired edge-to-edge gap AND the sum of vehicle half-lengths,
                # so the ego center ends up such that the bumper-to-bumper gap
                # is exactly d_des (without the half-length terms the ego front
                # would overlap the lead rear — root cause of the swerve-and-
                # crash failure in stopping_with_lead).
                if lead is not None:
                    s_lead0, v_lead, a_lead, _ = lead
                    t_stop_lead = (-v_lead / a_lead) if a_lead < 0.0 else float('inf')
                    t_eff    = min(T, t_stop_lead)
                    s_lead_T = s_lead0 + v_lead * t_eff + 0.5 * a_lead * t_eff * t_eff
                    v_lead_T = max(0.0, v_lead + a_lead * T)
                    half_len_sum = self._ego_half_length + self.LEAD_HALF_LEN_APPROX
                    s_target = s_lead_T - (self.D_MIN_LEAD + self.HEADWAY_TIME * v_lead_T + half_len_sum)
                    if s_target > s0 + 0.5:
                        avg_v_required = (s_target - s0) / T
                        if avg_v_required <= self._effective_target + 2.0:
                            try:
                                long_poly = QuinticPolynomial(
                                    s0, s_dot0, s_ddot0, s_target, v_lead_T, 0.0, T
                                )
                                frenet_paths.append(_build(
                                    long_poly, lat_poly, T, d_T, 'follow',
                                    tv=v_lead_T, s_target=s_target,
                                ))
                            except np.linalg.LinAlgError:
                                pass

                # Mode 3: stopping — quintic onto each hard-stop target
                # (red light + predicted lead-stop position). half_offset
                # encodes the geometric correction so the ego center lands
                # such that bumper-to-bumper gap equals D_MIN_STOP.
                for s_stop_target, half_offset in stop_targets:
                    s_target = s_stop_target - (self.D_MIN_STOP + half_offset)
                    if s_target > s0 + 0.5:
                        try:
                            long_poly = QuinticPolynomial(
                                s0, s_dot0, s_ddot0, s_target, 0.0, 0.0, T
                            )
                            frenet_paths.append(_build(
                                long_poly, lat_poly, T, d_T, 'stop',
                                tv=0.0, s_target=s_target,
                            ))
                        except np.linalg.LinAlgError:
                            pass

        # Short-T emergency stop polynomials for tight-gap scenarios.
        #
        # A quintic from (s0, v0, 0) to (s_target, 0, 0) in T=MIN_T=4s is only
        # feasible when s_target >= v0*T/3 ≈ 4m. When the lead is close (e.g.
        # gap<5m) the stop-target falls below this threshold → LinAlgError →
        # only gentle Cruise polynomials survive → insufficient decel → collision.
        #
        # Fix: when the gap is tighter than the natural stopping distance at a
        # moderate 3 m/s² decel, add stop polynomials with shorter T so the
        # endpoint is reachable without backward motion. Only generated for the
        # center-lane (d_T=0) case to keep candidate count small.
        if lead is not None and s_stop_lead_virtual is not None and s_dot0 > 0.3:
            half_len_sum_local = self._ego_half_length + self.LEAD_HALF_LEN_APPROX
            current_gap = lead[0] - s0 - half_len_sum_local
            natural_stop_dist = s_dot0 * s_dot0 / (2.0 * 3.0)  # dist at 3 m/s²
            if current_gap < natural_stop_dist + self.D_MIN_LEAD + 2.0:
                half_off = self._ego_half_length + self.LEAD_HALF_LEN_APPROX
                s_tgt_normal = s_stop_lead_virtual - (self.D_MIN_STOP + half_off)
                # Only needed when the normal target is too close for MIN_T.
                if s_tgt_normal <= s0 + s_dot0 * self.MIN_T / 3.0 + 0.5:
                    # Minimum T for a valid quintic: T >= 3*(s_target-s0)/v0.
                    # Use 80% of that limit to stay comfortably feasible.
                    if s_tgt_normal > s0 + 0.1:
                        s_tgt_used = s_tgt_normal
                    else:
                        # Target behind ego: aim for emergency-decel stopping dist
                        s_tgt_used = s0 + max(0.2, s_dot0 * s_dot0 / (2 * self.MAX_DECEL_EMERGENCY))
                    T_short_max = 3.0 * (s_tgt_used - s0) / max(s_dot0, 0.1) * 0.75
                    T_short_min = max(0.5, s_dot0 / self.MAX_DECEL_EMERGENCY * 1.1)
                    if T_short_max >= T_short_min:
                        lat_poly_emerg = QuinticPolynomial(
                            d0, d_dot0, d_ddot0, 0.0, 0.0, 0.0, max(T_short_max, T_short_min)
                        )
                        for T_s in np.arange(T_short_min, min(T_short_max + 0.1, self.MIN_T), 0.5):
                            try:
                                long_poly_s = QuinticPolynomial(
                                    s0, s_dot0, s_ddot0, s_tgt_used, 0.0, 0.0, T_s
                                )
                                frenet_paths.append(
                                    _build(long_poly_s, lat_poly_emerg, T_s, 0.0, 'stop', tv=0.0, s_target=s_tgt_used)
                                )
                            except np.linalg.LinAlgError:
                                pass

        return frenet_paths

    def create_cost_function(self, frenet_paths, lead=None):
        """
        Evaluates all candidate trajectories and assigns a cost to each.

        :param frenet_paths: List of candidate path dicts from create_movement_polynomials.
        :param lead: Optional (s_lead, v_lead, a_lead, track_token) from
                     _detect_lead_vehicle. When provided a time-parameterised
                     following cost J_follow is added: for each timestep t the
                     lead vehicle is predicted via constant-acceleration (with
                     a stop-clamp so a braking lead never reverses), and any
                     gap below the velocity-dependent safe distance incurs a
                     quadratic penalty.
        :return: List of feasible paths with 'cost' field set, sorted ascending.
        """
        for path in frenet_paths:

            lat_poly  = path['lat_poly']
            long_poly = path['long_poly']
            T         = path['T']
            t_vals    = path['t_vals']
            s         = path['s']
            s_dot     = path['s_dot']
            s_ddot    = path['s_ddot']
            d_T       = path['d_T']
            d         = path['d']
            d_dot     = path['d_dot']
            d_ddot    = path['d_ddot']

            # --- Feasibility checks (hard constraints, skip t=0 which is clamped) ---
            # Following/Stopping modes get a higher decel allowance — these
            # are the trajectories that need to actually halt the ego behind
            # a lead or at a stop line, where the quintic's peak |a| can
            # legitimately exceed the comfort threshold while still being
            # physically and dynamically safe.
            _mode = path.get('mode', 'cruise')
            _decel_limit = (self.MAX_DECEL_EMERGENCY
                            if _mode in ('follow', 'stop')
                            else self.MAX_DECEL)
            if any(v < 0.0 or v > self.MAX_SPEED for v in s_dot[1:]):
                path['cost'] = float('inf')
                continue
            if any(a > self.MAX_ACCEL or a < -_decel_limit for a in s_ddot[1:]):
                path['cost'] = float('inf')
                continue
            if any(abs(a) > self.MAX_ACCEL for a in d_ddot[1:]):
                path['cost'] = float('inf')
                continue

            # --- Standard cost terms ---
            jerk_d = sum(lat_poly.calc_jerk(t) ** 2 for t in t_vals) * self.DT
            jerk_s = sum(long_poly.calc_jerk(t) ** 2 for t in t_vals) * self.DT

            J_lat  = self.K_J * jerk_d + self.K_T * T + self.K_D * d_T ** 2

            # Longitudinal cost (Werling §IV-A): differs per mode.
            #   cruise: penalise tv deviation from effective_target.
            #   follow/stop: endpoint position is satisfied by construction
            #     (quintic targets the exact s_target), so only smoothness and
            #     time penalty remain.
            mode = path.get('mode', 'cruise')
            if mode == 'cruise':
                J_long = self.K_J * jerk_s + self.K_T * T + self.K_S_DOT * (path['tv'] - self._effective_target) ** 2
            else:
                J_long = self.K_J * jerk_s + self.K_T * T

            # --- Lead vehicle following cost (soft constraint) ---
            # At each timestep t the lead vehicle is predicted to be at
            #   s_lead_pred(t) = s_lead + v_lead * t   (constant-velocity assumption)
            # The signed gap between that prediction and the candidate's ego
            # position is computed.  Gaps below D_MIN_LEAD incur a quadratic
            # penalty so that faster (closing) candidates are penalised more,
            # naturally producing a safe-following speed without a hard filter.
            # J_follow = 0 when no lead vehicle is detected (lead is None).
            # Werling "distance" term: predict the lead position with constant
            # acceleration (quadratic) and penalise any candidate that pierces
            # the velocity-dependent safe gap. The acceleration is clamped at
            # the lead's stop time so the prediction never implies reversing.
            # This is the only mechanism that conveys "stay behind the lead"
            # to the optimiser — no IDM gating, no explicit speed match.
            J_follow = 0.0
            if lead is not None:
                s_lead, v_lead, a_lead, _ = lead  # track_token handled in create_trajectory
                t_stop_lead = (-v_lead / a_lead) if a_lead < 0.0 else float('inf')
                half_len_sum = self._ego_half_length + self.LEAD_HALF_LEN_APPROX
                for i, t in enumerate(t_vals):
                    t_eff       = min(t, t_stop_lead)
                    s_lead_pred = s_lead + v_lead * t_eff + 0.5 * a_lead * t_eff * t_eff
                    # Edge-to-edge gap (subtract sum of half-lengths from
                    # center-to-center difference). Compared against D_MIN_LEAD
                    # which is also edge-to-edge per its config semantics.
                    gap         = (s_lead_pred - s[i]) - half_len_sum
                    d_des       = self.D_MIN_LEAD + self.HEADWAY_TIME * max(0.0, s_dot[i])
                    violation   = max(0.0, d_des - gap)
                    J_follow   += violation ** 2 * self.DT

            path['cost'] = (self.K_LAT * J_lat + self.K_LON * J_long
                            + self.K_FOLLOW * J_follow)

        valid = [p for p in frenet_paths if p['cost'] < float('inf')]
        # Sort by total cost; create_trajectory then picks the first
        # candidate that is also free of static obstacles.
        return sorted(valid, key=lambda p: p['cost'])
  
    
    def solve_optimization_problem(self, cost_function):
        """
        Solves the optimization problem defined by the cost function.
        :param cost_function: The cost function to solve.
        :return: The optimal trajectory that minimizes the cost function.
        """
        raise NotImplementedError("solve_optimization_problem method must be implemented by subclass.")
    
    def _project_obstacles_to_frenet_dynamic(
        self,
        occupancy_map: OccupancyMap,
        unique_observations: UniqueObjects,
        reference_path: List[Dict[str, float]],
        lead: Optional[Tuple[float, float, float, str]] = None,
    ) -> Dict[str, Tuple[Polygon, float, float, float]]:
        """
        Project each obstacle to Frenet, and extract its motion components.

        Each entry returns ``(polygon_t0, v_s, v_d, a_s)``:

        - ``polygon_t0``: convex hull of projected vertices at t=0 (conservative).
        - ``v_s, v_d``: world-velocity rotated into local Frenet frame at the
          obstacle's centroid.
        - ``a_s``: longitudinal acceleration along the reference. Non-zero ONLY
          for the lead vehicle (its a_lead is supplied via the ``lead`` argument).
          All other agents default to 0 — no per-agent acceleration source is
          plumbed yet (would require extending ``_estimate_lead_acceleration``
          to every track).

        Static categories — red-light lane connectors and StaticObject entries —
        have v=(0,0), a_s=0 and are handled identically during the per-timestep
        collision check (they simply don't move).

        :return: {token: (polygon_t0, v_s, v_d, a_s)}
        """
        lead_token: Optional[str] = lead[3] if lead is not None else None
        lead_a_s: float = lead[2] if lead is not None else 0.0

        result: Dict[str, Tuple[Polygon, float, float, float]] = {}
        for tok in occupancy_map.get_all_ids():
            try:
                geom = occupancy_map.get(tok)
                sd_pts: List[Tuple[float, float]] = []
                for (vx, vy) in geom.exterior.coords:
                    nr = min(
                        reference_path,
                        key=lambda r, vx=vx, vy=vy: (r['rx'] - vx) ** 2 + (r['ry'] - vy) ** 2,
                    )
                    dx = vx - nr['rx']
                    dy = vy - nr['ry']
                    ct = math.cos(nr['rtheta'])
                    st = math.sin(nr['rtheta'])
                    sd_pts.append((ct * dx + st * dy + nr['rs'], -st * dx + ct * dy))
                if len(sd_pts) < 3:
                    continue
                poly = Polygon(sd_pts).convex_hull
                if not poly.is_valid or poly.is_empty:
                    continue

                # Velocity in Frenet — zero for red lights and static objects
                v_s_obs = 0.0
                v_d_obs = 0.0
                if not tok.startswith(self._red_light_token):
                    agent = unique_observations.get(tok)
                    v_world = getattr(agent, 'velocity', None) if agent is not None else None
                    if v_world is not None:
                        ax = geom.centroid.x
                        ay = geom.centroid.y
                        nr_a = min(
                            reference_path,
                            key=lambda r: (r['rx'] - ax) ** 2 + (r['ry'] - ay) ** 2,
                        )
                        ct_a = math.cos(nr_a['rtheta'])
                        st_a = math.sin(nr_a['rtheta'])
                        v_x = getattr(v_world, 'x', 0.0)
                        v_y = getattr(v_world, 'y', 0.0)
                        v_s_obs =  ct_a * v_x + st_a * v_y
                        v_d_obs = -st_a * v_x + ct_a * v_y

                # Acceleration in Frenet — only the lead has an estimate
                a_s_obs = lead_a_s if (lead_token is not None and tok == lead_token) else 0.0

                result[tok] = (poly, v_s_obs, v_d_obs, a_s_obs)
            except Exception as e:
                logger.warning(f"Frenet projection failed for token {tok[:8]}: {e}")
        return result

    @staticmethod
    def _ego_box_sd(s_c: float, d_c: float, ego_hl: float, ego_hw: float) -> Polygon:
        """Axis-aligned ego bounding box in (s, d) frame at a single instant."""
        return Polygon([
            (s_c - ego_hl, d_c - ego_hw),
            (s_c + ego_hl, d_c - ego_hw),
            (s_c + ego_hl, d_c + ego_hw),
            (s_c - ego_hl, d_c + ego_hw),
        ])

    def create_trajectory(self, reference_path, valid_paths, start_time, ego_state, occupancy_map, unique_observations=None, num_poses=80, interval_s=0.1, lead=None):
        """
        Creates a trajectory from the sorted list of feasible candidates.

        :param reference_path: The reference path for Frenet↔Cartesian conversion.
        :param valid_paths: Candidates sorted by cost (output of create_cost_function).
        :param start_time: Simulation time point at the start of the trajectory.
        :param ego_state: Current ego state.
        :param occupancy_map: Static occupancy map used for collision checking.
        :param num_poses: Number of output poses.
        :param interval_s: Time interval between output poses [s].
        :param lead: Optional (s_lead, v_lead, a_lead, track_token) from _detect_lead_vehicle.
                     The lead vehicle's track_token is excluded from the static collision
                     check because its gap is already managed by J_follow in the cost function.
        :return: The best feasible InterpolatedTrajectory.
        """
        if not valid_paths:
            logger.warning("No valid paths found — all candidates failed feasibility. Using emergency hold.")
            return self._emergency_hold_trajectory(start_time, ego_state, num_poses, interval_s)
        if not reference_path:
            raise ValueError("Reference path is empty.")

        ego_states = []
        vehicle_parameters = get_pacifica_parameters()
        L = vehicle_parameters.wheel_base

        ego_width = ego_state.car_footprint.width
        best = None

        # The lead vehicle is handled via J_follow in the cost function.
        # Two consequences for the static collision check:
        #
        #   1. Exclude the lead token — its t=0 snapshot must not veto forward paths
        #      because the gap is already kept safe by J_follow.
        #
        #   2. Truncate the check polygon at the lead's s-position — the trajectory
        #      beyond the lead is irrelevant (the ego can't go there while the lead
        #      is present) and sweeping past it catches vehicles ahead of the lead,
        #      which would incorrectly block every candidate even on an open road.
        lead_token: Optional[str] = lead[3] if lead is not None else None
        # Truncation point for the per-timestep sweep: once ego's planned s
        # exceeds this value, checking obstacles further ahead is pointless
        # (the ego can't physically pass the lead) and creates false positives.
        # Use lead[0] - 2.0 as a simple threshold; the lead's own polygon is
        # included in obs_at_t and will register overlap when ego genuinely
        # encroaches. The break is placed AFTER the inner overlap-check loop so
        # the boundary ci is still evaluated — fixing the original slow-motion
        # crash where the break fired before lead-overlap could be detected.
        s_polygon_limit: float = (lead[0] - 2.0) if lead is not None else float('inf')

        # ------------------------------------------------------------------
        # Time-resolved collision check in Frenet (s, d, t).
        #
        # Per timestep, every obstacle is translated by its (v_s, v_d) velocity
        # and tested against the ego box at that timestep. Static obstacles
        # (red lights, parked cars, StaticObjects) have v=(0, 0) and behave
        # like the previous t=0 snapshot. Dynamic obstacles (moving agents)
        # naturally resolve "tight pass" situations where a parallel-driving
        # neighbour would otherwise look like a permanent blocker.
        #
        # Outcome:
        #   1. If any candidate is collision-free for all checked timesteps → pick it.
        #   2. Otherwise: pick the candidate with the smallest accumulated overlap
        #      area, provided no early-horizon (t<1.5s) severe overlap occurs.
        #      The metric still suffers, but the trajectory is at least sensible —
        #      far better than an emergency hold for both open- and closed-loop
        #      evaluation (closed-loop re-plans every 0.1s anyway).
        #   3. Only emergency-hold when EVERY candidate has a severe early-horizon
        #      collision (truly nowhere safe to go).
        # ------------------------------------------------------------------
        tok_polys_v: Dict[str, Tuple[Polygon, float, float, float]] = (
            self._project_obstacles_to_frenet_dynamic(
                occupancy_map, unique_observations or {}, reference_path, lead=lead,
            )
        )
        # Fix C: keep the lead in the time-resolved check, but predict its
        # future position with constant acceleration (and a stop-clamp) so the
        # planner correctly rejects trajectories that would actually crash
        # into a braking lead — soft J_follow alone wasn't enough because a
        # Following-Quintic with endpoint at d_des has J_follow ≈ 0 by
        # construction even when its first-0.1s execution undershoots the
        # required deceleration.

        ego_length = ego_state.car_footprint.length
        ego_hw = ego_width / 2
        ego_hl = ego_length / 2

        # Tunable thresholds
        check_stride        = 2     # check every 2 * DT = 0.4 s
        severe_early_t      = 1.5   # s — anything earlier than this is "imminent"
        severe_early_area   = 0.3   # m² — overlap area considered dangerous at t<1.5s
        severe_any_area     = 1.5   # m² — overlap considered dangerous at any time

        # On lane connectors the Frenet projection of nearby vehicles is
        # distorted by reference curvature: a vehicle 3 m lateral in world-
        # space can appear at d ≈ 0.5 m in Frenet. Normal thresholds then
        # make all candidates "severe" → emergency hold mid-turn.
        # Raise thresholds 4× for non-lead vehicles on connectors only.
        _on_connector = False
        if ego_state is not None and self._map_api is not None:
            try:
                _ego_pt_tr = Point2D(ego_state.rear_axle.x, ego_state.rear_axle.y)
                _on_connector = isinstance(self._resolve_ego_lane(_ego_pt_tr), LaneConnector)
            except Exception:
                pass

        # Pre-compute obstacle polygons at each checked timestep index using
        # constant-acceleration prediction (a_s ≠ 0 only for the lead). The
        # stop-clamp `t_eff = min(t, -v_s/a_s)` prevents projecting a braking
        # obstacle into negative-velocity territory.
        max_t_idx = int(self.MAX_T / self.DT) + 1
        check_indices = list(range(0, max_t_idx, check_stride))
        obs_at_t: List[List[Tuple[str, Polygon]]] = []
        for ci in check_indices:
            t = ci * self.DT
            polys_at_t: List[Tuple[str, Polygon]] = []
            for tok, (poly_t0, v_s, v_d, a_s) in tok_polys_v.items():
                if v_s == 0.0 and v_d == 0.0 and a_s == 0.0:
                    polys_at_t.append((tok, poly_t0))
                    continue
                if a_s < 0.0:
                    t_stop = -v_s / a_s
                else:
                    t_stop = float('inf')
                t_eff = min(t, t_stop)
                xoff = v_s * t_eff + 0.5 * a_s * t_eff * t_eff
                yoff = v_d * t  # lateral kept constant-velocity (no a_d source)
                polys_at_t.append((tok, shapely_translate(poly_t0, xoff=xoff, yoff=yoff)))
            obs_at_t.append(polys_at_t)

        # Two-tier soft-collision fallback (Fix 2 — Werling §IV-A):
        # Prefer candidates with |d_T| ≤ D_ROAD_W (stay-in-lane or single-step
        # nudge) over full lane-change offsets.  A full d_T=±3m evasion during
        # a soft-collision event is likely to put ego in an oncoming lane or
        # off-road; a small lateral adjustment (|d_T| ≤ 1 m) is safe.
        # If NO near candidate is non-severe, fall back to the any-d_T best.
        best_soft: Optional[Dict] = None         # Tier-1: |d_T| ≤ D_ROAD_W
        best_soft_far: Optional[Dict] = None     # Tier-2: any d_T (safety net)
        best_soft_overlap: float = float('inf')
        best_soft_far_overlap: float = float('inf')
        # Capture severe-cause for c0 (cheapest candidate) for fallback diagnostics.
        _c0_severe_info: Optional[str] = None

        for cand_idx, candidate in enumerate(valid_paths):
            s_vals = candidate['s']
            d_vals = candidate['d']
            sum_overlap = 0.0
            severe = False

            for ci_idx, ci in enumerate(check_indices):
                if ci >= len(s_vals):
                    break
                t = ci * self.DT
                ego_box = self._ego_box_sd(s_vals[ci], d_vals[ci], ego_hl, ego_hw)
                for _tok, opoly in obs_at_t[ci_idx]:
                    if not ego_box.intersects(opoly):
                        continue
                    a = ego_box.intersection(opoly).area
                    sum_overlap += a
                    # Common d-centre gate used by all severity thresholds below.
                    # Vehicles in adjacent lanes produce Frenet-projection overlaps
                    # due to road curvature — these are NOT real collision threats.
                    # We gate severity on the obstacle's lateral centre relative to
                    # the ego's current d: if it is further than LANE_HALF_WIDTH
                    # away it belongs to a neighbouring lane and must not block all
                    # candidates (which causes oscillating emergency holds).
                    # Exception: the designated lead vehicle is always treated as
                    # in-lane regardless of its d-centre (see below).
                    obs_d_center = (opoly.bounds[1] + opoly.bounds[3]) / 2.0
                    ego_d_now = d_vals[ci]
                    _in_lane = abs(obs_d_center - ego_d_now) < self.LANE_HALF_WIDTH

                    # Lead-aware severity: ANY overlap with the lead vehicle
                    # is treated as severe regardless of area or timestep. The
                    # soft-fallback was designed for parallel-moving neighbours
                    # whose bbox grazes the corridor on curves — a false-
                    # positive case. Driving into the lead is never a false
                    # positive; allowing soft-fallback there produces the
                    # "slow-motion crash" pattern (ego creeps forward over
                    # many replans, each with tiny accepted overlap).
                    if lead_token is not None and _tok == lead_token:
                        if t < severe_early_t:
                            severe = True

                    # Large-area severity — gated by lane membership. On
                    # connectors, Frenet distortion produces apparent overlaps
                    # for vehicles that are physically 3+ m lateral; use 4×
                    # relaxed thresholds there for non-lead vehicles only.
                    _is_lead_tok = (lead_token is not None and _tok == lead_token)
                    _thr_any   = severe_any_area   if (not _on_connector or _is_lead_tok) else severe_any_area   * 4.0
                    _thr_early = severe_early_area if (not _on_connector or _is_lead_tok) else severe_early_area * 4.0
                    if a > _thr_any and _in_lane:
                        severe = True

                    # Early-horizon small-area severity — same gate.
                    if t < severe_early_t and a > _thr_early and _in_lane:
                        severe = True
                    if severe:
                        if cand_idx == 0 and _c0_severe_info is None:
                            _c0_severe_info = (
                                f"t={t:.1f}s tok={_tok[:8]} "
                                f"is_lead={_tok == lead_token} "
                                f"area={a:.3f}m² "
                                f"ego_sd=({s_vals[ci]-s_vals[0]:+.1f},{d_vals[ci]:.2f}) "
                                f"obs_bounds={[round(x,1) for x in opoly.bounds]}"
                            )
                        break
                if severe:
                    break
                # Truncate future timesteps once ego is past the lead's region.
                # Placed AFTER the inner loop so lead-overlap at the boundary ci
                # is still evaluated — the previous early-break caused the
                # "slow-motion crash" by skipping overlap detection at the exact
                # step where ego first entered the lead's box.
                if s_vals[ci] > s_polygon_limit:
                    break

            if sum_overlap == 0.0:
                best = candidate
                break

            # Track best soft-collision fallback among non-severe candidates.
            # BUT: when a lead is close in front, soft-fallback is disabled
            # entirely — any non-zero overlap causes ego to creep forward
            # incrementally into the lead over multiple replans, which is
            # the "slow-motion crash" pattern. With a close lead, only a
            # truly collision-free candidate or emergency hold is acceptable.
            _lead_close = (lead is not None and (lead[0] - valid_paths[0]['s'][0]) < 15.0)
            if not _lead_close and not severe:
                cand_dT = abs(candidate.get('d_T', 0.0))
                if cand_dT <= self.D_ROAD_W:
                    # Tier-1: near-lane candidate (|d_T| ≤ 1 m)
                    if sum_overlap < best_soft_overlap:
                        best_soft_overlap = sum_overlap
                        best_soft = candidate
                else:
                    # Tier-2: full lane-change candidate — only as last resort
                    if sum_overlap < best_soft_far_overlap:
                        best_soft_far_overlap = sum_overlap
                        best_soft_far = candidate

        # Resolve soft fallback: prefer Tier-1 (near-lane) over Tier-2 (far).
        _chosen_soft = best_soft if best_soft is not None else best_soft_far
        _chosen_overlap = best_soft_overlap if best_soft is not None else best_soft_far_overlap

        if best is None and _chosen_soft is not None:
            best = _chosen_soft
            logger.info(
                f"[soft-collision] no collision-free candidate; using best soft fallback "
                f"(overlap={_chosen_overlap:.2f} m², d_T={best.get('d_T', float('nan')):.1f}, "
                f"tv={best.get('tv', float('nan')):.1f}, cost={best['cost']:.1f})."
            )

        if best is None:
            # Diagnostic: report which Frenet obstacles collide with the lowest-cost
            # candidate. Coordinates are at t=0 (obstacle pre-translation) to keep
            # the log compact; timing breakdown can be added if needed.
            if valid_paths:
                c0 = valid_paths[0]
                ego_s0 = c0['s'][0]
                info: List[str] = []
                # Use ego box at t=0 for the diagnostic snapshot
                ego_box0 = self._ego_box_sd(c0['s'][0], c0['d'][0], ego_hl, ego_hw)
                for tok, (poly_t0, v_s, v_d, a_s) in tok_polys_v.items():
                    if not ego_box0.intersects(poly_t0):
                        continue
                    s_min, d_min, s_max, d_max = poly_t0.bounds
                    info.append(
                        f"{tok[:8]}(s=[{s_min - ego_s0:+.0f},{s_max - ego_s0:+.0f}]m,"
                        f"d=[{d_min:.2f},{d_max:.2f}]m,v_s={v_s:.1f},v_d={v_d:.1f},a_s={a_s:.1f})"
                    )
                c0_s_max_rel = max(c0['s']) - ego_s0
                logger.warning(
                    f"[fallback-diag-sd] s_limit_rel={s_polygon_limit - ego_s0:.1f}m | "
                    f"c0_s_max_rel={c0_s_max_rel:.1f}m | "
                    f"ego_d0={c0['d'][0]:.2f}m | "
                    f"c0(d_T={c0.get('d_T', float('nan')):.1f},"
                    f"tv={c0.get('tv', float('nan')):.1f},cost={c0['cost']:.1f}) | "
                    f"severe_cause: {_c0_severe_info} | "
                    f"blocking_t0: {info}"
                )

            logger.warning(
                f"All candidates have severe early-horizon collision "
                f"(lead={lead_token}, occ_size={occupancy_map.size}). "
                f"Applying emergency deceleration."
            )
            return self._emergency_hold_trajectory(start_time, ego_state, num_poses, interval_s)
        
        T_max = best['t_vals'][-1]
        nuplan_t_vals = [i * interval_s for i in range(num_poses)]

        # Precompute end-of-polynomial state for extrapolation past T_max.
        # Without this the output trajectory freezes at the polynomial's end,
        # which makes the planner's 8s prediction lag the expert by tens of
        # metres in open-loop evaluations (the optimiser prefers short T to
        # minimise K_T * T, but we still need to fill all num_poses samples).
        _s_end       = best['long_poly'].calc_position(T_max)
        _s_dot_end   = best['long_poly'].calc_velocity(T_max)
        _d_end       = best['lat_poly'].calc_position(T_max)

        for t in nuplan_t_vals:
            if t <= T_max:
                s      = best['long_poly'].calc_position(t)
                s_dot  = best['long_poly'].calc_velocity(t)
                s_ddot = best['long_poly'].calc_acceleration(t)
                d      = best['lat_poly'].calc_position(t)
                d_dot  = best['lat_poly'].calc_velocity(t)
                d_ddot = best['lat_poly'].calc_acceleration(t)
            else:
                # Constant-velocity extrapolation along the reference path
                # past the polynomial horizon.  Lateral motion has already
                # converged to d_T by t=T_max, so we hold d constant.
                dt     = t - T_max
                s      = _s_end + _s_dot_end * dt
                s_dot  = _s_dot_end
                s_ddot = 0.0
                d      = _d_end
                d_dot  = 0.0
                d_ddot = 0.0

           # find reference point on the reference line for the current s
            #ref = min(reference_path, key=lambda r, s=s: abs(r['rs'] - s))
            ref = self.interpolate_reference(reference_path, s)
            s_condition = [ref['rs'], s_dot, s_ddot]
            s_dot_val = s_dot
            d_prime  = d_dot  / s_dot_val if abs(s_dot_val) > 1e-6 else 0.0
            d_pprime = d_ddot / s_dot_val if abs(s_dot_val) > 1e-6 else 0.0
            d_condition = [d, d_prime, d_pprime]
            
            # Convert Frenet coordinates back to Cartesian coordinates for each point in the trajectory
            x, y, theta, kappa, v, a = self.frenet_to_cartesian(
                ref['rs'], ref['rx'], ref['ry'], ref['rtheta'], 
                ref['rkappa'], ref['rdkappa'],
                s_condition, d_condition
            )

            if v < 0.0:
                logger.warning(f"Negative velocity v={v:.3f} at t={t:.2f}s — clamping to 0.")
                v = 0.0

            time_point = TimePoint(start_time.time_us + int(t * 1e6))
            tire_steering_angle = math.atan(kappa * L)

            ego_state_built = EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(x, y, theta),
                rear_axle_velocity_2d=StateVector2D(v, 0.0),
                rear_axle_acceleration_2d=StateVector2D(a, 0.0),
                tire_steering_angle=tire_steering_angle,
                time_point=time_point,
                vehicle_parameters=vehicle_parameters
            )
            ego_states.append(ego_state_built)

        return InterpolatedTrajectory(ego_states)

    def _emergency_hold_trajectory(self, start_time, ego_state, num_poses: int, interval_s: float) -> InterpolatedTrajectory:
        """Decelerate to standstill along the active reference, pulling d → 0.

        Uses MAX_DECEL_EMERGENCY (not comfort MAX_DECEL) — this IS the emergency
        path. Stopping distance v²/(2·a_e): v=5→1.8 m, v=10→7.1 m.

        Lateral handling: previously integrated forward along ego heading, which
        compounded lateral drift when emergency was triggered mid-lane-change
        (changing_lane: ego_d0 drifted 3.07 → 4.68 m over ~25 s and left the
        drivable area). Now propagate along the reference tangent and pull the
        lateral offset exponentially back to lane centre. For ego already on
        lane centre (|d0| ≪ 1 m, heading ≈ rtheta) the trajectory is numerically
        equivalent to the old behaviour, so following_lane_with_lead /
        high_magnitude_speed / stopping_with_lead are unaffected.
        """
        vehicle_parameters = get_pacifica_parameters()
        decel = self.MAX_DECEL_EMERGENCY
        v0 = max(ego_state.dynamic_car_state.rear_axle_velocity_2d.x, 0.0)
        t_stop = v0 / decel if v0 > 0 else 0.0

        # Inline ego → Frenet projection on active reference (same pattern as
        # the lead-detection projection elsewhere in this file).
        use_reference = (
            getattr(self, '_reference_path', None) is not None
            and len(self._reference_path) >= 2
        )
        ex = ego_state.rear_axle.x
        ey = ego_state.rear_axle.y
        theta0 = ego_state.rear_axle.heading
        if use_reference:
            nearest = min(
                self._reference_path,
                key=lambda r: (r['rx'] - ex) ** 2 + (r['ry'] - ey) ** 2,
            )
            cos_t = math.cos(nearest['rtheta'])
            sin_t = math.sin(nearest['rtheta'])
            dx = ex - nearest['rx']
            dy = ey - nearest['ry']
            s0 =  cos_t * dx + sin_t * dy + nearest['rs']
            d0 = -sin_t * dx + cos_t * dy
        else:
            s0 = 0.0
            d0 = 0.0

        # Lateral relaxation time constant. τ=1.5 s ⇒ on |d0|=3 m the initial
        # lateral correction is ~2 m/s (well below comfort lateral acc when
        # combined with decel). On |d0|≈0 it is a no-op.
        tau = 1.5
        L = vehicle_parameters.wheel_base

        ego_states = []
        for i in range(num_poses):
            t = i * interval_s
            if t < t_stop:
                v_long  = v0 - decel * t
                ds      = v0 * t - 0.5 * decel * t * t
                s_ddot  = -decel
            else:
                v_long  = 0.0
                s_ddot  = 0.0
                ds      = v0 * t_stop - 0.5 * decel * t_stop * t_stop

            if use_reference:
                # Exponential lateral pull-to-centre. d_dot and d_ddot are time
                # derivatives; frenet_to_cartesian needs d' = dd/ds, d'' = d²d/ds²,
                # so we apply chain rule and degrade gracefully when s_dot → 0.
                d_t      =  d0 * math.exp(-t / tau)
                d_dot_t  = -d0 / tau * math.exp(-t / tau)
                d_ddot_t =  d0 / (tau * tau) * math.exp(-t / tau)
                if abs(v_long) > 1e-3:
                    d_prime  = d_dot_t / v_long
                    d_pprime = (d_ddot_t * v_long - d_dot_t * s_ddot) / (v_long ** 3)
                else:
                    # After stop: hold lateral state; frenet→cartesian uses
                    # d, d', d'' purely for geometric reconstruction, so d'=d''=0
                    # gives a stationary pose at d_t.
                    d_prime  = 0.0
                    d_pprime = 0.0

                ref = self.interpolate_reference(self._reference_path, s0 + ds)
                x, y, theta, kappa, v, a = self.frenet_to_cartesian(
                    ref['rs'], ref['rx'], ref['ry'], ref['rtheta'],
                    ref['rkappa'], ref['rdkappa'],
                    [ref['rs'], v_long, s_ddot],
                    [d_t, d_prime, d_pprime],
                )
                if v < 0.0:
                    v = 0.0
                tire_steering_angle = math.atan(kappa * L)
            else:
                # Legacy fallback when no reference is available.
                x = ex + ds * math.cos(theta0)
                y = ey + ds * math.sin(theta0)
                theta = theta0
                v = v_long
                a = s_ddot
                tire_steering_angle = 0.0

            time_point = TimePoint(start_time.time_us + int(t * 1e6))
            ego_states.append(EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(x, y, theta),
                rear_axle_velocity_2d=StateVector2D(v, 0.0),
                rear_axle_acceleration_2d=StateVector2D(a, 0.0),
                tire_steering_angle=tire_steering_angle,
                time_point=time_point,
                vehicle_parameters=vehicle_parameters,
            ))
        return InterpolatedTrajectory(ego_states)

    def interpolate_reference(self, reference_path, s):
        """
        Interpolates the reference path to find the reference point for a given s.
        Uses binary search on the pre-built _rs_vals index for O(log n) lookup.
        :param reference_path: The reference path to interpolate.
        :param s: The s-coordinate to find the reference point for.
        :return: The interpolated reference point.
        """
        if s <= reference_path[0]['rs']:
            return dict(reference_path[0], rs=s)
        if s >= reference_path[-1]['rs']:
            return dict(reference_path[-1], rs=s)

        # Binary search: find the index of the segment containing s
        i = bisect.bisect_right(self._rs_vals, s) - 1
        i = max(0, min(i, len(reference_path) - 2))
        ref1, ref2 = reference_path[i], reference_path[i + 1]

        # Linear interpolation
        ratio = (s - ref1['rs']) / (ref2['rs'] - ref1['rs'])
        dtheta = self.normalize_angle(ref2['rtheta'] - ref1['rtheta'])

        return {
            'rs':      s,
            'rx':      ref1['rx']      + ratio * (ref2['rx']      - ref1['rx']),
            'ry':      ref1['ry']      + ratio * (ref2['ry']      - ref1['ry']),
            'rtheta':  self.normalize_angle(ref1['rtheta'] + ratio * dtheta),
            'rkappa':  ref1['rkappa']  + ratio * (ref2['rkappa']  - ref1['rkappa']),
            'rdkappa': ref1['rdkappa'] + ratio * (ref2['rdkappa'] - ref1['rdkappa']),
        }


    def tuning_parameters(self):
        """
        Returns the tuning parameters for the planner.
        :return: A dictionary of tuning parameters.
        """
        raise NotImplementedError("tuning_parameters method must be implemented by subclass.")



# only relevant for frenet corridor planner:
# def _get_expanded_ego_path(
#     self,
#     ego_state: EgoState,
#     current_s: float,        
#     lookahead_s: float,      
# ) -> Polygon:
#     """
#     Returns the ego's expanded corridor path as a Polygon.
#     :param ego_state: Current ego state.
#     :param current_s: Current progress along the reference path [m].
#     :param lookahead_s: How far ahead to look [m].
#     :return: A polygon representing the drivable corridor.
#     """
#     assert self._reference_path is not None, "Reference path not initialized!"
    
#     ego_footprint = ego_state.car_footprint

#     ref_points = [
#         (pt.x, pt.y)
#         for pt in self._reference_path
#         if current_s <= pt.s <= current_s + lookahead_s 
#     ]

#     if len(ref_points) < 2:
#         return ego_state.car_footprint.geometry

#     ref_linestring = LineString(ref_points)

#     corridor_width = ego_footprint.width / 2 + self.CORRIDOR_MARGIN
#     expanded_corridor = ref_linestring.buffer(corridor_width, cap_style=CAP_STYLE.square)

#     return unary_union([expanded_corridor, ego_state.car_footprint.geometry])