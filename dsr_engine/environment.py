# dsr_engine/environment.py

import pickle
import math
import numpy as np
import networkx as nx
import gymnasium as gym
from gymnasium import spaces
import os
import sys
import csv
from datetime import datetime
from typing import Dict, Any, List, Set, Tuple
from itertools import combinations, product

from .components import Scenario

class DSREnvironment(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, scenario_path: str):
        super().__init__()
        
        # Initialize logging
        self.log_file = None
        self.original_stdout = sys.stdout
        self.log_buffer = []
        
        # Initialize CSV logging
        self.csv_file = None
        self.csv_writer = None
        self.scenario_name = os.path.basename(scenario_path).split('.')[0] if isinstance(scenario_path, str) else "scenario"
        
        # Track LLM failures for CSV logging
        self.llm_failures_this_timestep = []

        if isinstance(scenario_path, str):
            # Original behavior: load from file path
            with open(scenario_path, "rb") as f:
                self.scenario = pickle.load(f)
        else:
            # New behavior: use scenario object directly
            self.scenario = scenario_path

        self.power_graph = nx.Graph()
        self.power_graph.add_weighted_edges_from(self.scenario.power_edges, weight='distance')
        self.road_graph = self.power_graph.copy()
        self.road_graph.add_weighted_edges_from(self.scenario.road_only_edges, weight='distance')
        self.travel_dist = dict(nx.all_pairs_dijkstra_path_length(self.road_graph, weight='distance'))
        self.shortest_paths = dict(nx.all_pairs_dijkstra_path(self.road_graph, weight='distance'))
        self.node_to_idx = {name: i for i, name in enumerate(self.road_graph.nodes)}
        self.idx_to_node = {i: name for name, i in self.node_to_idx.items()}
        
        # Combine crews and MPS as agents
        all_agents = {**self.scenario.crews, **self.scenario.mps}
        self.agent_to_idx = {name: i for i, name in enumerate(all_agents)}
        self.crew_to_idx = {name: i for i, name in enumerate(self.scenario.crews)}
        self.mps_to_idx = {name: i for i, name in enumerate(self.scenario.mps)}
        
        self.dp_to_idx = {name: i for i, name in enumerate(self.scenario.damage_points)}
        self.switch_to_idx = {name: i for i, name in enumerate(self.scenario.switches)}
        self._action_map = self._create_action_map()
        self.action_space = spaces.Discrete(len(self._action_map))
        self.observation_space = spaces.Dict({
            "agents": spaces.Box(low=0, high=1, shape=(len(self.agent_to_idx), 4), dtype=np.float32),
            "damages": spaces.Box(low=0, high=1, shape=(len(self.dp_to_idx), 2), dtype=np.float32),
            "switches": spaces.Box(low=0, high=1, shape=(len(self.switch_to_idx), 1), dtype=np.float32),
        })
        self.cumulative_reward = 0.0

        # Track road closures for human-in-the-loop updates
        self.closed_roads = set()  # Set of tuples (node1, node2) for closed roads

        # Track speed zones for dynamic speed modifications
        self.speed_zones = {}  # {('N1', 'N2'): {'modifier': 0.5, 'reason': 'congestion'}}

        self.reset()

    def _create_action_map(self) -> Dict[int, Dict[str, Any]]:
        """Action map creation with restricted MPS connection nodes"""
        action_map = {}
        idx = 0
        
        # Actions for repair crews
        for crew_name in self.scenario.crews:
            for node_name in self.road_graph.nodes:
                action_map[idx] = {"agent": crew_name, "type": "MOVE", "target": node_name}
                idx += 1
            for dp_name in self.scenario.damage_points:
                action_map[idx] = {"agent": crew_name, "type": "REPAIR", "target": dp_name}
                idx += 1
        
        # Actions for MPS - RESTRICTED TO N-NODES ONLY
        for mps_name in self.scenario.mps:
            # Movement - can still move to any node for routing
            for node_name in self.road_graph.nodes:
                action_map[idx] = {"agent": mps_name, "type": "MOVE", "target": node_name}
                idx += 1
            
            # Connection - ONLY to N-nodes (N1, N2, ..., N13)
            for node_name in self.road_graph.nodes:
                if node_name.startswith('N') and node_name[1:].isdigit():  # Only N1, N2, ..., N13
                    action_map[idx] = {"agent": mps_name, "type": "CONNECT", "target": node_name}
                    idx += 1
                    action_map[idx] = {"agent": mps_name, "type": "DISCONNECT", "target": node_name}
                    idx += 1
        
        # System actions
        for switch_name in self.scenario.switches:
            action_map[idx] = {"agent": "system", "type": "TOGGLE_SWITCH", "target": switch_name}
            idx += 1
        action_map[idx] = {"agent": "system", "type": "NO-OP"}
        idx += 1
        return action_map

    def _get_obs(self) -> Dict[str, np.ndarray]:
        agent_obs = np.zeros(self.observation_space["agents"].shape, dtype=np.float32)
        
        # Crew observations
        for name, i in self.crew_to_idx.items():
            crew_obj = self.scenario.crews[name]
            location_tuple = self.agent_states[name]['location']
            loc_type = location_tuple[0]
            if loc_type == 'NODE':
                node_name = location_tuple[1]
            elif loc_type == 'EDGE':
                node_name = location_tuple[1]
            else:
                node_name = self.idx_to_node[0]
            agent_obs[i, 0] = self.node_to_idx[node_name] / len(self.node_to_idx)
            agent_obs[i, 1] = self.agent_states[name]['resources'] / crew_obj.resource
            agent_obs[i, 2] = 1.0 if self.agent_states[name]['task'] == 'REPAIR' else 0.0
            agent_obs[i, 3] = 0.0  # MPS indicator (0 for crews)
        
        # MPS observations  
        for name, i in self.mps_to_idx.items():
            mps_obj = self.scenario.mps[name]
            idx = len(self.crew_to_idx) + i  # Offset by number of crews
            location_tuple = self.agent_states[name]['location']
            loc_type = location_tuple[0]
            if loc_type == 'NODE':
                node_name = location_tuple[1]
            elif loc_type == 'EDGE':
                node_name = location_tuple[1]
            else:
                node_name = self.idx_to_node[0]
            agent_obs[idx, 0] = self.node_to_idx[node_name] / len(self.node_to_idx)
            agent_obs[idx, 1] = self.agent_states[name]['resources'] / mps_obj.resource
            agent_obs[idx, 2] = 1.0 if self.agent_states[name]['task'] == 'CONNECTED' else 0.0
            agent_obs[idx, 3] = 1.0  # MPS indicator (1 for MPS)
        
        damage_obs = np.zeros(self.observation_space["damages"].shape, dtype=np.float32)
        for name, i in self.dp_to_idx.items():
            dp_obj = self.scenario.damage_points[name]
            damage_obs[i, 0] = self.damage_work_left[name] / dp_obj.demand if dp_obj.demand > 0 else 0.0
            damage_obs[i, 1] = dp_obj.capacity
        switch_obs = np.zeros(self.observation_space["switches"].shape, dtype=np.float32)
        for name, i in self.switch_to_idx.items():
            switch_obs[i, 0] = 1.0 if self.switch_states[name] else 0.0
        return {"agents": agent_obs, "damages": damage_obs, "switches": switch_obs}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.timestep = 0
        self.cumulative_reward = 0.0
        
        # Initialize states for all agents (crews + MPS)
        self.agent_states = {}
        
        # Initialize crew states
        for name, crew in self.scenario.crews.items():
            self.agent_states[name] = {
                'location': ('NODE', crew.start_node),
                'resources': crew.resource,
                'task': 'IDLE',
                'task_target': None,
                'agent_type': 'CREW'
            }
        
        # Initialize MPS states
        for name, mps in self.scenario.mps.items():
            self.agent_states[name] = {
                'location': ('NODE', mps.start_node),
                'resources': mps.resource,
                'task': 'IDLE',
                'task_target': None,
                'agent_type': 'MPS',
                'connected_node': None,  # Node where MPS is providing power
                'power_output': 0.0,     # Current power output
                'reactive_output': 0.0   # Current reactive power output
            }
        
        # Keep crew_states for backward compatibility
        self.crew_states = {name: state for name, state in self.agent_states.items() 
                           if state['agent_type'] == 'CREW'}
        
        self.damage_work_left = {
            name: dp.demand for name, dp in self.scenario.damage_points.items()
        }
        self.switch_states = {
            name: switch.is_closed for name, switch in self.scenario.switches.items()
        }
        
        # CSV logging will be initialized when setup_logging is called

        return self._get_obs(), {}

    def close_road(self, node1: str, node2: str) -> bool:
        """
        Close a road edge, preventing travel through it.
        Returns True if successful, False if edge doesn't exist or is already closed.
        """
        # Normalize edge representation (undirected graph)
        edge = tuple(sorted([node1, node2]))

        # Check if edge exists in road graph
        if not self.road_graph.has_edge(node1, node2):
            self.log_message(f"[ROAD CLOSURE] WARNING: Edge {node1}<->{node2} does not exist in road network")
            return False

        # Check if already closed
        if edge in self.closed_roads:
            self.log_message(f"[ROAD CLOSURE] WARNING: Road {node1}<->{node2} is already closed")
            return False

        # Remove edge from road graph
        self.road_graph.remove_edge(node1, node2)
        self.closed_roads.add(edge)

        # Recompute travel distances and shortest paths
        self.travel_dist = dict(nx.all_pairs_dijkstra_path_length(self.road_graph, weight='distance'))
        self.shortest_paths = dict(nx.all_pairs_dijkstra_path(self.road_graph, weight='distance'))

        self.log_message(f"[ROAD CLOSURE] [OK] Road {node1}<->{node2} closed successfully")
        self.log_message(f"[ROAD CLOSURE] Travel distances and paths recomputed")

        return True

    def open_road(self, node1: str, node2: str) -> bool:
        """
        Re-open a previously closed road edge.
        Returns True if successful, False if edge wasn't closed or doesn't exist in original network.
        """
        # Normalize edge representation
        edge = tuple(sorted([node1, node2]))

        # Check if road is actually closed
        if edge not in self.closed_roads:
            self.log_message(f"[ROAD OPENING] WARNING: Road {node1}<->{node2} is not currently closed")
            return False

        # Find the original edge distance from scenario data
        original_distance = None
        for edge_data in self.scenario.power_edges + self.scenario.road_only_edges:
            if (edge_data[0] == node1 and edge_data[1] == node2) or (edge_data[0] == node2 and edge_data[1] == node1):
                original_distance = edge_data[2]
                break

        if original_distance is None:
            self.log_message(f"[ROAD OPENING] ERROR: Cannot find original distance for edge {node1}<->{node2}")
            return False

        # Re-add edge to road graph with original distance
        self.road_graph.add_edge(node1, node2, distance=original_distance)
        self.closed_roads.remove(edge)

        # Recompute travel distances and shortest paths
        self.travel_dist = dict(nx.all_pairs_dijkstra_path_length(self.road_graph, weight='distance'))
        self.shortest_paths = dict(nx.all_pairs_dijkstra_path(self.road_graph, weight='distance'))

        self.log_message(f"[ROAD OPENING] [OK] Road {node1}<->{node2} reopened successfully")
        self.log_message(f"[ROAD OPENING] Travel distances and paths recomputed")

        return True

    def set_speed_zones(self, speed_zones: dict):
        """
        Set speed zones with modifiers for specific road sections.

        Args:
            speed_zones: Dict mapping edges to speed modifiers
                        {('N1', 'N2'): {'modifier': 0.5, 'reason': 'congestion'}}
        """
        self.speed_zones = {}

        for edge, config in speed_zones.items():
            # Normalize edge representation (both directions)
            edge_normalized = tuple(sorted(edge))

            # Validate edge exists
            if not self.road_graph.has_edge(edge[0], edge[1]):
                self.log_message(f"[SPEED ZONE] WARNING: Edge {edge[0]}<->{edge[1]} does not exist")
                continue

            self.speed_zones[edge_normalized] = config
            modifier = config['modifier']
            reason = config.get('reason', 'Speed modification')

            self.log_message(f"[SPEED ZONE] {edge[0]}<->{edge[1]}: {modifier}x speed ({reason})")

        # Recompute travel distances with speed zones
        self._recompute_travel_distances_with_speed_zones()

    def _recompute_travel_distances_with_speed_zones(self):
        """
        Recompute travel distances accounting for speed zones.
        Speed zones modify effective distance: effective_dist = original_dist / speed_modifier
        """
        # Create a modified graph with adjusted edge weights
        modified_graph = self.road_graph.copy()

        for edge, config in self.speed_zones.items():
            modifier = config['modifier']
            node1, node2 = edge

            if modified_graph.has_edge(node1, node2):
                original_distance = modified_graph[node1][node2]['distance']
                # Effective distance increases when speed decreases
                effective_distance = original_distance / modifier
                modified_graph[node1][node2]['distance'] = effective_distance

                self.log_message(f"[SPEED ZONE] {node1}<->{node2}: "
                               f"original={original_distance:.1f}, "
                               f"effective={effective_distance:.1f} "
                               f"(modifier={modifier})")

        # Recompute shortest paths and distances with modified weights
        self.travel_dist = dict(nx.all_pairs_dijkstra_path_length(modified_graph, weight='distance'))
        self.shortest_paths = dict(nx.all_pairs_dijkstra_path(modified_graph, weight='distance'))

        self.log_message(f"[SPEED ZONE] [OK] Travel distances recomputed with {len(self.speed_zones)} speed zones")

    def clear_speed_zones(self):
        """Clear all speed zones and recompute normal travel distances."""
        self.speed_zones = {}
        self.travel_dist = dict(nx.all_pairs_dijkstra_path_length(self.road_graph, weight='distance'))
        self.shortest_paths = dict(nx.all_pairs_dijkstra_path(self.road_graph, weight='distance'))
        self.log_message(f"[SPEED ZONE] [OK] All speed zones cleared")

    def _initialize_csv_logging(self):
        """Initialize CSV file for timestep logging"""
        # Close existing CSV file if open
        if self.csv_file:
            self.csv_file.close()

        # Create organized directory structure
        base_metrics_dir = "metrics"
        scenario_dir = os.path.join(base_metrics_dir, self.scenario_name)
        timestep_rewards_dir = os.path.join(scenario_dir, "timestep_rewards")

        # Create directories if they don't exist
        os.makedirs(timestep_rewards_dir, exist_ok=True)

        # Create CSV filename with model name prefix, timestamp, and unique process ID
        # Include microseconds and PID to prevent collisions when running parallel processes
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        microseconds = now.strftime("%f")[:3]  # First 3 digits of microseconds (milliseconds)
        pid = os.getpid()
        unique_id = f"{timestamp}_{microseconds}_{pid}"

        # Use model name if available, otherwise use default
        if hasattr(self, 'clean_model_name') and self.clean_model_name:
            csv_filename = os.path.join(timestep_rewards_dir, f"{self.clean_model_name}_{self.scenario_name}_timestep_log_{unique_id}.csv")
        else:
            # Fallback for backward compatibility
            csv_filename = os.path.join(timestep_rewards_dir, f"{self.scenario_name}_timestep_log_{unique_id}.csv")
        
        # Open CSV file and create writer
        self.csv_file = open(csv_filename, 'w', newline='', encoding='utf-8')
        fieldnames = [
            'timestep',
            'cumulative_reward', 
            'reward_this_step',
            'completion_percentage',
            'energized_loads_count',
            'dark_loads_count', 
            'active_faults_count',
            'crew_status',
            'mps_status',
            'llm_failures'
        ]
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
        self.csv_writer.writeheader()
        
        print(f"CSV logging initialized: {csv_filename}")
    
    def log_llm_failure(self, failure_reason: str):
        """Log an LLM failure for the current timestep"""
        self.llm_failures_this_timestep.append(failure_reason)
    
    def __del__(self):
        """Cleanup method to close CSV file when environment is destroyed"""
        if hasattr(self, 'csv_file') and self.csv_file:
            self.csv_file.close()

    def _calculate_edge_to_edge_distance(self, start_edge: tuple, start_pos: float, 
                                       target_edge: tuple, target_pos: float) -> tuple:
        """
        Calculate optimal distance between two points on edges using actual shortest paths.
        Returns (total_distance, path_nodes)
        """
        
        # If same edge, direct movement
        if start_edge == target_edge or (start_edge[1], start_edge[0]) == target_edge:
            direct_distance = abs(target_pos - start_pos)
            return direct_distance, []
        
        # Get edge lengths from road graph (power edges may be disconnected due to faults)
        start_edge_data = self.road_graph.get_edge_data(start_edge[0], start_edge[1])
        if start_edge_data is None:
            start_edge_data = self.road_graph.get_edge_data(start_edge[1], start_edge[0])

        if start_edge_data is None:
            # Edge doesn't exist in road graph - shouldn't happen, but handle gracefully
            self.log_message(f"[ERROR] Start edge {start_edge} not found in road graph")
            return float('inf'), []

        start_edge_length = start_edge_data['distance']

        target_edge_data = self.road_graph.get_edge_data(target_edge[0], target_edge[1])
        if target_edge_data is None:
            target_edge_data = self.road_graph.get_edge_data(target_edge[1], target_edge[0])

        if target_edge_data is None:
            # Edge doesn't exist in road graph - shouldn't happen, but handle gracefully
            self.log_message(f"[ERROR] Target edge {target_edge} not found in road graph")
            return float('inf'), []

        target_edge_length = target_edge_data['distance']
        
        # Calculate distances to all possible paths
        best_distance = float('inf')
        best_path = []
        
        # Try all combinations of start/end nodes
        for start_node in start_edge:
            for target_node in target_edge:
                # Distance from current position to start_node
                if start_node == start_edge[0]:
                    dist_to_start_node = start_pos
                else:
                    dist_to_start_node = start_edge_length - start_pos

                # Distance from start_node to target_node (using precomputed shortest paths)
                try:
                    node_to_node_dist = self.travel_dist[start_node][target_node]
                except KeyError:
                    # No path exists between these nodes (road closure)
                    continue

                # Distance from target_node to final position
                if target_node == target_edge[0]:
                    dist_from_target_node = target_pos
                else:
                    dist_from_target_node = target_edge_length - target_pos

                total_distance = dist_to_start_node + node_to_node_dist + dist_from_target_node

                if total_distance < best_distance:
                    best_distance = total_distance
                    # Get the actual path between nodes
                    if start_node != target_node:
                        try:
                            node_path = self.shortest_paths[start_node][target_node]
                            best_path = node_path  # Full path including start and end
                        except KeyError:
                            # Path doesn't exist, skip this combination
                            continue
                    else:
                        best_path = [start_node]

        return best_distance, best_path

    def _initiate_move_action(self, agent_name: str, target_node: str):
        """
        Handle move action for both crews and MPS (reuses same travel logic)
        """
        agent_state = self.agent_states[agent_name]
        if agent_state['task'] not in ['IDLE', 'CONNECTED']:
            return
            
        current_location = agent_state['location']
        target_location = ('NODE', target_node)
        
        # Get agent object and speed - same interface for both
        if agent_state['agent_type'] == 'CREW':
            agent_obj = self.scenario.crews[agent_name]
        else:  # MPS
            agent_obj = self.scenario.mps[agent_name]
        
        self.log_message(f"[DEBUG MOVE] {agent_name} at {current_location} moving to {target_location}")
        
        # Check if already at target
        if current_location == target_location:
            self.log_message(f"[DEBUG] {agent_name} already at target {target_node}")
            return
        
        # REUSE RC travel logic for pathfinding and time calculation
        if current_location[0] == 'NODE':
            current_node = current_location[1]

            # Check if path exists
            try:
                distance = self.travel_dist[current_node][target_node]
            except KeyError:
                self.log_message(f"[ERROR] {agent_name} cannot reach {target_node} - no path exists (road closure?)")
                self.log_message(f"[ERROR] Agent remains IDLE at current location")
                return

            if math.isinf(distance):
                self.log_message(f"[ERROR] {agent_name} cannot reach {target_node} - no path exists (road closure?)")
                self.log_message(f"[ERROR] Agent remains IDLE at current location")
                return

            travel_time = max(1, math.ceil(distance / agent_obj.speed))

            # Get path
            path = self.shortest_paths[current_node][target_node]

            agent_state['task'] = 'TRAVEL'
            agent_state['task_target'] = (target_location, travel_time)
            agent_state['travel_path'] = path[1:]  # Exclude current node
            agent_state['path_index'] = 0
            agent_state['_original_travel_time'] = travel_time

            self.log_message(f"[DEBUG] {agent_name} traveling {distance:.1f} units in {travel_time} timesteps")
            self.log_message(f"[DEBUG] Path: {' -> '.join(path)}")

        elif current_location[0] == 'EDGE':
            # From edge to node - REUSE RC edge-to-node logic
            current_edge = (current_location[1], current_location[2])
            current_pos = current_location[3]

            # Find shortest path from either endpoint of current edge
            try:
                dist_via_node1 = current_pos + self.travel_dist[current_edge[0]][target_node]
                edge_data = self.power_graph.get_edge_data(current_edge[0], current_edge[1])
                if edge_data is None:
                    edge_data = self.power_graph.get_edge_data(current_edge[1], current_edge[0])
                edge_dist = edge_data['distance']
                dist_via_node2 = (edge_dist - current_pos) + self.travel_dist[current_edge[1]][target_node]
            except KeyError:
                self.log_message(f"[ERROR] {agent_name} cannot reach {target_node} - no path exists (road closure?)")
                self.log_message(f"[ERROR] Agent remains IDLE at current location")
                return

            if math.isinf(dist_via_node1) and math.isinf(dist_via_node2):
                self.log_message(f"[ERROR] {agent_name} cannot reach {target_node} - no path exists (road closure?)")
                self.log_message(f"[ERROR] Agent remains IDLE at current location")
                return

            if dist_via_node1 <= dist_via_node2:
                total_distance = dist_via_node1
                path = [current_edge[0]] + self.shortest_paths[current_edge[0]][target_node][1:]
            else:
                total_distance = dist_via_node2
                path = [current_edge[1]] + self.shortest_paths[current_edge[1]][target_node][1:]

            travel_time = max(1, math.ceil(total_distance / agent_obj.speed))

            agent_state['task'] = 'TRAVEL'
            agent_state['task_target'] = (target_location, travel_time)
            agent_state['travel_path'] = path
            agent_state['path_index'] = 0
            agent_state['_original_travel_time'] = travel_time
            agent_state['_original_start_pos'] = current_pos

            self.log_message(f"[DEBUG] {agent_name} edge-to-node travel: {total_distance:.1f} units in {travel_time} timesteps")

    def _validate_mps_power_constraints(self, mps_name: str, target_node: str) -> dict:
        """Enhanced MPS power validation with better load selection logic"""
        mps_obj = self.scenario.mps[mps_name]
        
        # Validate connection target
        if not (target_node.startswith('N') and target_node[1:].isdigit()):
            return {
                'valid': False,
                'error': f'MPS can only connect to N-nodes (N1-N13), not {target_node}',
                'total_P': 0, 'total_Q': 0, 'total_S': 0,
                'loads_served': [], 'p_limit_ok': False, 's_limit_ok': False, 'has_resources': False
            }
        
        # Get loads that would be served by MPS at this node
        reachable_nodes = self._get_mps_reachable_nodes(target_node)
        grid_energized = self._get_energized_nodes()
        
        # Only count loads not already served by grid AND that are actual loads
        loads_to_serve = []
        total_P = 0.0
        total_Q = 0.0
        
        for node in reachable_nodes:
            if (node not in grid_energized and 
                node in self.scenario.loads and
                node.startswith('N') and node[1:].isdigit()):  # Only serve N-node loads
                
                load = self.scenario.loads[node]
                if load.P > 0 or load.Q != 0:  # Actual load (not zero/source nodes)
                    loads_to_serve.append(node)
                    total_P += load.P
                    total_Q += load.Q
        
        # Calculate complex power: S = √(P² + Q²)
        total_S = math.sqrt(total_P**2 + total_Q**2)
        
        # Check constraints
        within_p_limit = total_P <= mps_obj.Pmax
        within_s_limit = total_S <= mps_obj.Smax
        has_resources = self.agent_states[mps_name]['resources'] > 0
        
        return {
            'valid': within_p_limit and within_s_limit and has_resources,
            'total_P': total_P,
            'total_Q': total_Q,
            'total_S': total_S,
            'loads_served': loads_to_serve,
            'p_limit_ok': within_p_limit,
            's_limit_ok': within_s_limit,
            'has_resources': has_resources,
            'reachable_nodes': list(reachable_nodes),
            'grid_energized': list(grid_energized)
        }

    def _initiate_mps_connect_action(self, mps_name: str, target_node: str):
        """Enhanced MPS connect action with validation"""
        mps_state = self.agent_states[mps_name]
        if mps_state['task'] != 'IDLE':
            self.log_message(f"[DEBUG] {mps_name} cannot connect - not idle (current: {mps_state['task']})")
            return
            
        current_location = mps_state['location']
        
        # Check if MPS is at the target node
        if current_location[0] != 'NODE' or current_location[1] != target_node:
            self.log_message(f"[DEBUG] {mps_name} cannot connect - not at target node {target_node} (at {current_location})")
            return
        
        # Validate power constraints and connection target
        power_check = self._validate_mps_power_constraints(mps_name, target_node)
        
        if not power_check['valid']:
            reasons = []
            if 'error' in power_check:
                reasons.append(power_check['error'])
            if not power_check['p_limit_ok']:
                reasons.append(f"P={power_check['total_P']:.1f}W > Pmax={self.scenario.mps[mps_name].Pmax}W")
            if not power_check['s_limit_ok']:
                reasons.append(f"S={power_check['total_S']:.1f}VA > Smax={self.scenario.mps[mps_name].Smax}VA") 
            if not power_check['has_resources']:
                reasons.append("no resources remaining")
            
            self.log_message(f"[DEBUG] {mps_name} cannot connect - {', '.join(reasons)}")
            return
        
        # Connection successful
        mps_state['task'] = 'CONNECTED'
        mps_state['connected_node'] = target_node
        mps_state['power_output'] = power_check['total_P']
        mps_state['reactive_output'] = power_check['total_Q']
        
        self.log_message(f"[DEBUG] {mps_name} connected at {target_node}")
        self.log_message(f"[DEBUG] Reachable nodes: {power_check['reachable_nodes']}")
        self.log_message(f"[DEBUG] Grid energized: {power_check['grid_energized']}")
        self.log_message(f"[DEBUG] Serving loads: {power_check['loads_served']}")
        self.log_message(f"[DEBUG] Power output: P={power_check['total_P']:.1f}W, Q={power_check['total_Q']:.1f}VAR, S={power_check['total_S']:.1f}VA")

    def _initiate_mps_disconnect_action(self, mps_name: str, target_node: str):
        """
        Handle MPS disconnect action
        """
        mps_state = self.agent_states[mps_name]

        if (mps_state['task'] == 'CONNECTED' and
            mps_state['connected_node'] == target_node):

            mps_state['task'] = 'IDLE'
            mps_state['connected_node'] = None
            mps_state['power_output'] = 0.0
            mps_state['reactive_output'] = 0.0

            self.log_message(f"[DEBUG] {mps_name} disconnected from {target_node}")
        else:
            self.log_message(f"[DEBUG] {mps_name} cannot disconnect - not connected to {target_node}")

    def _revalidate_all_mps_constraints(self):
        """
        Re-validate power constraints for all connected MPS units.
        This should be called after switch state changes, as topology changes
        can affect which loads are reachable from MPS connection points.

        If an MPS now exceeds power limits due to switch changes, it will be
        automatically disconnected.
        """
        for mps_name, mps_state in self.agent_states.items():
            if (mps_state.get('agent_type') == 'MPS' and
                mps_state['task'] == 'CONNECTED' and
                mps_state['connected_node']):

                # Re-validate with current switch configuration
                connection_node = mps_state['connected_node']
                power_check = self._validate_mps_power_constraints(mps_name, connection_node)

                if not power_check['valid']:
                    # MPS now exceeds limits - disconnect it
                    reasons = []
                    if 'error' in power_check:
                        reasons.append(power_check['error'])
                    if not power_check['p_limit_ok']:
                        mps_obj = self.scenario.mps[mps_name]
                        reasons.append(f"P={power_check['total_P']:.1f}W > Pmax={mps_obj.Pmax}W")
                    if not power_check['s_limit_ok']:
                        mps_obj = self.scenario.mps[mps_name]
                        reasons.append(f"S={power_check['total_S']:.1f}VA > Smax={mps_obj.Smax}VA")

                    self.log_message(f"[MPS CONSTRAINT] {mps_name} disconnected after switch change - {', '.join(reasons)}")

                    # Disconnect MPS
                    mps_state['task'] = 'IDLE'
                    mps_state['connected_node'] = None
                    mps_state['power_output'] = 0.0
                    mps_state['reactive_output'] = 0.0
                elif power_check['total_P'] == 0:
                    # MPS has no loads to serve (all loads now grid-energized) - disconnect it
                    self.log_message(f"[MPS REVALIDATE] {mps_name} disconnected - island now grid-energized")
                    mps_state['task'] = 'IDLE'
                    mps_state['connected_node'] = None
                    mps_state['power_output'] = 0.0
                    mps_state['reactive_output'] = 0.0
                else:
                    # Update power output based on new topology
                    mps_state['power_output'] = power_check['total_P']
                    mps_state['reactive_output'] = power_check['total_Q']

                    # Log if serving different loads than before
                    self.log_message(f"[MPS REVALIDATE] {mps_name} at {connection_node}: P={power_check['total_P']:.1f}W, S={power_check['total_S']:.1f}VA, serving {len(power_check['loads_served'])} loads")

    def _get_mps_reachable_nodes(self, mps_node: str) -> set:
        """Get nodes reachable from MPS connection point (considering current network state)"""
        # Get current power graph (with faults and open switches removed)
        current_graph = self._get_current_power_graph()
        
        # Find connected component containing MPS node
        if mps_node not in current_graph:
            return set()
            
        for component in nx.connected_components(current_graph):
            if mps_node in component:
                return component
                
        return set()

    def _initiate_repair_action(self, crew_name: str, dp_name: str):
        """
        Handle repair action initiation with optimal pathfinding (REUSES travel logic)
        """
        crew_state = self.agent_states[crew_name]
        if crew_state['task'] != 'IDLE':
            return
            
        dp = self.scenario.damage_points[dp_name]
        crew = self.scenario.crews[crew_name]
        current_location = crew_state['location']
        fault_location = ('EDGE', dp.edge[0], dp.edge[1], dp.pos)
        
        self.log_message(f"[DEBUG REPAIR] {crew_name} at {current_location} targeting {dp_name} at {fault_location}")
        
        # Check if already at fault location
        if (current_location[0] == 'EDGE' and 
            current_location[1:3] == fault_location[1:3] and 
            abs(current_location[3] - fault_location[3]) < 0.1):
            # Already at fault
            crew_state['task'] = 'REPAIR'
            crew_state['task_target'] = dp_name
            crew_state['location'] = fault_location
            self.log_message(f"[DEBUG] {crew_name} already at fault location - starting repair")
            return
        
        # REUSE travel calculation logic from move action
        if current_location[0] == 'NODE':
            current_node = current_location[1]
            
            # Check if on fault edge
            if current_node in dp.edge:
                # On fault edge - calculate on-edge travel
                edge_data = self.power_graph.get_edge_data(dp.edge[0], dp.edge[1])
                if edge_data is None:
                    edge_data = self.power_graph.get_edge_data(dp.edge[1], dp.edge[0])
                
                on_edge_dist = dp.pos if current_node == dp.edge[0] else (edge_data['distance'] - dp.pos)
                travel_time = max(1, math.ceil(on_edge_dist / crew.speed))
                
                crew_state['task'] = 'TRAVEL'
                crew_state['task_target'] = (fault_location, travel_time)
                crew_state['travel_path'] = []  # Direct on-edge travel
                crew_state['_original_travel_time'] = travel_time
                self.log_message(f"[DEBUG] {crew_name} on fault edge, {travel_time} timesteps to fault")
                
            else:
                # Not on fault edge - find shortest path to fault edge
                try:
                    dist_to_nodes = [self.travel_dist[current_node][dp.edge[0]],
                                   self.travel_dist[current_node][dp.edge[1]]]
                except KeyError:
                    # No path exists due to road closure
                    self.log_message(f"[ERROR] {crew_name} cannot reach {dp_name} - no path exists (road closure?)")
                    self.log_message(f"[ERROR] Crew remains IDLE at current location")
                    return

                if dist_to_nodes[0] <= dist_to_nodes[1]:
                    target_node = dp.edge[0]
                    on_edge_dist = dp.pos
                    node_to_node_dist = dist_to_nodes[0]
                else:
                    target_node = dp.edge[1]
                    edge_data = self.power_graph.get_edge_data(dp.edge[0], dp.edge[1])
                    if edge_data is None:
                        edge_data = self.power_graph.get_edge_data(dp.edge[1], dp.edge[0])
                    on_edge_dist = edge_data['distance'] - dp.pos
                    node_to_node_dist = dist_to_nodes[1]

                # Check if path exists
                if math.isinf(node_to_node_dist):
                    self.log_message(f"[ERROR] {crew_name} cannot reach {dp_name} - no path exists (road closure?)")
                    self.log_message(f"[ERROR] Crew remains IDLE at current location")
                    return

                total_distance = node_to_node_dist + on_edge_dist
                travel_time = max(1, math.ceil(total_distance / crew.speed))

                # Get actual path
                node_path = self.shortest_paths[current_node][target_node]

                crew_state['task'] = 'TRAVEL'
                crew_state['task_target'] = (fault_location, travel_time)
                crew_state['travel_path'] = node_path[1:]  # Exclude current node
                crew_state['path_index'] = 0
                crew_state['_original_travel_time'] = travel_time

                self.log_message(f"[DEBUG] {crew_name} traveling {total_distance:.1f} units in {travel_time} timesteps")
                self.log_message(f"[DEBUG] Full path: {' -> '.join(node_path)} -> fault")
                self.log_message(f"[DEBUG] travel_path (excluding current): {crew_state['travel_path']}")
                self.log_message(f"[DEBUG] Current location: {current_node}")
        
        elif current_location[0] == 'EDGE':
            # On an edge - calculate edge-to-edge travel (REUSE existing logic)
            current_edge = (current_location[1], current_location[2])
            current_pos = current_location[3]

            total_distance, path = self._calculate_edge_to_edge_distance(
                current_edge, current_pos, dp.edge, dp.pos
            )

            # Check if path exists (handle road closures that make target unreachable)
            if math.isinf(total_distance):
                self.log_message(f"[ERROR] {crew_name} cannot reach {dp_name} - no path exists (road closure?)")
                self.log_message(f"[ERROR] Crew remains IDLE at current location")
                return

            travel_time = max(1, math.ceil(total_distance / crew.speed))

            crew_state['task'] = 'TRAVEL'
            crew_state['task_target'] = (fault_location, travel_time)
            crew_state['travel_path'] = path
            crew_state['path_index'] = 0
            crew_state['_original_travel_time'] = travel_time
            crew_state['_original_start_pos'] = current_pos

            self.log_message(f"[DEBUG] {crew_name} edge-to-edge travel: {total_distance:.1f} units in {travel_time} timesteps")
            if path:
                self.log_message(f"[DEBUG] Path: {' -> '.join(path)}")

    def _update_travel_progress(self, agent_name: str):
        """
        Update travel progress with accurate position tracking (REUSED for both crews and MPS)
        """
        agent_state = self.agent_states[agent_name]
        if agent_state['task'] != 'TRAVEL':
            return
        
        target_loc, time_left = agent_state['task_target']
        
        # Get agent object and speed - same interface for both types
        if agent_state['agent_type'] == 'CREW':
            agent_obj = self.scenario.crews[agent_name]
        else:  # MPS
            agent_obj = self.scenario.mps[agent_name]
        
        time_left -= 1
        
        if time_left <= 0:
            # Travel completed
            agent_state['location'] = target_loc
            agent_state['task'] = 'IDLE'
            agent_state['task_target'] = None
            
            # Clean up travel state
            if 'travel_path' in agent_state:
                del agent_state['travel_path']
            if 'path_index' in agent_state:
                del agent_state['path_index']
            if '_original_travel_time' in agent_state:
                del agent_state['_original_travel_time']
            if '_original_start_pos' in agent_state:
                del agent_state['_original_start_pos']
            
            # For crews, check if arrived at a fault for immediate repair
            if agent_state['agent_type'] == 'CREW':
                for dp_name, dp in self.scenario.damage_points.items():
                    fault_location = ('EDGE', dp.edge[0], dp.edge[1], dp.pos)
                    if (target_loc[0] == fault_location[0] and 
                        target_loc[1:3] == fault_location[1:3] and 
                        abs(target_loc[3] - fault_location[3]) < 0.1):
                        if self.damage_work_left[dp_name] > 0:
                            agent_state['task'] = 'REPAIR'
                            agent_state['task_target'] = dp_name
                            self.log_message(f"[DEBUG] {agent_name} arrived at {dp_name} and immediately started repairing")
                            break
            
            self.log_message(f"[DEBUG] {agent_name} completed travel to {target_loc}")
            
        else:
            # Still traveling - update position (REUSE position update logic)
            self._update_agent_position_during_travel(agent_name, time_left)
            agent_state['task_target'] = (target_loc, time_left)

    def _update_agent_position_during_travel(self, agent_name: str, time_left: int):
        """
        Update agent's current position during travel for accurate rendering (REUSED for both crews and MPS)
        """
        agent_state = self.agent_states[agent_name]
        
        # Get agent object and speed - same interface
        if agent_state['agent_type'] == 'CREW':
            agent_obj = self.scenario.crews[agent_name]
        else:  # MPS
            agent_obj = self.scenario.mps[agent_name]
            
        current_location = agent_state['location']
        target_loc, _ = agent_state['task_target']
        
        original_time = agent_state.get('_original_travel_time', 1)
        elapsed_time = original_time - time_left - 1
        travel_path = agent_state.get('travel_path', [])
        
        # REUSE the same position interpolation logic for both agent types
        if not travel_path:
            # Direct travel (on same edge or simple movement)
            if current_location[0] == 'EDGE' and target_loc[0] == 'EDGE':
                # Check if same edge
                if (current_location[1], current_location[2]) == (target_loc[1], target_loc[2]):
                    # Same edge - interpolate position
                    start_pos = agent_state.get('_original_start_pos', current_location[3])
                    target_pos = target_loc[3]
                    
                    if original_time > 1:
                        progress = min(1.0, elapsed_time / (original_time - 1))
                        current_pos = start_pos + (target_pos - start_pos) * progress
                    else:
                        current_pos = target_pos
                    
                    agent_state['location'] = ('EDGE', current_location[1], current_location[2], current_pos)
                    self.log_message(f"[DEBUG] {agent_name} progress: pos {current_pos:.1f} (target: {target_pos})")
            
            elif current_location[0] == 'NODE' and target_loc[0] == 'EDGE':
                # Node to edge - move along the connecting edge
                current_node = current_location[1]
                target_edge = (target_loc[1], target_loc[2])
                
                if current_node in target_edge:
                    # Calculate position on target edge
                    edge_data = self.power_graph.get_edge_data(target_edge[0], target_edge[1])
                    if edge_data is None:
                        edge_data = self.power_graph.get_edge_data(target_edge[1], target_edge[0])
                    
                    # Distance traveled so far
                    distance_per_step = agent_obj.speed
                    distance_traveled = elapsed_time * distance_per_step
                    
                    if current_node == target_edge[0]:
                        current_pos = min(distance_traveled, target_loc[3])
                    else:
                        edge_length = edge_data['distance']
                        current_pos = max(edge_length - distance_traveled, target_loc[3])
                    
                    agent_state['location'] = ('EDGE', target_edge[0], target_edge[1], current_pos)
                    self.log_message(f"[DEBUG] {agent_name} on edge: pos {current_pos:.1f}")
        
        else:
            # Multi-node path - show progression through nodes
            if elapsed_time >= 0 and travel_path:
                # Calculate which part of the path we're on
                total_distance = 0
                for i in range(len(travel_path) - 1):
                    total_distance += self.travel_dist[travel_path[i]][travel_path[i + 1]]

                if total_distance > 0:
                    distance_per_step = agent_obj.speed
                    distance_traveled = elapsed_time * distance_per_step

                    # DEBUG: Print detailed calculation info
                    self.log_message(f"[PATH DEBUG] {agent_name}:")
                    self.log_message(f"  travel_path = {travel_path}")
                    self.log_message(f"  _original_travel_time = {original_time}")
                    self.log_message(f"  time_left = {time_left}")
                    self.log_message(f"  elapsed_time = {elapsed_time}")
                    self.log_message(f"  speed = {distance_per_step}")
                    self.log_message(f"  distance_traveled = {distance_traveled}")
                    self.log_message(f"  total_path_distance = {total_distance}")

                    # Find which segment we're on
                    cumulative_distance = 0
                    current_segment = len(travel_path) - 1  # Default to last node if distance exceeds path

                    for i in range(len(travel_path) - 1):
                        segment_distance = self.travel_dist[travel_path[i]][travel_path[i + 1]]
                        self.log_message(f"  segment {i}: {travel_path[i]} -> {travel_path[i+1]} = {segment_distance} units")
                        if cumulative_distance + segment_distance > distance_traveled:
                            current_segment = i
                            self.log_message(f"  -> Found at segment {i} (cumulative {cumulative_distance}, need {distance_traveled})")
                            break
                        cumulative_distance += segment_distance

                    # Ensure we don't exceed path bounds
                    current_segment = min(current_segment, len(travel_path) - 1)

                    if current_segment < len(travel_path):
                        current_node = travel_path[current_segment]
                        agent_state['location'] = ('NODE', current_node)
                        self.log_message(f"[DEBUG] {agent_name} at node {current_node} (segment {current_segment + 1}/{len(travel_path)})")

    def _handle_mps_resource_consumption(self):
        """
        Handle MPS resource consumption based on active power output per timestep
        """
        for mps_name, mps_state in self.agent_states.items():
            if mps_state.get('agent_type') == 'MPS' and mps_state['task'] == 'CONNECTED':
                power_output = mps_state['power_output']
                
                if power_output > 0 and mps_state['resources'] > 0:
                    # Resource consumption = active power output per timestep
                    resource_consumption = min(power_output, mps_state['resources'])
                    mps_state['resources'] -= resource_consumption
                    
                    self.log_message(f"[DEBUG] {mps_name} consuming {resource_consumption:.1f} resources, {mps_state['resources']:.1f} remaining")
                    
                    # If out of resources, automatically disconnect
                    if mps_state['resources'] <= 0:
                        self.log_message(f"[DEBUG] {mps_name} out of resources - automatically disconnecting")
                        mps_state['task'] = 'IDLE'
                        mps_state['connected_node'] = None
                        mps_state['power_output'] = 0.0
                        mps_state['reactive_output'] = 0.0
                
                elif mps_state['resources'] <= 0:
                    # Ensure disconnection if no resources
                    mps_state['task'] = 'IDLE'
                    mps_state['connected_node'] = None
                    mps_state['power_output'] = 0.0
                    mps_state['reactive_output'] = 0.0

    def _handle_repair_action(self, action_details: dict):
        """
        Handle repair action
        """
        agent_name = action_details.get("agent")
        dp_name = action_details['target']
        
        self._initiate_repair_action(agent_name, dp_name)

    def _handle_move_action(self, action_details: dict):
        """
        Handle move action for crews or MPS
        """
        agent_name = action_details.get("agent")
        target_node = action_details['target']
        
        self._initiate_move_action(agent_name, target_node)

    def _handle_mps_connect_action(self, action_details: dict):
        """
        Handle MPS connect action
        """
        agent_name = action_details.get("agent")
        target_node = action_details['target']
        
        self._initiate_mps_connect_action(agent_name, target_node)

    def _handle_mps_disconnect_action(self, action_details: dict):
        """
        Handle MPS disconnect action
        """
        agent_name = action_details.get("agent")
        target_node = action_details['target']
        
        self._initiate_mps_disconnect_action(agent_name, target_node)

    # Additional utility function for testing
    def get_valid_mps_connection_nodes(self) -> List[str]:
        """Get list of valid MPS connection nodes (N1-N13 only)"""
        valid_nodes = []
        for node_name in self.road_graph.nodes:
            if node_name.startswith('N') and node_name[1:].isdigit():
                valid_nodes.append(node_name)
        return sorted(valid_nodes)

    def _handle_time_progression(self):
        """
        Handle time progression for all agents (crews and MPS)
        """
        for agent_name, state in self.agent_states.items():
            if state['task'] == 'TRAVEL':
                self._update_travel_progress(agent_name)
                
            elif state['task'] == 'REPAIR':
                if state['task_target']:
                    dp_name = state['task_target']
                    if self.damage_work_left[dp_name] > 0 and state['resources'] > 0:
                        crew_obj = self.scenario.crews[agent_name]
                        work_done = min(crew_obj.efficiency, self.damage_work_left[dp_name], state['resources'])
                        self.damage_work_left[dp_name] -= work_done
                        state['resources'] -= work_done
                        self.log_message(f"[DEBUG] {agent_name} did {work_done} work on {dp_name}, {self.damage_work_left[dp_name]} remaining")
                        
                        # Check if repair is complete
                        if self.damage_work_left[dp_name] <= 0:
                            self.log_message(f"[DEBUG] {agent_name} completed repair of {dp_name}")
                            state['task'] = 'IDLE'
                            state['task_target'] = None
                            
                            # CRITICAL: Check radiality after repair completion
                            # Repair may have restored a connection that creates a loop with current switch states
                            if not self._is_radial():
                                # self.log_message(f"[RADIALITY WARNING] Repair of {dp_name} created a loop! Need to open switches.")
                                # Find and automatically open a switch to restore radiality
                                self._restore_radiality_after_repair(dp_name)
                    else:
                        state['task'] = 'IDLE'
                        state['task_target'] = None
        
        # Handle MPS resource consumption
        self._handle_mps_resource_consumption()
    
    def _log_timestep_to_csv(self, reward_this_step: float):
        """Log current timestep data to CSV for expert evaluation"""
        if not self.csv_writer:
            return
            
        # Get energized and dark loads
        energized_nodes = self._get_energized_nodes_with_mps()
        all_load_nodes = set(node for node, load in self.scenario.loads.items() if load.P > 0)
        energized_load_nodes = energized_nodes.intersection(all_load_nodes)
        dark_load_nodes = all_load_nodes - energized_nodes
        
        # Count active faults
        active_faults = sum(1 for work in self.damage_work_left.values() if work > 0)
        
        # Calculate completion percentage based on currently energized weighted power
        total_weighted_power = sum(load.P * load.W for load in self.scenario.loads.values() if load.P > 0)
        current_weighted_power = sum(self.scenario.loads[node].P * self.scenario.loads[node].W 
                                   for node in energized_load_nodes if node in self.scenario.loads)
        completion_percentage = (current_weighted_power / total_weighted_power * 100) if total_weighted_power > 0 else 0
        
        # Get crew status summary with target details
        crew_status_summary = []
        for crew_name, state in self.agent_states.items():
            if state.get('agent_type') == 'CREW':
                if state['task'] == 'TRAVEL' and state['task_target']:
                    # Extract fault name from travel target
                    target = state['task_target'][0]  # (target, time_left) tuple
                    # Find which damage point this target corresponds to
                    fault_name = "UNKNOWN"
                    for dp_name, dp in self.scenario.damage_points.items():
                        if (target[0] == 'EDGE' and len(target) >= 4 and 
                            dp.edge[0] == target[1] and dp.edge[1] == target[2] and dp.pos == target[3]):
                            fault_name = dp_name
                            break
                    status = f"{crew_name}:TRAVEL->{fault_name}"
                elif state['task'] == 'REPAIR' and state['task_target']:
                    status = f"{crew_name}:REPAIR->{state['task_target']}"
                else:
                    status = f"{crew_name}:{state['task']}"
                crew_status_summary.append(status)
        crew_status_str = '; '.join(crew_status_summary)
        
        # Get MPS status summary with connection details
        mps_status_summary = []
        for mps_name, state in self.agent_states.items():
            if state.get('agent_type') == 'MPS':
                if state['task'] == 'CONNECTED':
                    # Get connected node and power output
                    connected_node = state.get('connected_node', 'UNKNOWN')
                    power_output = state.get('power_output', 0)
                    
                    # Only show served loads if actually outputting power
                    if power_output > 0 and connected_node and connected_node != 'UNKNOWN':
                        # Get nodes reachable from MPS connection point
                        mps_reachable = self._get_mps_reachable_nodes(connected_node)
                        served_loads = [node for node in mps_reachable if node in self.scenario.loads and 
                                      self.scenario.loads[node].P > 0]
                        served_loads_str = ','.join(sorted(served_loads)) if served_loads else 'NONE'
                        status = f"{mps_name}:CONNECTED@{connected_node}->({served_loads_str})[{power_output:.0f}W]"
                    elif power_output == 0:
                        # MPS is "connected" but not actually serving any loads (constraint violation or failure)
                        status = f"{mps_name}:CONNECTED@{connected_node}->(FAILED)[0W]"
                    else:
                        status = f"{mps_name}:CONNECTED@{connected_node}[{power_output:.0f}W]"
                elif state['task'] == 'TRAVEL':
                    target = state.get('task_target', [None])[0] if state.get('task_target') else None
                    target_node = target[1] if target and target[0] == 'NODE' else 'UNKNOWN'
                    status = f"{mps_name}:TRAVEL->{target_node}"
                else:
                    status = f"{mps_name}:{state['task']}"
                mps_status_summary.append(status)
        mps_status_str = '; '.join(mps_status_summary)
        
        # Format LLM failures
        llm_failures_str = '; '.join(self.llm_failures_this_timestep) if self.llm_failures_this_timestep else ''
        
        # Write CSV row
        self.csv_writer.writerow({
            'timestep': self.timestep,
            'cumulative_reward': round(self.cumulative_reward, 2),
            'reward_this_step': round(reward_this_step, 2),
            'completion_percentage': round(completion_percentage, 2),
            'energized_loads_count': len(energized_load_nodes),
            'dark_loads_count': len(dark_load_nodes),
            'active_faults_count': active_faults,
            'crew_status': crew_status_str,
            'mps_status': mps_status_str,
            'llm_failures': llm_failures_str
        })
        
        # Clear failures for next timestep
        self.llm_failures_this_timestep = []
        
        # Flush to ensure data is written immediately
        self.csv_file.flush()

    def step(self, actions: List[int]):
        """
        Executes one timestep with fixed pathfinding and movement for all agents
        """
        info = {}

        # --- 1. ACTION INITIATION (Happens First) ---
        for action_id in actions:
            action_details = self._action_map.get(action_id, {})
            agent_name = action_details.get("agent")
            action_type = action_details.get("type")

            if action_type == "REPAIR":
                self._handle_repair_action(action_details)

            elif action_type == "MOVE":
                self._handle_move_action(action_details)

            elif action_type == "CONNECT":
                self._handle_mps_connect_action(action_details)

            elif action_type == "DISCONNECT":
                self._handle_mps_disconnect_action(action_details)

            elif action_type == "TOGGLE_SWITCH":
                switch_name = action_details['target']
                self.switch_states[switch_name] = not self.switch_states[switch_name]
                if not self._is_radial():
                    self.switch_states[switch_name] = not self.switch_states[switch_name]
                    info['error'] = 'Invalid switch action: created a loop.'
                else:
                    # Re-validate MPS constraints after switch state change
                    self._revalidate_all_mps_constraints()

        # --- 2. TIME PROGRESSION (Happens Second) ---
        self._handle_time_progression()

        # --- 3. & 4. REWARD AND TERMINATION ---
        # Get all nodes that have loads (P > 0)
        all_load_nodes = set()
        for node, load in self.scenario.loads.items():
            if load.P > 0:  # Only nodes with actual loads
                all_load_nodes.add(node)

        energized_nodes = self._get_energized_nodes_with_mps()
        dark_nodes = all_load_nodes - energized_nodes

        # Print energized nodes at every timestep (BEFORE incrementing timestep for clearer logs)
        self.log_message(f"[ENERGIZED NODES] Timestep {self.timestep}: {sorted(list(energized_nodes))}")
        self.log_message(f"[DARK NODES] Timestep {self.timestep}: {sorted(dark_nodes)}")

        # Increment timestep AFTER logging current state
        self.timestep += 1
        
        instant_reward = 0.0
        # Only calculate rewards starting from timestep 1 (not timestep 0)
        if self.timestep >= 1:
            for node in energized_nodes:
                if node in self.scenario.loads:
                    load = self.scenario.loads[node]
                    instant_reward += load.P * load.W
            self.cumulative_reward += instant_reward
        reward = self.cumulative_reward
        
        terminated = all(work <= 0 for work in self.damage_work_left.values())
        truncated = self.timestep >= 200
        obs = self._get_obs()
        # Log timestep data to CSV
        self._log_timestep_to_csv(instant_reward)
        
        return obs, reward, terminated, truncated, info

    def _get_energized_nodes_with_mps(self) -> set:
        """
        Get all energized nodes considering both grid source and MPS connections
        """
        # Get grid-energized nodes
        grid_energized = self._get_energized_nodes()
        
        # Add MPS-energized nodes
        all_energized = grid_energized.copy()
        
        for mps_name, mps_state in self.agent_states.items():
            if (mps_state.get('agent_type') == 'MPS' and 
                mps_state['task'] == 'CONNECTED' and 
                mps_state['connected_node'] and
                mps_state['power_output'] > 0):
                
                # Get nodes reachable from MPS connection point
                mps_reachable = self._get_mps_reachable_nodes(mps_state['connected_node'])
                all_energized.update(mps_reachable)
        
        return all_energized

    def render(self, mode="human"):
        """Prints a detailed, human-readable summary of the current environment state."""
        self.log_message(f"--- Timestep {self.timestep} ---")
        self.log_message("Crew Status:")
        
        # Display crews
        for crew_name in self.scenario.crews:
            state = self.agent_states[crew_name]
            # Enhanced location description
            loc_tuple = state['location']
            if loc_tuple[0] == 'NODE':
                location_str = f"at node {loc_tuple[1]}"
            else:  # EDGE
                location_str = f"on line {loc_tuple[1]}<->{loc_tuple[2]} (pos {loc_tuple[3]:.1f})"

            # Enhanced task description
            task_info = state['task']
            if state['task'] == 'TRAVEL':
                target, time_left = state['task_target']
                # Show target location more clearly
                if target[0] == 'NODE':
                    target_str = f"node {target[1]}"
                else:  # EDGE
                    target_str = f"fault location on line {target[1]}<->{target[2]} (pos {target[3]})"
                task_info = f"TRAVELING to {target_str} ({time_left} steps left)"
            elif state['task'] == 'REPAIR':
                task_info = f"REPAIRING fault {state['task_target']}"
            
            self.log_message(f"  - {crew_name}: Location={location_str}, Status={task_info}, Resources={state['resources']}")

        # Display MPS
        for mps_name in self.scenario.mps:
            state = self.agent_states[mps_name]
            mps_obj = self.scenario.mps[mps_name]
            
            # Enhanced location description
            loc_tuple = state['location']
            if loc_tuple[0] == 'NODE':
                location_str = f"at node {loc_tuple[1]}"
            else:  # EDGE
                location_str = f"on line {loc_tuple[1]}<->{loc_tuple[2]} (pos {loc_tuple[3]:.1f})"

            # Enhanced task description
            task_info = state['task']
            if state['task'] == 'TRAVEL':
                target, time_left = state['task_target']
                if target[0] == 'NODE':
                    target_str = f"node {target[1]}"
                else:  # EDGE
                    target_str = f"location on line {target[1]}<->{target[2]} (pos {target[3]})"
                task_info = f"TRAVELING to {target_str} ({time_left} steps left)"
            elif state['task'] == 'CONNECTED':
                S_output = math.sqrt(state['power_output']**2 + state['reactive_output']**2)
                task_info = f"CONNECTED at {state['connected_node']} (P={state['power_output']:.1f}W, Q={state['reactive_output']:.1f}VAR, S={S_output:.1f}VA)"
            
            # Resource display with percentage
            resource_pct = (state['resources'] / mps_obj.resource) * 100
            
            self.log_message(f"  - {mps_name}: Location={location_str}, Status={task_info}, Resources={state['resources']:.0f}/{mps_obj.resource} ({resource_pct:.1f}%)")

        self.log_message("Fault Status:")
        for dp_name, work in self.damage_work_left.items():
            initial_demand = self.scenario.damage_points[dp_name].demand
            status = "Repaired" if work <= 0 else f"{work}/{initial_demand} work left"
            dp_location = self.scenario.damage_points[dp_name]
            self.log_message(f"  - {dp_name}: {status} (on line {dp_location.edge[0]}<->{dp_location.edge[1]}, pos {dp_location.pos})")

        # Display switch states
        if self.scenario.switches:
            self.log_message("Switch Status:")
            for switch_name, is_closed in self.switch_states.items():
                switch_obj = self.scenario.switches[switch_name]
                state_str = "CLOSED" if is_closed else "OPEN"
                edge_str = f"{switch_obj.edge[0]}<->{switch_obj.edge[1]}"
                self.log_message(f"  - {switch_name}: {state_str} (on line {edge_str})")

        return None

    def _get_current_power_graph(self) -> nx.Graph:
        G = self.power_graph.copy()
        for switch_id, is_closed in self.switch_states.items():
            if not is_closed:
                edge = self.scenario.switches[switch_id].edge
                if G.has_edge(*edge):
                    G.remove_edge(*edge)
        for dp_id, work_left in self.damage_work_left.items():
            if work_left > 0:
                edge = self.scenario.damage_points[dp_id].edge
                if G.has_edge(*edge):
                    G.remove_edge(*edge)
        return G

    def _is_radial(self) -> bool:
        G_current = self._get_current_power_graph()
        return nx.is_forest(G_current)

    def _calculate_immediate_reward(self, switch_states: Dict[str, bool]) -> float:
        """
        Calculate immediate P×W reward for a given switch configuration

        Args:
            switch_states: Dictionary of switch names to their states (True=closed, False=open)

        Returns:
            Total P×W score for energized loads under this switch configuration
        """
        # Temporarily apply switch configuration
        original_states = self.switch_states.copy()
        self.switch_states = switch_states.copy()

        # Calculate energized nodes and their P×W
        energized_nodes = self._get_energized_nodes_with_mps()
        pw_score = 0.0
        for node in energized_nodes:
            if node in self.scenario.loads:
                load = self.scenario.loads[node]
                pw_score += load.P * load.W

        # Restore original switch states
        self.switch_states = original_states

        return pw_score

    def _exhaustive_switch_search(self) -> Tuple[Dict[str, bool], float]:
        """
        Try all possible switch combinations (for small networks like IEEE-13)

        Returns:
            Tuple of (best_switch_configuration, best_reward)
        """
        switch_names = list(self.scenario.switches.keys())
        num_switches = len(switch_names)

        # self.log_message(f"[SWITCH OPT] Exhaustive search: {num_switches} switches = {2**num_switches} combinations")

        best_config = None
        best_reward = -1.0
        valid_configs_found = 0

        # Try all combinations: each switch can be open (False) or closed (True)
        for switch_combo in product([False, True], repeat=num_switches):
            # Create configuration dictionary
            test_config = {switch_names[i]: switch_combo[i] for i in range(num_switches)}

            # Temporarily apply configuration to check radiality
            original_states = self.switch_states.copy()
            self.switch_states = test_config.copy()

            # Check if radial
            is_radial = self._is_radial()

            if is_radial:
                valid_configs_found += 1
                # Calculate reward
                reward = self._calculate_immediate_reward(test_config)

                if reward > best_reward:
                    best_reward = reward
                    best_config = test_config.copy()
                    closed_switches = [name for name, state in test_config.items() if state]
                    # self.log_message(f"[SWITCH OPT] New best: {closed_switches} → P×W = {reward:.1f}")

            # Restore original states
            self.switch_states = original_states

        # self.log_message(f"[SWITCH OPT] Found {valid_configs_found} valid radial configurations")

        if best_config is None:
            # Fallback: all switches open
            best_config = {name: False for name in switch_names}
            best_reward = self._calculate_immediate_reward(best_config)

        return best_config, best_reward

    def _greedy_switch_selection(self) -> Tuple[Dict[str, bool], float]:
        """
        Greedy heuristic for large networks (like IEEE-33)

        Returns:
            Tuple of (best_switch_configuration, best_reward)
        """
        switch_names = list(self.scenario.switches.keys())
        # self.log_message(f"[SWITCH OPT] Greedy search: {len(switch_names)} switches")

        # Start with all switches open
        current_config = {name: False for name in switch_names}

        # Calculate individual benefit of each switch
        switch_benefits = []
        for switch_name in switch_names:
            # Try closing this switch alone
            test_config = current_config.copy()
            test_config[switch_name] = True

            # Check if radial
            original_states = self.switch_states.copy()
            self.switch_states = test_config.copy()
            is_radial = self._is_radial()
            self.switch_states = original_states

            if is_radial:
                # Calculate benefit
                reward_with = self._calculate_immediate_reward(test_config)
                reward_without = self._calculate_immediate_reward(current_config)
                benefit = reward_with - reward_without
                switch_benefits.append((switch_name, benefit))
                # self.log_message(f"[SWITCH OPT] {switch_name} benefit: {benefit:.1f}")

        # Sort by benefit (descending)
        switch_benefits.sort(key=lambda x: x[1], reverse=True)

        # Greedily add switches, recalculating benefits after each addition
        added_switches = True
        while added_switches:
            added_switches = False
            best_marginal_benefit = 0
            best_switch_to_add = None

            # Check each remaining switch for marginal benefit
            for switch_name in switch_names:
                if current_config[switch_name]:
                    continue  # Already closed

                # Try adding this switch to current configuration
                test_config = current_config.copy()
                test_config[switch_name] = True

                # Check if still radial
                original_states = self.switch_states.copy()
                self.switch_states = test_config.copy()
                is_radial = self._is_radial()
                self.switch_states = original_states

                if is_radial:
                    # Calculate marginal benefit
                    reward_with = self._calculate_immediate_reward(test_config)
                    reward_without = self._calculate_immediate_reward(current_config)
                    marginal_benefit = reward_with - reward_without

                    if marginal_benefit > best_marginal_benefit:
                        best_marginal_benefit = marginal_benefit
                        best_switch_to_add = switch_name

            # Add the switch with highest marginal benefit
            if best_switch_to_add and best_marginal_benefit > 0:
                current_config[best_switch_to_add] = True
                added_switches = True
                # self.log_message(f"[SWITCH OPT] Added {best_switch_to_add} (marginal benefit: {best_marginal_benefit:.1f})")
            else:
                # No more beneficial switches
                break

        final_reward = self._calculate_immediate_reward(current_config)
        return current_config, final_reward

    def find_optimal_switch_configuration(self) -> Tuple[Dict[str, bool], float]:
        """
        Find best switch configuration based on network size
        - Small networks (≤3 switches): Exhaustive search
        - Large networks (>3 switches): Greedy heuristic

        Returns:
            Tuple of (optimal_switch_configuration, expected_reward)
        """
        num_switches = len(self.scenario.switches)

        # self.log_message(f"\n[SWITCH OPT] Finding optimal switch configuration ({num_switches} switches)...")

        if num_switches == 0:
            return {}, 0.0

        if num_switches <= 3:
            # Small network - try all combinations
            config, reward = self._exhaustive_switch_search()
        else:
            # Large network - use greedy approach
            config, reward = self._greedy_switch_selection()

        closed_switches = [name for name, state in config.items() if state]
        # self.log_message(f"[SWITCH OPT] Optimal configuration: {closed_switches} → P×W = {reward:.1f}\n")

        return config, reward

    def apply_optimal_switches(self) -> List[str]:
        """
        Find and apply optimal switch configuration

        Returns:
            List of switch names that were closed
        """
        optimal_config, expected_reward = self.find_optimal_switch_configuration()

        # Apply the optimal configuration
        switches_toggled = []
        for switch_name, target_state in optimal_config.items():
            if self.switch_states[switch_name] != target_state:
                self.switch_states[switch_name] = target_state
                action = "CLOSED" if target_state else "OPENED"
                switches_toggled.append(switch_name)
                self.log_message(f"[SWITCH] {action} {switch_name}")

        # Re-validate MPS constraints after switch configuration changes
        if switches_toggled:
            self._revalidate_all_mps_constraints()

        closed_switches = [name for name, state in optimal_config.items() if state]
        return closed_switches

    def _restore_radiality_after_repair(self, repaired_dp_name: str):
        """
        Restore radiality after a repair completion has created a loop.
        Strategy: Find the switch configuration that maximizes P×W while maintaining radiality.
        """
        # self.log_message(f"[RADIALITY] Attempting to restore radiality after {repaired_dp_name} repair...")
        
        # Find switches that are currently closed
        closed_switches = [name for name, is_closed in self.switch_states.items() if is_closed]
        
        if not closed_switches:
            # self.log_message(f"[RADIALITY ERROR] No closed switches to open after {repaired_dp_name} repair!")
            return
        
        # Generate all possible combinations of switches to open (1 to all)
        from itertools import combinations
        
        best_config = None
        best_pw_score = -1
        
        # Try opening different combinations of switches
        for num_switches_to_open in range(1, len(closed_switches) + 1):
            for switches_to_open in combinations(closed_switches, num_switches_to_open):
                # Save current state
                original_states = {name: self.switch_states[name] for name in switches_to_open}
                
                # Try opening these switches
                for switch_name in switches_to_open:
                    self.switch_states[switch_name] = False
                
                # Check if this configuration is radial
                if self._is_radial():
                    # Calculate P×W score for this configuration
                    energized_nodes = self._get_energized_nodes_with_mps()
                    pw_score = 0.0
                    for node in energized_nodes:
                        if node in self.scenario.loads:
                            load = self.scenario.loads[node]
                            pw_score += load.P * load.W
                    
                    # self.log_message(f"[RADIALITY] Config opening {switches_to_open}: P×W = {pw_score:.1f}")
                    
                    # Track best configuration
                    if pw_score > best_pw_score:
                        best_pw_score = pw_score
                        best_config = list(switches_to_open)
                
                # Restore original states for next iteration
                for switch_name in switches_to_open:
                    self.switch_states[switch_name] = original_states[switch_name]
        
        # Apply the best configuration found
        if best_config:
            for switch_name in best_config:
                self.switch_states[switch_name] = False
            # self.log_message(f"[RADIALITY] [OK] Opened switches {best_config} for optimal P×W = {best_pw_score:.1f}")
        else:
            # Fallback: open the first switch that works
            for switch_name in closed_switches:
                self.switch_states[switch_name] = False
                if self._is_radial():
                    # self.log_message(f"[RADIALITY] [WARNING] Fallback: Opened switch {switch_name} to restore radiality")
                    return
                else:
                    self.switch_states[switch_name] = True
            
            # self.log_message(f"[RADIALITY ERROR] Could not restore radiality after {repaired_dp_name} repair!")
    
    def _get_energized_nodes(self) -> set:
        G_current = self._get_current_power_graph()
        
        # Use the grid source from the scenario
        grid_source = self._detect_grid_source()
        
        if grid_source not in G_current:
            return set()
        source_component = None
        for component in nx.connected_components(G_current):
            if grid_source in component:
                source_component = component
                break
        return source_component if source_component else set()
    
    def _detect_grid_source(self) -> str:
        """Auto-detect grid source node"""
        # Check for nodes with zero load (typical for source)
        return self.scenario.grid_source
    
    def setup_logging(self, scenario_name: str, llm_model_name: str, testcase_number: int):
        """
        Set up logging for this environment run
        
        Args:
            scenario_name: Name of the fault scenario (e.g. 'fault_scenario_5')
            llm_model_name: Name of the LLM model (e.g. 'google/gemini-2.5-pro')
            testcase_number: Test case number
        """
        # Create organized directory structure
        base_metrics_dir = "metrics"
        scenario_dir = os.path.join(base_metrics_dir, scenario_name)
        logs_dir = os.path.join(scenario_dir, "logs")
        os.makedirs(logs_dir, exist_ok=True)
        
        # Model name mapping for cleaner filenames
        model_name_mapping = {
            "meta-llama/llama-3.3-70b-instruct:free": "llama70b",
            "meta-llama/llama-3.3-70b-instruct": "llama70b",
            "google/gemini-2.5-pro": "gemini",
            "deepseek/deepseek-r1-0528:free": "deepseek",
            "deepseek/deepseek-r1-0528": "deepseek",
            "deepseek/deepseek-r1": "deepseek"
        }

        # Use mapped name if available, otherwise clean the original
        if llm_model_name in model_name_mapping:
            clean_model_name = model_name_mapping[llm_model_name]
        else:
            # Fallback: clean the original name
            clean_model_name = llm_model_name.replace('/', '_').replace(':', '_')
            print(f"[WARNING] Unknown model '{llm_model_name}', using cleaned name: {clean_model_name}")

        # Store model name for CSV logging
        self.llm_model_name = llm_model_name
        self.clean_model_name = clean_model_name
        
        # Find next available run number for this model
        run_number = 1
        while True:
            if run_number == 1:
                log_filename = f"{clean_model_name}_testcase_{testcase_number}.log"
            else:
                log_filename = f"{clean_model_name}_testcase_{testcase_number}_{run_number}.log"
            
            log_path = os.path.join(logs_dir, log_filename)
            if not os.path.exists(log_path):
                break
            run_number += 1
        
        # Set up log file
        self.log_file = open(log_path, 'w')
        self.log_path = log_path
        
        # Write header
        self.log_file.write(f"DSR Environment Log\n")
        self.log_file.write(f"{'='*50}\n")
        self.log_file.write(f"Timestamp: {datetime.now().isoformat()}\n")
        self.log_file.write(f"Scenario: {scenario_name}\n")
        self.log_file.write(f"LLM Model: {llm_model_name}\n")
        self.log_file.write(f"Test Case: {testcase_number}\n")
        self.log_file.write(f"Run Number: {run_number}\n")
        self.log_file.write(f"{'='*50}\n\n")
        self.log_file.flush()

        # Initialize CSV logging now that we have the model name
        self._initialize_csv_logging()

        print(f" Environment logging enabled: {log_path}")
        return log_path
    
    def log_message(self, message: str):
        """Log a message to both console and file"""
        # Print to console (original behavior)
        print(message)
        
        # Also write to log file if logging is enabled
        if self.log_file:
            self.log_file.write(f"{message}\n")
            self.log_file.flush()
    
    def log_timestep_reward(self, reward: float):
        """Log the timestep reward to file only"""
        if self.log_file:
            self.log_file.write(f"Timestep Reward: {reward:.2f}\n")
            self.log_file.flush()
    
    def log_llm_plan(self, plan: dict, plan_type: str = "Initial"):
        """Log the LLM plan to file only"""
        if self.log_file:
            self.log_file.write(f"\n=== {plan_type} LLM Plan ===\n")
            
            # Log crew assignments
            crew_assignments = plan.get('crew_assignments', {})
            if crew_assignments:
                self.log_file.write(f"Crew Assignments:\n")
                for crew, target in crew_assignments.items():
                    self.log_file.write(f"  {crew} -> {target}\n")
            else:
                self.log_file.write(f"Crew Assignments: None\n")
            
            # Log MPS assignments
            mps_assignments = plan.get('mps_assignments', {})
            if mps_assignments:
                self.log_file.write(f"MPS Assignments:\n")
                for mps, assignment in mps_assignments.items():
                    connection = assignment.get('connection_node', 'None')
                    loads = assignment.get('target_loads', [])
                    self.log_file.write(f"  {mps} -> Connect at {connection}, Serve loads: {loads}\n")
            else:
                self.log_file.write(f"MPS Assignments: None\n")
            
            # Log switch actions
            switch_actions = plan.get('switch_actions', [])
            if switch_actions:
                self.log_file.write(f"Switch Actions: {switch_actions}\n")
            else:
                self.log_file.write(f"Switch Actions: None\n")
            
            self.log_file.write(f"=== End {plan_type} Plan ===\n\n")
            self.log_file.flush()
    
    def close_logging(self):
        """Close the log file"""
        if self.log_file:
            self.log_file.write(f"\n{'='*50}\n")
            self.log_file.write(f"Log ended: {datetime.now().isoformat()}\n")
            self.log_file.close()
            self.log_file = None
            print(f" Environment log saved: {self.log_path}")
    
    def __del__(self):
        """Ensure log file is closed when environment is destroyed"""
        self.close_logging()