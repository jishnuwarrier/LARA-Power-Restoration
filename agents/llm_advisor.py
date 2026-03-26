# agents/llm_advisor.py

import os
import json
import time
from openai import OpenAI
from typing import Dict, List, Any
from dotenv import load_dotenv
from dsr_engine.environment import DSREnvironment
import math
load_dotenv()

# --- Configure the OpenRouter (OpenAI compatible) Client ---
try:
    client = OpenAI(
      base_url="https://openrouter.ai/api/v1",
      api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
except TypeError:
    print("ERROR: OpenRouter API Key not found. Please set the OPENROUTER_API_KEY environment variable.")
    exit()

def format_state_for_prompt(env: DSREnvironment) -> str:
    """Converts the environment state into a rich, human-readable string for the LLM."""
    
    # Basic State
    state_summary = f"Current Timestep: {env.timestep}\n\n"
    
    # === 1. NETWORK TOPOLOGY (SIMPLIFIED FOR LLM) ===
    state_summary += "Network Topology:\n"

    # Detect topology based on node count
    non_v_nodes = [node for node in env.road_graph.nodes if not node.startswith('V')]
    max_node_num = 0
    for node in non_v_nodes:
        if node.startswith('N') and node[1:].isdigit():
            max_node_num = max(max_node_num, int(node[1:]))

    # Add appropriate topology description
    if max_node_num <= 13:
        state_summary += "IEEE-13 Structure Overview:\n"
        state_summary += "  - Source Node: N0 (connected to N1)\n"
        state_summary += "  - Main feeder line: N1 → N2 → N3 → ... → N13\n"
        state_summary += "  - Branch lines from main feeder nodes\n"
        state_summary += "  - Switches: S1, S2 for network reconfiguration\n"
    else:
        state_summary += "IEEE-33 Structure Overview:\n"
        state_summary += "  - Source Node: N0 (connected to main line N1, N2, ... N18)\n"
        state_summary += "  - Line 2 (Branch from N2): N19, N20, N21, N22\n"
        state_summary += "    * Can receive power from: N2 via S1, N8 via S6, or N12 via S8\n"
        state_summary += "  - Line 3 (Branch from N3): N23, N24, N25\n"
        state_summary += "    * Can receive power from: N3 via S4, or N29 (Line 4) via S7\n"
        state_summary += "  - Line 4 (Branch from N6): N26, N27, ... N33\n"
        state_summary += "    * Can receive power from: N6 via S3, Line 3 via S7, or Line 1 via S10\n"
        state_summary += "  - Main line switches: S2, S5, S9 for sectioning\n"
    state_summary += "\n"

    # Use already calculated non_v_nodes list
    state_summary += "All Nodes: " + ", ".join(sorted(non_v_nodes)) + "\n"
    
    state_summary += "Power Edges:\n"
    # Filter out edges involving V nodes and add direct N1-N13 connection
    for edge_data in env.scenario.power_edges:
        node1, node2, distance = edge_data
        # Skip edges with V nodes
        if not (node1.startswith('V') or node2.startswith('V')):
            state_summary += f"  - {node1} <-> {node2} (distance: {distance})\n"
    
    # Add direct N1-N13 connection (replaces V1, V2, V3 path)
    state_summary += f"  - N1 <-> N13 (distance: 20)\n"
    
    if env.scenario.road_only_edges:
        state_summary += "Road-Only Edges:\n"
        for edge_data in env.scenario.road_only_edges:
            node1, node2, distance = edge_data
            # Skip edges with V nodes
            if not (node1.startswith('V') or node2.startswith('V')):
                state_summary += f"  - {node1} <-> {node2} (distance: {distance})\n"

    # Show road closures if any
    if hasattr(env, 'closed_roads') and env.closed_roads:
        state_summary += "\nRoad Closures (BLOCKED ROUTES):\n"
        for edge in sorted(env.closed_roads):
            state_summary += f"  - {edge[0]} <-> {edge[1]} (CLOSED - no travel possible)\n"
        state_summary += "  Impact: Travel distances have been recomputed to route around closures\n"
    else:
        state_summary += "\nRoad Closures: None (all roads open)\n"

    # Show speed zones if any
    if hasattr(env, 'speed_zones') and env.speed_zones:
        state_summary += "\n[WARNING]  SPEED ZONES (Road sections with modified travel speed):\n"
        for edge, config in sorted(env.speed_zones.items()):
            modifier = config['modifier']
            reason = config.get('reason', 'Speed modification')

            # Calculate effective impact
            if modifier < 1.0:
                impact = f"{(1/modifier):.1f}x slower"
            elif modifier > 1.0:
                impact = f"{modifier:.1f}x faster"
            else:
                impact = "normal speed"

            state_summary += f"  - {edge[0]} <-> {edge[1]}: {modifier}x speed ({impact}) - {reason}\n"
        state_summary += "   IMPORTANT: Consider these speed zones when planning routes.\n"
        state_summary += "     Travel times in these zones are affected. Choose alternative paths if available.\n"
    else:
        state_summary += "\nSpeed Zones: None (all roads at normal speed)\n"

    state_summary += "\n"
    
    # === 2. SWITCH STATUS ===
    state_summary += "Switch Status:\n"
    for name, is_closed in env.switch_states.items():
        status = "CLOSED" if is_closed else "OPEN"
        edge = env.scenario.switches[name].edge
        state_summary += f"  - {name}: {status} (controls line {edge[0]}<->{edge[1]})\n"
    state_summary += "\n"
    
    # === 3. NETWORK ISLANDS ANALYSIS ===
    islands_info = identify_network_islands(env)
    state_summary += "Network Islands Analysis:\n"
    state_summary += f"Grid-Connected Component: {sorted(list(islands_info['grid_connected']))}\n"
    
    if islands_info['islands']:
        state_summary += "Disconnected Islands:\n"
        for i, island in enumerate(islands_info['islands']):
            loads_in_island = []
            total_P = 0
            total_Q = 0
            total_weighted_power = 0
            
            for node in island:
                if node in env.scenario.loads and env.scenario.loads[node].P > 0:
                    load = env.scenario.loads[node]
                    loads_in_island.append(f"{node}(P={load.P}W,Q={load.Q}VAR,W={load.W})")
                    total_P += load.P
                    total_Q += load.Q
                    total_weighted_power += load.P * load.W
            
            total_S = math.sqrt(total_P**2 + total_Q**2)
            state_summary += f"  Island {i+1}: {sorted(list(island))}\n"
            state_summary += f"    Loads: {loads_in_island}\n"
            state_summary += f"    Total: P={total_P}W, Q={total_Q}VAR, S={total_S:.1f}VA, Weighted={total_weighted_power:.0f}\n"
            state_summary += f"    MPS Constraint Check: P_limit={'OK' if total_P <= 1000 else 'EXCEED'}, S_limit={'OK' if total_S <= 1200 else 'EXCEED'}\n"
    else:
        state_summary += "No Disconnected Islands (all nodes connected to grid)\n"
    state_summary += "\n"
    
    # === 4. PRE-COMPUTED TRAVEL TIMES ===
    state_summary += "Pre-computed Travel Times (RC to Fault):\n"
    for crew_name, crew in env.scenario.crews.items():
        crew_state = env.crew_states[crew_name]
        current_location = crew_state['location']
        
        state_summary += f"  {crew_name} (currently at {current_location}):\n"
        
        for dp_name, dp in env.scenario.damage_points.items():
            # Calculate travel time from current position to fault
            travel_time = calculate_travel_time_to_fault(env, crew_name, dp_name)
            work_remaining = env.damage_work_left[dp_name]
            
            if work_remaining > 0:
                state_summary += f"    -> {dp_name}: {travel_time} timesteps (fault has {work_remaining} work remaining)\n"
            else:
                state_summary += f"    -> {dp_name}: {travel_time} timesteps (COMPLETED)\n"
    
    state_summary += "\n"

    # === 4.5. FAULT-TO-FAULT DISTANCES ===
    active_faults = [dp_name for dp_name, work in env.damage_work_left.items() if work > 0]
    if len(active_faults) > 1:
        state_summary += "Distances Between Active Faults (for crew coordination):\n"
        fault_distances = calculate_fault_to_fault_distances(env, active_faults)
        for fault1 in active_faults:
            state_summary += f"  From {fault1}:\n"
            for fault2 in active_faults:
                if fault1 != fault2:
                    distance = fault_distances.get(f"{fault1}-{fault2}", "Unknown")
                    state_summary += f"    -> {fault2}: {distance} distance units\n"
        state_summary += "\n"

    # === 5. MPS TO ISLAND TRAVEL TIMES ===
    state_summary += "MPS to Island Travel Times:\n"
    for mps_name, mps_state in env.agent_states.items():
        if mps_state.get('agent_type') == 'MPS':
            current_location = mps_state['location']
            state_summary += f"  {mps_name} (currently at {current_location}):\n"
            
            # Calculate travel times to each island
            mps_island_times = calculate_mps_to_island_times(env, mps_name, islands_info)
            
            # Grid-connected component
            if islands_info['grid_connected']:
                grid_time = mps_island_times['grid_connected']
                grid_loads = [node for node in islands_info['grid_connected'] 
                             if node in env.scenario.loads and env.scenario.loads[node].P > 0]
                state_summary += f"    -> Grid-Connected Component: {grid_time} timesteps (closest access point, serves loads: {grid_loads})\n"
            
            # Disconnected islands
            for i, island in enumerate(islands_info['islands']):
                island_time = mps_island_times['islands'][i]
                loads_in_island = [node for node in island if node in env.scenario.loads and env.scenario.loads[node].P > 0]
                total_weighted_power = sum(env.scenario.loads[node].P * env.scenario.loads[node].W for node in loads_in_island)
                state_summary += f"    -> Island {i+1} {sorted(list(island))}: {island_time} timesteps (loads: {loads_in_island}, total weighted power: {total_weighted_power:.0f})\n"
    
    state_summary += "\n"
    
    # Crew Status (existing)
    state_summary += "Crew Status:\n"
    for name, state in env.crew_states.items():
        state_summary += f"  - {name}: Location={state['location']}, Resources={state['resources']}, Status={state['task']}\n"
    
    # MPS Status
    state_summary += "\nMPS Status:\n"
    for name, state in env.agent_states.items():
        if state.get('agent_type') == 'MPS':
            # Enhanced MPS status with power output info
            location_str = f"{state['location'][0]}:{state['location'][1]}" if state['location'][0] == 'NODE' else str(state['location'])
            status_str = state['task']
            if state['task'] == 'CONNECTED':
                status_str += f" (providing {state['power_output']:.0f}W)"
            state_summary += f"  - {name}: Location={location_str}, Resources={state['resources']}, Status={status_str}\n"
    
    # Fault Information with Locations
    state_summary += "\nFault Status:\n"
    unrepaired_faults = []
    for name, work in env.damage_work_left.items():
        if work > 0:
            edge = env.scenario.damage_points[name].edge
            demand = env.scenario.damage_points[name].demand
            pos = env.scenario.damage_points[name].pos
            state_summary += f"  - {name}: {work}/{demand} work left, located on line {edge[0]}<->{edge[1]} at position {pos}\n"
            unrepaired_faults.append(name)
    
    # Load Status
    state_summary += "\nLoad Status:\n"
    energized_nodes = env._get_energized_nodes_with_mps()
    total_restored_power = 0
    total_possible_power = 0
    
    for node, load in env.scenario.loads.items():
        if load.P > 0:  # Only show actual loads, not zero-power nodes
            total_possible_power += load.P * load.W
            status = "ENERGIZED" if node in energized_nodes else "DARK"
            if status == "ENERGIZED":
                total_restored_power += load.P * load.W
            state_summary += f"  - {node}: P={load.P}W, Q={load.Q}VAR, W={load.W}, Status={status}\n"
    
    restoration_percentage = (total_restored_power / total_possible_power * 100) if total_possible_power > 0 else 0
    state_summary += f"\nRestoration Progress: {total_restored_power:.0f}/{total_possible_power:.0f} weighted power ({restoration_percentage:.1f}%)\n"
    
    # === STRATEGIC SWITCH ANALYSIS ===
    state_summary += "\nStrategic Switch Analysis:\n"
    
    # Identify dark loads for switch analysis
    dark_loads = []
    dark_loads_info = {}
    for node, load in env.scenario.loads.items():
        if load.P > 0 and node not in energized_nodes:
            dark_loads.append(node)
            dark_loads_info[node] = {
                'P': load.P,
                'Q': load.Q, 
                'W': load.W,
                'weighted_power': load.P * load.W
            }
    
    if dark_loads:
        total_dark_weighted = sum(info['weighted_power'] for info in dark_loads_info.values())
        remaining_timesteps = 50 - env.timestep  # Assuming max 50 timesteps
        potential_cumulative_benefit = total_dark_weighted * remaining_timesteps
        
        state_summary += f"Dark Loads Analysis:\n"
        state_summary += f"  Current dark loads: {len(dark_loads)} nodes\n"
        for node in sorted(dark_loads):
            info = dark_loads_info[node]
            cumulative_potential = info['weighted_power'] * remaining_timesteps
            state_summary += f"    {node}: P={info['P']}W, W={info['W']}, Cumulative Potential={cumulative_potential:.0f}\n"
        
        state_summary += f"  Total Dark Weighted Power: {total_dark_weighted:.0f}\n"
        state_summary += f"  Total Cumulative Potential if ALL energized now: {potential_cumulative_benefit:.0f}\n"
        
        # Analyze OPEN switches for potential benefits
        state_summary += f"\nOPEN Switch Opportunity Analysis:\n"
        open_switches = [name for name, is_closed in env.switch_states.items() if not is_closed]
        
        if open_switches:
            for switch_name in open_switches:
                switch_edge = env.scenario.switches[switch_name].edge
                state_summary += f"  {switch_name} (controls {switch_edge[0]}<->{switch_edge[1]}):\n"
                state_summary += f"    STATUS: Currently OPEN - closing would connect these endpoints\n"
                state_summary += f"    ANALYSIS NEEDED: Trace which dark loads would be energized if closed\n"
                state_summary += f"    LOOP CHECK: Verify no cycles created before closure\n"
        else:
            state_summary += "  No OPEN switches available for strategic closure\n"
    else:
        state_summary += "All loads currently energized - no switch analysis needed\n"
    
    state_summary += "\n"
    
    return state_summary

def identify_network_islands(env: DSREnvironment) -> dict:
    """Identify disconnected islands in the current network state (excluding V nodes)"""
    import networkx as nx
    
    # Get current power graph (with faults and open switches removed)
    current_graph = env._get_current_power_graph()
    
    # Find all connected components
    components = list(nx.connected_components(current_graph))
    
    # Identify which component contains the grid source
    grid_source = env.scenario.grid_source
    grid_connected = set()
    islands = []
    
    for component in components:
        # Filter out V nodes from each component
        filtered_component = {node for node in component if not node.startswith('V')}
        
        if grid_source in component:
            grid_connected = filtered_component
        else:
            # Only add as island if it has non-V nodes
            if filtered_component:
                islands.append(filtered_component)
    
    return {
        'grid_connected': grid_connected,
        'islands': islands
    }

def calculate_mps_to_island_times(env: DSREnvironment, mps_name: str, islands_info: dict) -> dict:
    """Calculate MPS travel times to reach each island (closest node in each island)"""
    mps_state = env.agent_states[mps_name]
    mps_obj = env.scenario.mps[mps_name]
    current_location = mps_state['location']
    
    # Get current node position
    if current_location[0] == 'NODE':
        current_node = current_location[1]
    elif current_location[0] == 'EDGE':
        # For edge position, use the closest endpoint (simplified)
        edge_nodes = [current_location[1], current_location[2]]
        current_node = edge_nodes[0]  # Could be optimized to choose closest endpoint
    else:
        return {'grid_connected': 999, 'islands': []}
    
    result = {
        'grid_connected': 999,
        'islands': []
    }
    
    # Calculate time to grid-connected component (closest N-node)
    if islands_info['grid_connected']:
        # Check if MPS is already in grid-connected component
        if current_node in islands_info['grid_connected']:
            result['grid_connected'] = 0  # Already in grid component
        else:
            min_time_to_grid = float('inf')
            for node in islands_info['grid_connected']:
                if node.startswith('N') and node[1:].isdigit():  # Only consider N-nodes for MPS connection
                    if current_node in env.travel_dist and node in env.travel_dist[current_node]:
                        distance = env.travel_dist[current_node][node]
                        travel_time = max(1, math.ceil(distance / mps_obj.speed))
                        min_time_to_grid = min(min_time_to_grid, travel_time)
            
            result['grid_connected'] = min_time_to_grid if min_time_to_grid != float('inf') else 999
    
    # Calculate time to each disconnected island (closest N-node in each island)
    for island in islands_info['islands']:
        # Check if MPS is already in this island
        if current_node in island:
            result['islands'].append(0)  # Already in this island
        else:
            min_time_to_island = float('inf')
            valid_targets_found = False
            
            for node in island:
                if node.startswith('N') and node[1:].isdigit():  # Only consider N-nodes for MPS connection
                    valid_targets_found = True
                    if current_node in env.travel_dist and node in env.travel_dist[current_node]:
                        distance = env.travel_dist[current_node][node]
                        travel_time = max(1, math.ceil(distance / mps_obj.speed))
                        min_time_to_island = min(min_time_to_island, travel_time)
                        # print(f"[DEBUG MPS TRAVEL] {mps_name} from {current_node} to {node}: distance={distance}, time={travel_time}")
            
            if not valid_targets_found:
                # Island has no N-nodes, MPS cannot connect
                result['islands'].append(999)
                # print(f"[DEBUG MPS TRAVEL] Island {island} has no N-nodes for MPS connection")
            else:
                result['islands'].append(min_time_to_island if min_time_to_island != float('inf') else 999)
    
    return result

def calculate_travel_time_to_fault(env: DSREnvironment, crew_name: str, dp_name: str) -> int:
    """Calculate travel time from crew's current location to a specific fault - using same logic as environment"""
    crew_state = env.crew_states[crew_name]
    crew_obj = env.scenario.crews[crew_name]
    current_location = crew_state['location']
    dp = env.scenario.damage_points[dp_name]
    fault_location = ('EDGE', dp.edge[0], dp.edge[1], dp.pos)
    
    # REUSE the exact same logic from environment._initiate_repair_action
    if current_location[0] == 'NODE':
        current_node = current_location[1]
        
        # Check if on fault edge
        if current_node in dp.edge:
            # On fault edge - calculate on-edge travel
            edge_data = env.power_graph.get_edge_data(dp.edge[0], dp.edge[1])
            if edge_data is None:
                edge_data = env.power_graph.get_edge_data(dp.edge[1], dp.edge[0])
            
            on_edge_dist = dp.pos if current_node == dp.edge[0] else (edge_data['distance'] - dp.pos)
            travel_time = max(1, math.ceil(on_edge_dist / crew_obj.speed))
            
        else:
            # Not on fault edge - find shortest path to fault edge (EXACT SAME LOGIC AS ENVIRONMENT)
            # Check if nodes are reachable (may not be if road containing fault was closed)
            try:
                dist_to_nodes = [env.travel_dist[current_node][dp.edge[0]],
                               env.travel_dist[current_node][dp.edge[1]]]
            except KeyError:
                # Fault is on a closed/removed road - unreachable
                return float('inf')

            if dist_to_nodes[0] <= dist_to_nodes[1]:
                target_node = dp.edge[0]
                on_edge_dist = dp.pos
                node_to_node_dist = dist_to_nodes[0]
            else:
                target_node = dp.edge[1]
                edge_data = env.power_graph.get_edge_data(dp.edge[0], dp.edge[1])
                if edge_data is None:
                    edge_data = env.power_graph.get_edge_data(dp.edge[1], dp.edge[0])
                on_edge_dist = edge_data['distance'] - dp.pos
                node_to_node_dist = dist_to_nodes[1]

            total_distance = node_to_node_dist + on_edge_dist
            travel_time = max(1, math.ceil(total_distance / crew_obj.speed))
            
    elif current_location[0] == 'EDGE':
        # On an edge - use the exact same edge-to-edge calculation as environment
        current_edge = (current_location[1], current_location[2])
        current_pos = current_location[3]

        # Handle self-loop edges (invalid damage point locations)
        if current_edge[0] == current_edge[1]:
            # Treat as being at the node
            current_node = current_edge[0]
            try:
                dist_to_nodes = [env.travel_dist[current_node][dp.edge[0]],
                               env.travel_dist[current_node][dp.edge[1]]]
            except KeyError:
                # Fault is on a closed/removed road - unreachable
                return float('inf')

            if dist_to_nodes[0] <= dist_to_nodes[1]:
                target_node = dp.edge[0]
                on_edge_dist = dp.pos
                node_to_node_dist = dist_to_nodes[0]
            else:
                target_node = dp.edge[1]
                edge_data = env.road_graph.get_edge_data(dp.edge[0], dp.edge[1])
                if edge_data is None:
                    edge_data = env.road_graph.get_edge_data(dp.edge[1], dp.edge[0])
                on_edge_dist = edge_data['distance'] - dp.pos if edge_data else 0
                node_to_node_dist = dist_to_nodes[1]

            total_distance = node_to_node_dist + on_edge_dist
        else:
            # Normal edge-to-edge calculation
            total_distance, path = env._calculate_edge_to_edge_distance(
                current_edge, current_pos, dp.edge, dp.pos
            )

        # Handle infinity distance (unreachable)
        if total_distance == float('inf'):
            travel_time = 999
        else:
            travel_time = max(1, math.ceil(total_distance / crew_obj.speed))
    
    else:
        travel_time = 999  # Unknown location type
    
    return travel_time

def calculate_fault_to_fault_distances(env: DSREnvironment, active_faults: List[str]) -> Dict[str, float]:
    """Calculate distances between all combinations of active faults for crew coordination"""
    fault_distances = {}

    for fault1 in active_faults:
        for fault2 in active_faults:
            if fault1 != fault2:
                dp1 = env.scenario.damage_points[fault1]
                dp2 = env.scenario.damage_points[fault2]

                # Get fault positions on edges
                fault1_edge = dp1.edge
                fault1_pos = dp1.pos
                fault2_edge = dp2.edge
                fault2_pos = dp2.pos

                # Calculate distance between the two fault positions
                try:
                    if fault1_edge == fault2_edge:
                        # Same edge - simple distance calculation
                        distance = abs(fault1_pos - fault2_pos)
                    else:
                        # Different edges - calculate via shortest path through network
                        # Use both endpoints of each edge to find shortest path
                        min_distance = float('inf')

                        for node1 in fault1_edge:
                            for node2 in fault2_edge:
                                if node1 in env.travel_dist and node2 in env.travel_dist[node1]:
                                    # Distance = distance to node1 + path between nodes + distance from node2
                                    dist_to_node1 = fault1_pos if fault1_edge[0] == node1 else (env.power_graph.get_edge_data(fault1_edge[0], fault1_edge[1])['distance'] - fault1_pos)
                                    dist_from_node2 = fault2_pos if fault2_edge[0] == node2 else (env.power_graph.get_edge_data(fault2_edge[0], fault2_edge[1])['distance'] - fault2_pos)
                                    path_distance = env.travel_dist[node1][node2]

                                    total_distance = dist_to_node1 + path_distance + dist_from_node2
                                    min_distance = min(min_distance, total_distance)

                        distance = min_distance if min_distance != float('inf') else 999

                    fault_distances[f"{fault1}-{fault2}"] = round(distance, 1)

                except Exception:
                    # Fallback for any calculation errors
                    fault_distances[f"{fault1}-{fault2}"] = 999

    return fault_distances

# "meta-llama/llama-3.3-70b-instruct:free"
def get_llm_plan(env: DSREnvironment,
                 model_name: str = "meta-llama/llama-3.3-70b-instruct",  # Paid version (remove :free for better determinism)
                 #model_name: str = "meta-llama/llama-3.3-70b-instruct:free",  # Free version (non-deterministic)
                 #model_name: str = "deepseek/deepseek-r1:free",
                 correction_context: str = None,
                 prompt_path: str = None,
                 temperature: float = 0.0) -> Dict:
    """
    Gets a high-level strategic plan from the LLM, now with rich context.
    """
    import time
    import os  # Ensure os is available for provider preference
    start_time = time.time()

    state_prompt = format_state_for_prompt(env)

    # Load system prompt from file if prompt_path is provided, otherwise use hardcoded prompt
    if prompt_path and prompt_path.strip():
        try:
            import os
            # Handle relative paths from the project root
            if not os.path.isabs(prompt_path):
                # Get the directory containing this file
                current_dir = os.path.dirname(os.path.abspath(__file__))
                # Go up one level to project root
                project_root = os.path.dirname(current_dir)
                prompt_path = os.path.join(project_root, prompt_path)

            with open(prompt_path, 'r', encoding='utf-8') as f:
                system_prompt = f.read()
            print(f"[LLM] Using custom prompt from: {prompt_path}")
        except Exception as e:
            print(f"[LLM] ERROR loading prompt from {prompt_path}: {e}")
            print(f"[LLM] Falling back to hardcoded system prompt")
            prompt_path = None  # Fall back to hardcoded prompt

    if not prompt_path or not prompt_path.strip():
        # Use hardcoded system prompt (default behavior)
        system_prompt = """
    You are an expert power system restoration strategist coordinating repair crews AND mobile power sources to maximize cumulative weighted power restoration.

    **DIRECT JSON MODE - NO REASONING TEXT:**
    You MUST respond with ONLY valid JSON. Do NOT include any reasoning, explanations, or text before/after the JSON.
    Analyze the situation internally but output ONLY the JSON response.

    **ANALYSIS STEPS (INTERNAL - DO NOT PRINT):**
    Perform these checks internally but do NOT output the reasoning:

    1) **BACKBONE_CHECK**
    - Determine if any active fault disconnects N0 from all islands with loads (backbone-critical).
    - List candidate backbone faults f* (e.g., DP1) and which islands they block.

    2) **SWITCH_TABLE**
    For each OPEN switch S(u,v):
    - Cycle check: skip if u↔v is already connected (would create loop).
    - Isolation check: if N0 is currently isolated by backbone faults, ImmediateBenefit(S)=0.
    - Else compute: NewlyEnergizedLoads(S), W_sum(S)=Σ(P*W) over those loads, T=current_timestep+1.
    - Record: [S, ImmediateBenefit(S)=W_sum(S) * (H - T)] where H=max_timesteps-current_timestep.

    3) **MPS_TABLE**
    For each island I:
    - Enumerate all valid load combinations with P≤1000W AND S≤1200VA; choose combo with max Σ(P*W).
    - Compute T_connect(I)=travel_time_to_I+1; if T_grid(I) exists sooner via repairs/switches, mark as REDUNDANT.
    - Record non-redundant: [Island I, best_combo, W_sum(I), T_connect(I), Benefit(I)=W_sum(I)*(H - T_connect(I))].

    4) **REPAIR_TABLE**
    For each fault DPk:
    - For k crews in {1,2}, approximate repair_time(k)=ceil(work_remaining / k).
    - For each crew, use given travel_time; earliest arrival starts work; later arrivals reduce remaining time on arrival.
    - Compute T_k(k)=arrival/repair completion time; W_sum(k)=Σ(P*W) for loads that become reachable ONLY when DPk is cleared (exclude loads energized sooner by switches/MPS).
    - Record: [DPk, k, T_k(k), Benefit_k(k)=W_sum(k)*(H - T_k(k))].

    5) **MARGINALS & ASSIGNMENT**
    - Rank actions by marginal ΔBenefit with the next free crew; colocate crews on the same DP only if ΔBenefit_same_DP ≥ best alternative by ≥5% (tie-break by earlier T).
    - Produce a clean crew_assignments consistent with the top marginal gains.

    6) **SWITCH_SELECTION**
    - Include only switches with ImmediateBenefit(S) > 0 at t+1 and that maintain radiality.
    - Prefer earlier execution when multiple switches have similar benefit.

    7) **MPS_SELECTION**
    - Include only non-redundant islands (T_grid ≥ T_connect).
    - Pick nearest connection_node in the island.

    8) **SELF-CHECK (HARD)**
    - Radiality: no cycles after proposed switch_actions.
    - MPS legality: P≤1000W AND S≤1200VA; connection_node is an N-node in same island as target_loads.
    - No "prep" switches: remove any switch that energizes 0 loads at t+1 under current topology.
    - If any check fails, revise once and re-check.

    9) **PLAN DIVERSITY**
    - Do NOT force diversity in crew_assignments if marginal-gain logic picks the same target; diversify via switch_actions and mps_assignments across the 3 plans.

    **OPTIMIZATION OBJECTIVE (CRITICAL):**
    Maximize CUMULATIVE weighted power restoration: ∑(P × W × time_restored)
    - Each load contributes P×W points per timestep while energized
    - Earlier restoration = higher cumulative score
    - Example: Load with P=500W, W=4 restored at timestep 2 contributes: 500×4×(total_timesteps-2)

    **STRATEGIC COORDINATION PRINCIPLES:**
    1. **RC-MPS COORDINATION**: RCs repair faults for permanent restoration; MPS provides temporary power
    2. **TIMING OPTIMIZATION**: Deploy MPS early to high-value islands while RCs work on critical faults
    3. **RESOURCE EFFICIENCY**: Balance travel time vs cumulative weighted power gained
    4. **AVOID REDUNDANCY**: Don't deploy MPS where RCs will restore grid soon

    **REPAIR CAPACITIES & NUMERIC DEFAULTS:**
    - Unless specified, any DP has crew capacity = 2 (two crews can work in parallel, reducing repair time proportionally)
    - If crew efficiency not provided: efficiency_per_crew = 1 work/timestep
    - Two crews on same DP: repair_time ≈ ceil(work_remaining / 2)
    - Travel + repair times are additive; switch operations take 1 timestep

    **RC ASSIGNMENT STRATEGY (CRITICAL - MAXIMIZE P×W, NOT MINIMIZE DISTANCE):**
    - **ABSOLUTE PRIORITY - NETWORK CRITICAL FAULTS**: If a fault is located on/near the source node (N0) or main feeder lines that serve as the backbone for entire network sections:
      * These faults MUST be highest priority regardless of individual P×W calculation
      * The rest of the network cannot function without these critical connections restored
      * Example: A fault near N0 blocks power to ALL downstream loads - repair this first even if individual P×W seems lower
      * Assign multiple crews if capacity allows to minimize restoration time for network-critical faults

    - **PRIMARY OBJECTIVE**: After critical network faults, prioritize faults that restore highest cumulative weighted power (P×W) when repaired
    - **AVOID NEAREST-FAULT TRAP**: Do NOT simply assign crews to closest faults - this suboptimizes cumulative reward
    - **STRATEGIC CALCULATION**: For each fault, calculate:
      * Total P×W of loads that will be restored when fault is repaired
      * Time to complete repair: (travel_time + repair_time) where repair_time = demand ÷ crew_efficiency
      * Cumulative benefit: P×W × (max_timesteps - completion_time)
      * Rank faults by cumulative benefit, NOT by travel distance
    - **MULTI-CREW COORDINATION**: Multiple RCs can be assigned to the same high-value fault if:
      * The fault has capacity ≥ 2 (can accommodate multiple crews working simultaneously)
      * Combined crew efficiency reduces repair time significantly
      * The P×W benefit of faster completion outweighs splitting crews to separate faults
      * Example: Two crews on high P×W fault (capacity=2) may provide more cumulative reward than each crew on separate low P×W faults
    - **COORDINATION INSIGHT**: Use fault-to-fault distances to optimize crew sequencing after initial assignment
    - **LOAD IMPACT ANALYSIS**: A fault serving high-weight loads (W=8-10) may justify longer travel time over a nearby fault serving low-weight loads (W=1-2)

    **MPS DEPLOYMENT STRATEGY (STRICT CONSTRAINTS):**

    **POWER LIMITS (MUST COMPLY):**
    - HARD CONSTRAINT: Selected loads must have total P ≤ 1000W AND total S ≤ 1200VA
    - S (apparent power) = √(P² + Q²) for selected load combination
    - VIOLATION = INVALID ASSIGNMENT

    **CONNECTION RULES:**
    - MPS can ONLY connect to N-nodes (N1, N2, ...)
    - Connect to NEAREST N-node in target island (minimizes travel time)
    - Once connected, MPS can power ANY loads in that island (subject to power limits)

    **MPS TIMING & NON-REDUNDANCY (CRITICAL):**
    - For each island, enumerate load combinations satisfying P≤1000W and S≤1200VA; compute combo_weight = sum(P*W)
    - MPS arrival time to island I is given; connection takes 1 timestep
    - **REDUNDANCY AVOIDANCE**: If the island will be grid-energized by RCs or by switch bypass at time T_grid < T_MPS_arrival+1, do NOT deploy MPS there
    - Choose the combo that maximizes combo_weight * (H - T_connect), where T_connect is the connection time, subject to the redundancy rule above
    - Connect at the nearest N-node in the island

    **SWITCH OPERATIONS STRATEGY (CRITICAL - PRIORITIZE THIS):**

    **SWITCH ANALYSIS ALGORITHM (STEP-BY-STEP):**
    For each currently OPEN switch Sx(u–v):
    1. **CYCLE CHECK**: If a path u↔v already exists, skip (would create loop)
    2. **CONNECTIVITY CHECK**: If closing Sx creates a path from N0 to DARK loads, compute:
       * ImmediateBenefit_Sx = (sum P*W of newly energized loads) * (H - (current_timestep + 1))
       * Where H = max_timesteps - current_timestep
    3. **N0 ISOLATION CHECK**: If N0 is isolated by a backbone-critical fault (no N0↔any island path), ImmediateBenefit_Sx = 0 (cannot energize yet)
    4. **RANKING**: Rank switches by ImmediateBenefit_Sx and schedule early (timestep 1–2) if legal
    
    3. **STRATEGIC TIMING IMPERATIVE:**
       - Execute high-benefit switch closures IMMEDIATELY (timestep 1-2)
       - Each timestep delay = lost P×W×1 cumulative reward
       - Switch operations complete in 1 timestep, repairs take 5-15 timesteps
       - Early switch actions maximize cumulative reward accumulation
    
    4. **SWITCH-REPAIR COORDINATION:**
       - After beneficial switch closures, faulted lines may become lower priority
       - Focus repair crews on faults that cannot be bypassed by alternative switching
       - Some faults become non-critical if loads are served via alternate switch paths
    
    5. **RADIALITY CONSTRAINT VERIFICATION:**
       - NEVER create loops - maintain tree topology at all times
       - Before suggesting switch closure, verify it doesn't create cycles
       - Use network topology information to trace potential paths
    
    **CRITICAL DECISION PROCESS (CUMULATIVE P×W OPTIMIZATION):**
    - **NETWORK CRITICALITY CHECK FIRST**: Identify any faults on/near source node N0 or main backbone feeders:
      * These are ABSOLUTE PRIORITY - entire network sections depend on them
      * Assign maximum available crews to critical network faults immediately
      * Example: Fault between N0-N1 blocks ALL downstream power - repair this before anything else
    - **SWITCH ANALYSIS**: For each OPEN switch: "What loads become energized if I close this?"
    - **BENEFIT CALCULATION**: Calculate P×W×remaining_timesteps for those loads
    - **HIGH-VALUE THRESHOLD**: If benefit > 5000 → strongly prioritize in switch_actions
    - **REPAIR ANALYSIS**: For non-critical faults: Calculate total P×W of loads restored + time to complete
    - **MULTI-CREW EVALUATION**: For high P×W faults (or critical faults) with capacity ≥ 2:
      * Compare: (Single crew repair time) vs (Multi-crew repair time)
      * Calculate: P×W benefit × time saved by faster completion
      * If multi-crew benefit > sum of separate fault benefits → assign multiple crews to same fault
    - **STRATEGIC COMPARISON**: Compare switch benefits vs repair benefits - choose actions with highest cumulative P×W return
    - **DISTANCE TRAP AVOIDANCE**: NEVER choose closest fault/switch - always choose highest P×W benefit (after critical network faults)
    - **EXECUTION PRIORITY**: Execute multiple beneficial switches simultaneously if no loops created

    **MANDATORY JSON RESPONSE FORMAT:**
    Your response MUST be a valid JSON array containing exactly 3 different strategic plans.
    Each plan is an object with exactly these three keys:
    
    [
        {
            "crew_assignments": {
                "R1": "DP2",
                "R2": "DP1"
            },
            "mps_assignments": {
                "MPS1": {
                    "connection_node": "N11",
                    "target_loads": ["N11", "N12", "N8"]
                }
            },
            "switch_actions": ["S2"]
        },
        {
            "crew_assignments": {
                "R1": "DP1",
                "R2": "DP3"
            },
            "mps_assignments": {
                "MPS1": {
                    "connection_node": "N5",
                    "target_loads": ["N5", "N8"]
                }
            },
            "switch_actions": ["S1", "S3"]
        },
        {
            "crew_assignments": {
                "R1": "DP3",
                "R2": "DP2"
            },
            "mps_assignments": {
                "MPS1": {
                    "connection_node": "N8",
                    "target_loads": ["N8", "N12"]
                }
            },
            "switch_actions": []
        }
    ]

    **REQUIRED JSON STRUCTURE RULES:**
    1. Response MUST be an array of exactly 3 plan objects
    2. Each plan object must have all three keys: "crew_assignments", "mps_assignments", "switch_actions"
    3. "crew_assignments": Dictionary mapping crew names to damage point names
    4. "mps_assignments": Dictionary mapping MPS names to objects with:
       - "connection_node": String (must be N-node like "N5", "N11")
       - "target_loads": Array of strings (load node names)
    5. "switch_actions": Array of strings (switch names to toggle, e.g. ["S1", "S2"])
    6. ALL THREE KEYS must be present in each plan, even if empty
    7. Use ONLY node/switch/damage point names that exist in the network
    8. Each of the 3 plans should represent different strategic approaches

    **VALIDATION REQUIREMENTS:**
    - MPS target_loads MUST satisfy: total_P ≤ 1000W AND total_S ≤ 1200VA
    - connection_node MUST be N-node within same island as target_loads
    - Assignments must optimize cumulative P×W×time, not just instantaneous P×W
    - Response must be valid JSON - no extra text, comments, or explanations outside JSON
    """

    # Add correction context if this is a correction request
    correction_section = ""
    if correction_context:
        correction_section = f"""
    ** PLAN CORRECTION REQUIRED:**
    {correction_context}
    
    **CRITICAL: Address ALL validation errors above in your corrected plan.**
    """

    user_prompt = f"""
    Analyze the current state and create 3 optimal strategic plans to maximize CUMULATIVE weighted power restoration.
    {correction_section}
    {state_prompt}

    **OPTIMIZATION GUIDELINES (Internal Analysis):**
    - Maximize P×W×remaining_timesteps for all decisions
    - RC: Prioritize faults with highest cumulative weighted power benefit (travel_time + repair_time vs P×W×remaining_timesteps)
    - MPS: Deploy to high-value islands not quickly restored by grid repairs, respect P≤1000W AND S≤1200VA limits
    - Switches: Close switches that energize high P×W loads immediately, verify radiality (no loops)
    - Coordinate: MPS to islands not grid-restored within 3 timesteps, RCs to critical/high-value faults

    **PLAN DIVERSITY:**
    - Create 3 different strategic approaches
    - Diversify via switch_actions and mps_assignments
    - May assign both crews to same DP if it maximizes cumulative benefit

    **CRITICAL PRIORITY:**
    N0 is the SOURCE NODE. Faults on N0-N1 or N1-N2 connections are HIGHEST PRIORITY as they isolate the entire network.

    **OUTPUT FORMAT - JSON ARRAY ONLY:**
    Return ONLY a JSON array with NO text before or after. Example format:

    [
        {{
            "crew_assignments": {{"R1": "DP2", "R2": "DP1"}},
            "mps_assignments": {{"MPS1": {{"connection_node": "N11", "target_loads": ["N11", "N12"]}}}},
            "switch_actions": ["S2"]
        }},
        {{
            "crew_assignments": {{"R1": "DP1", "R2": "DP3"}},
            "mps_assignments": {{"MPS1": {{"connection_node": "N5", "target_loads": ["N5"]}}}},
            "switch_actions": []
        }},
        {{
            "crew_assignments": {{"R1": "DP3", "R2": "DP2"}},
            "mps_assignments": {{"MPS1": {{"connection_node": "N8", "target_loads": ["N8"]}}}},
            "switch_actions": ["S1"]
        }}
    ]

    Respond with the JSON array now:
    """
    print(f"[LLM] Using hardcoded system prompt")

    # Print minimal prompt info (full prompt disabled to avoid duplication)
    print(f"\n[LLM QUERY] Model: {model_name}, Timestep: {env.timestep}")
    print("="*50)
    
    try:
        # Add delay to respect rate limits for free models
        # time.sleep(4)  # 4 seconds between calls (16 calls/min = ~3.75s spacing)
        
        # Build request parameters optimized for JSON-only output
        request_params = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,    # Default 0.0 for deterministic output (greedy decoding)
            "seed": 42,                    # Fixed seed for reproducibility
            "max_tokens": 1500,            # Reduced for JSON-only output (no reasoning text)
            "timeout": 60                  # Reduced timeout for faster responses
        }

        # IMPORTANT: Lock to specific provider for better determinism
        # This reduces routing variance by ensuring all requests go to same backend
        provider_preference = os.environ.get("OPENROUTER_PROVIDER", None)
        if provider_preference:
            # Use OpenRouter's provider preference system
            request_params["provider"] = {
                "order": [provider_preference],  # Force this provider
                "allow_fallbacks": False         # Don't fallback to other providers
            }
            print(f"[DEBUG] Locked to provider: {provider_preference}")

        print(f"system prompt = {system_prompt}")
        print(f"user prompt = {user_prompt}")
        # Only add response_format for models that support it (OpenAI models)
        if "openai" in model_name.lower() or "gpt" in model_name.lower():
            request_params["response_format"] = {"type": "json_object"}
        
        # Add detailed debugging for API call
        print(f"\n[DEBUG] Making API call to model: {model_name}")
        print(f"[DEBUG] Request parameters: {list(request_params.keys())}")
        print(f"[DEBUG] Temperature: {request_params.get('temperature', 'default')}")
        print(f"[DEBUG] Timeout: {request_params.get('timeout', 'default')}")
        print(f"[DEBUG] Max tokens: {request_params.get('max_tokens', 'default')}")

        try:
            completion = client.chat.completions.create(**request_params)
            response_time = time.time() - start_time

            # Debug completion object
            print(f"\n[DEBUG] API Response received after {response_time:.2f} seconds")
            print(f"[DEBUG] Completion object type: {type(completion)}")
            print(f"[DEBUG] Completion has choices: {hasattr(completion, 'choices')}")
            if hasattr(completion, 'choices'):
                print(f"[DEBUG] Number of choices: {len(completion.choices)}")
                if completion.choices:
                    print(f"[DEBUG] First choice type: {type(completion.choices[0])}")
                    print(f"[DEBUG] First choice has message: {hasattr(completion.choices[0], 'message')}")
                    if hasattr(completion.choices[0], 'message'):
                        print(f"[DEBUG] Message has content: {hasattr(completion.choices[0].message, 'content')}")

            response_content = completion.choices[0].message.content

            print(f"\n[LLM RESPONSE] Time: {response_time:.2f} seconds")
            print(f"[DEBUG] Raw response content type: {type(response_content)}")
            print(f"[DEBUG] Raw response content length: {len(response_content) if response_content else 'None'}")
            print("="*80)
            print(f"RAW RESPONSE CONTENT: '{response_content}'")
            print("="*80)

        except Exception as api_error:
            print(f"[LLM Planner] ERROR: API call failed: {api_error}")
            print(f"[DEBUG] Exception type: {type(api_error)}")
            fallback_plan = {
                'crew_assignments': {},
                'mps_assignments': {},
                'switch_actions': []
            }
            return [fallback_plan]

        # Validate response content
        if not response_content or response_content.strip() == "":
            print("[LLM Planner] ERROR: Empty response from LLM - returning fallback plan")
            print(f"[DEBUG] response_content is None: {response_content is None}")
            print(f"[DEBUG] response_content equals empty string: {response_content == ''}")
            fallback_plan = {
                'crew_assignments': {},
                'mps_assignments': {},
                'switch_actions': []
            }
            return [fallback_plan]
        
        try:
            # Clean up response content - extract JSON array or object
            cleaned_content = response_content.strip()

            # Look for JSON in the response - try array first (we ask for array of 3 plans), then object
            json_start = -1
            json_end = -1
            is_array = False

            # First try to find JSON array [...]
            for i, char in enumerate(cleaned_content):
                if char == '[':
                    json_start = i
                    is_array = True
                    break

            # If no array found, look for JSON object {...}
            if json_start == -1:
                for i, char in enumerate(cleaned_content):
                    if char == '{':
                        json_start = i
                        is_array = False
                        break

            # Find the end of JSON structure (matching closing bracket/brace)
            if json_start != -1:
                if is_array:
                    bracket_count = 0
                    for i in range(json_start, len(cleaned_content)):
                        if cleaned_content[i] == '[':
                            bracket_count += 1
                        elif cleaned_content[i] == ']':
                            bracket_count -= 1
                            if bracket_count == 0:
                                json_end = i + 1
                                break
                else:
                    brace_count = 0
                    for i in range(json_start, len(cleaned_content)):
                        if cleaned_content[i] == '{':
                            brace_count += 1
                        elif cleaned_content[i] == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                json_end = i + 1
                                break

            if json_start != -1 and json_end != -1:
                json_content = cleaned_content[json_start:json_end]
                print(f"[LLM Planner] DEBUG: Found JSON {'array' if is_array else 'object'} in response")
            else:
                # Fallback: try removing markdown blocks
                json_content = cleaned_content
                if json_content.startswith("```json"):
                    json_content = json_content[7:]
                elif json_content.startswith("```"):
                    json_content = json_content[3:]
                if json_content.endswith("```"):
                    json_content = json_content[:-3]
                json_content = json_content.strip()
                print(f"[LLM Planner] DEBUG: Using markdown fallback extraction")

            plan_object = json.loads(json_content)
            print(f"[LLM Planner] DEBUG: Successfully parsed JSON {'array' if isinstance(plan_object, list) else 'object'}")
        except json.JSONDecodeError as json_error:
            print(f"[LLM Planner] JSON Parse Error: {json_error}")
            print(f"[LLM Planner] Extracted JSON content: '{json_content[:500]}...'")

            # Try one more fallback: create a basic plan when no JSON is found
            print(f"[LLM Planner] No valid JSON found, creating fallback plan")

            # Create a basic fallback plan focusing on critical faults
            fallback_plan = {
                'crew_assignments': {'R1': 'DP1', 'R2': 'DP2'},
                'mps_assignments': {'MPS1': {'connection_node': 'N5', 'target_loads': []}},
                'switch_actions': []
            }

            plan_object = fallback_plan
            print(f"[LLM Planner] Using fallback plan: {fallback_plan}")

        # Handle both single plan object and array of plans
        if isinstance(plan_object, list):
            print(f"[LLM Planner] DEBUG: Received array of {len(plan_object)} plans, using first plan")
            if len(plan_object) > 0:
                plan_object = plan_object[0]
            else:
                print(f"[LLM Planner] ERROR: Received empty plan array - using fallback")
                plan_object = {
                    'crew_assignments': {},
                    'mps_assignments': {},
                    'switch_actions': []
                }

        # Validate response is a plan object
        if not isinstance(plan_object, dict):
            print(f"[LLM Planner] ERROR: Response is not a JSON object: {type(plan_object)} - using fallback")
            plan_object = {
                'crew_assignments': {},
                'mps_assignments': {},
                'switch_actions': []
            }

        # Validate plan has required keys - fix missing keys instead of returning error
        required_keys = ['crew_assignments', 'mps_assignments', 'switch_actions']
        for key in required_keys:
            if key not in plan_object:
                print(f"[LLM Planner] WARNING: Plan missing required key: {key} - adding empty value")
                if key == 'switch_actions':
                    plan_object[key] = []
                else:
                    plan_object[key] = {}

        # Ensure all required keys exist in the plan
        if 'crew_assignments' not in plan_object:
            plan_object['crew_assignments'] = {}
            print(f"[LLM Planner] WARNING: Missing crew_assignments, added empty dict")

        if 'mps_assignments' not in plan_object:
            plan_object['mps_assignments'] = {}
            print(f"[LLM Planner] WARNING: Missing mps_assignments, added empty dict")

        if 'switch_actions' not in plan_object:
            plan_object['switch_actions'] = []
            print(f"[LLM Planner] WARNING: Missing switch_actions, added empty list")

        print(f"[LLM Planner] Received plan: {plan_object}")

        return [plan_object]  # Return as single-item list for compatibility with existing code

    except Exception as e:
        print(f"[LLM Planner] ERROR: Failed to get or parse LLM plan. Details: {e}")
        fallback_plan = {
            'crew_assignments': {},
            'mps_assignments': {},
            'switch_actions': []
        }
        return [fallback_plan]

def get_llm_reassignment(env, crew_name, available_tasks, model_name: str = "meta-llama/llama-3.3-70b-instruct") -> str:
    """
    Ask LLM to decide what an idle crew should work on next using rich context similar to get_llm_plan.
    """
    # Use the same rich state formatting as get_llm_plan
    state_summary = format_state_for_prompt(env)
    
    # Get specific crew information
    crew_state = env.crew_states[crew_name]
    crew_obj = env.scenario.crews[crew_name]
    
    # Build detailed context for the specific crew needing reassignment
    reassignment_context = f"""
REASSIGNMENT REQUEST:
Crew {crew_name} has completed its original task and needs a new assignment.

Current Crew State:
- Location: {crew_state['location']}
- Resources Remaining: {crew_state['resources']}/{crew_obj.resource}
- Efficiency: {crew_obj.efficiency} work units per timestep
- Speed: {crew_obj.speed} distance units per timestep

Available Damage Points for Assignment:
"""
    
    # Add detailed info about available tasks
    for task in available_tasks:
        dp = env.scenario.damage_points[task]
        work_left = env.damage_work_left[task]
        travel_time = calculate_travel_time_to_fault(env, crew_name, task)
        
        # Calculate completion time estimate
        repair_time = math.ceil(work_left / crew_obj.efficiency) if crew_obj.efficiency > 0 else 999
        total_time = travel_time + repair_time
        
        reassignment_context += f"- {task}: {work_left}/{dp.demand} work remaining, travel time: {travel_time} timesteps, estimated completion: {total_time} timesteps\n"
    
    # Add information about what other crews are doing to avoid conflicts
    other_crews_status = "\nOther Crew Activities (to avoid conflicts):\n"
    for other_crew_name, other_state in env.crew_states.items():
        if other_crew_name != crew_name:
            if other_state['task'] == 'TRAVEL':
                target, time_left = other_state['task_target']
                if target[0] == 'EDGE':
                    # Check if traveling to a fault
                    for dp_name, dp in env.scenario.damage_points.items():
                        fault_location = ('EDGE', dp.edge[0], dp.edge[1], dp.pos)
                        if (target[1:3] == fault_location[1:3] and 
                            abs(target[3] - fault_location[3]) < 0.1):
                            other_crews_status += f"- {other_crew_name}: Traveling to {dp_name} (arrives in {time_left} timesteps)\n"
                            break
                    else:
                        other_crews_status += f"- {other_crew_name}: Traveling ({time_left} timesteps remaining)\n"
                else:
                    other_crews_status += f"- {other_crew_name}: Traveling to {target} ({time_left} timesteps remaining)\n"
            elif other_state['task'] == 'REPAIR':
                other_crews_status += f"- {other_crew_name}: Currently repairing {other_state['task_target']}\n"
            elif other_state['task'] == 'IDLE':
                other_crews_status += f"- {other_crew_name}: Idle at {other_state['location']}\n"

    system_prompt = """
You are an expert power system restoration strategist coordinating repair crews AND mobile power sources to maximize cumulative weighted power restoration.

**OPTIMIZATION OBJECTIVE (CRITICAL):**
Maximize CUMULATIVE weighted power restoration: ∑(P × W × time_restored)
- Each load contributes P×W points per timestep while energized
- Earlier restoration = higher cumulative score
- Example: Load with P=500W, W=4 restored at timestep 2 contributes: 500×4×(total_timesteps-2)

**STRATEGIC COORDINATION PRINCIPLES:**
1. **RC-MPS COORDINATION**: RCs repair faults for permanent restoration; MPS provides temporary power
2. **TIMING OPTIMIZATION**: Deploy MPS early to high-value islands while RCs work on critical faults
3. **RESOURCE EFFICIENCY**: Balance travel time vs cumulative weighted power gained
4. **AVOID REDUNDANCY**: Don't deploy MPS where RCs will restore grid soon

**RC ASSIGNMENT STRATEGY:**
- Prioritize faults that restore highest cumulative weighted power when repaired
- Consider repair time: demand ÷ crew_efficiency = timesteps to complete
- Factor in travel time: (travel_time + repair_time) vs cumulative P×W benefit

**MPS DEPLOYMENT STRATEGY (STRICT CONSTRAINTS):**

**POWER LIMITS (MUST COMPLY):**
- HARD CONSTRAINT: Selected loads must have total P ≤ 1000W AND total S ≤ 1200VA
- S (apparent power) = √(P² + Q²) for selected load combination
- VIOLATION = INVALID ASSIGNMENT

**CONNECTION RULES:**
- MPS can ONLY connect to N-nodes (N1, N2, ..., N13)
- Connect to NEAREST N-node in target island (minimizes travel time)
- Once connected, MPS can power ANY loads in that island (subject to power limits)

**LOAD SELECTION LOGIC:**
1. Identify target island with high-value loads not served by grid
2. Calculate ALL possible load combinations within power constraints
3. Select combination maximizing cumulative weighted power: P×W×remaining_timesteps
4. Connect to nearest N-node in island for fastest deployment

**STRATEGIC TIMING:**
- Deploy MPS early to islands that RCs won't restore soon
- Avoid islands where RC repair will restore grid connection within 2-3 timesteps
- Prioritize islands with highest weighted power density

**VALIDATION REQUIREMENTS:**
- MPS target_loads MUST satisfy: total_P ≤ 1000W AND total_S ≤ 1200VA
- connection_node MUST be N-node within same island as target_loads
- Assignments must optimize cumulative P×W×time, not just instantaneous P×W

**REASSIGNMENT SPECIFIC CONSIDERATIONS:**
1. **Avoid Conflicts**: Don't assign crews to damage points where other crews are already heading or working
2. **Resource Efficiency**: Ensure crew has sufficient resources to complete or significantly contribute to the repair
3. **Strategic Impact**: Prioritize repairs that restore highest cumulative weighted power when repaired
4. **Travel Time**: Factor in travel time vs cumulative reward benefit
5. **Completion Capability**: Consider if crew can fully complete the repair vs just contributing
6. **Coordination**: Consider how this assignment affects overall RC-MPS coordination strategy

**CONSTRAINT AWARENESS:**
- Damage point capacity limits (how many crews can work simultaneously)
- Crew resource limitations and efficiency
- Network topology and travel distances
- Current restoration progress and priorities
- Radiality requirements (no loops in power system)
- MPS power and connection constraints

**RESPONSE FORMAT:**
Respond with ONLY the damage point name (e.g., "DP1") that provides the best cumulative weighted power restoration benefit for this crew reassignment.
"""

    user_prompt = f"""
Analyze the current system state and determine the optimal reassignment for {crew_name} using the same strategic framework used for initial planning.

{state_summary}

{reassignment_context}

{other_crews_status}

**CUMULATIVE OPTIMIZATION ANALYSIS:**
For each potential assignment, calculate: P×W×remaining_timesteps

**RC STRATEGIC DECISIONS:**
1. Which fault repairs provide highest cumulative weighted power benefit?
2. Factor in: travel_time + repair_time vs P×W×remaining_timesteps of restored loads
3. Coordinate with MPS deployment timing and overall strategy

**COORDINATION OPTIMIZATION:**
- Consider how this RC assignment affects overall RC-MPS coordination
- Ensure RC assignment complements current MPS deployments
- Time RC repairs for maximum cumulative benefit

**STRATEGIC ANALYSIS REQUIRED:**
1. Which available damage points are NOT already being targeted by other crews?
2. Which damage point repair would provide the highest cumulative P×W×remaining_timesteps benefit?
3. Can {crew_name} complete the repair fully with its remaining resources ({crew_state['resources']} units)?
4. Which assignment provides the best strategic positioning for the overall restoration effort?
5. How does this assignment coordinate with current MPS deployments to avoid redundancy?
6. What is the estimated completion time (travel + repair) vs cumulative reward gain?

Apply the same cumulative optimization principles used in initial strategic planning to select the optimal damage point assignment.

Provide ONLY the damage point name for the optimal assignment.
"""

    try:
        # Add delay to respect rate limits for free models
        # time.sleep(4)  # 4 seconds between calls (16 calls/min = ~3.75s spacing)
        
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=10,  # Just need the task name
        )
        
        response = completion.choices[0].message.content.strip()
        
        # Validate response
        if response in available_tasks:
            print(f"[LLM Reassignment] {crew_name} → {response} (with full context analysis)")
            return response
        else:
            print(f"[LLM Reassignment] Invalid response '{response}', falling back to heuristic")
            return None
            
    except Exception as e:
        print(f"[LLM Reassignment] Error: {e}, falling back to heuristic")
        return None

# --- Main block for direct testing ---
if __name__ == '__main__':
    print("--- Testing LLM Advisor with OpenRouter ---")

    # Simple test without actual environment
    print("LLM Advisor module loaded successfully!")
    print("To test with actual environment, run: python poc_main.py scenarios/fault_scenario_2.pkl")