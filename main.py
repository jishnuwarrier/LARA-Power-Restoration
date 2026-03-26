#poc_main.py

import time
import math
import numpy as np
import json
import csv
import os
import re
import requests
from datetime import datetime
from dsr_engine.environment import DSREnvironment
from agents.llm_advisor import get_llm_plan, get_llm_reassignment
import copy

model_list = {
    "deepseek": "deepseek/deepseek-r1-0528:free",
    "llama": "meta-llama/llama-3.3-70b-instruct",
    "gemini": "google/gemini-2.5-pro",
    "o3": "openai/o3",
    "claude": "anthropic/claude-3.7-sonnet:thinking"
}

# Default model - can be overridden via command line
llm_model_name = model_list["llama"]

def get_state_dict(env: DSREnvironment) -> dict:
    """Convert environment state to dictionary format."""
    state = {
        "timestep": env.timestep,
        "crews": {},
        "damages": {},
        "switches": {}
    }
    
    for name, crew_state in env.crew_states.items():
        state["crews"][name] = {
            'location': crew_state['location'],
            'resources': crew_state['resources'],
            'task': crew_state['task'],
            'task_target': crew_state['task_target']
        }
    
    for name, work in env.damage_work_left.items():
        state["damages"][name] = {"work_left": work}
    
    for name, is_closed in env.switch_states.items():
        state["switches"][name] = {"is_closed": is_closed}
    
    return state

def auto_correct_mps_loads(env: DSREnvironment, mps_name: str, target_loads: list, mps_obj) -> list:
    """
    Automatically drop lowest P×W loads until MPS constraints are satisfied.
    
    Args:
        env: DSR environment
        mps_name: Name of the MPS
        target_loads: List of load node names
        mps_obj: MPS object with power limits

    Returns:
        list: Corrected load list that satisfies all MPS constraints
    """
    if not target_loads:
        return []

    # Create list of (load_name, P, Q, P*W) tuples
    load_data = []
    for load_name in target_loads:
        if load_name in env.scenario.loads:
            load = env.scenario.loads[load_name]
            load_data.append((load_name, load.P, load.Q, load.P * load.W))

    # Sort by P×W value (ascending) so we drop lowest value loads first
    load_data.sort(key=lambda x: x[3])

    print(f"[AUTO-CORRECT] {mps_name} constraint violation - attempting to fix by dropping lowest P×W loads")

    # Try removing loads one by one until constraints are satisfied
    corrected_loads = [load[0] for load in load_data]  # Start with all loads

    while corrected_loads:
        # Calculate current totals
        total_P = sum(env.scenario.loads[load].P for load in corrected_loads if load in env.scenario.loads)
        total_Q = sum(env.scenario.loads[load].Q for load in corrected_loads if load in env.scenario.loads)
        total_S = math.sqrt(total_P**2 + total_Q**2)

        # Check all constraints
        p_ok = total_P <= mps_obj.Pmax
        s_ok = total_S <= mps_obj.Smax
        max_Q_capability = math.sqrt(mps_obj.Smax**2 - total_P**2) if total_P <= mps_obj.Smax else 0
        q_ok = abs(total_Q) <= max_Q_capability

        if p_ok and s_ok and q_ok:
            print(f"[AUTO-CORRECT] {mps_name} corrected: {len(corrected_loads)}/{len(target_loads)} loads kept")
            print(f"[AUTO-CORRECT] Final: P={total_P:.1f}W/{mps_obj.Pmax}W, S={total_S:.1f}VA/{mps_obj.Smax}VA, |Q|={abs(total_Q):.1f}VAR/{max_Q_capability:.1f}VAR")
            return corrected_loads

        # Drop the lowest P×W load (first in sorted list)
        if corrected_loads:
            dropped_load_idx = next(i for i, load_tuple in enumerate(load_data) if load_tuple[0] in corrected_loads)
            dropped_load = load_data[dropped_load_idx][0]
            dropped_pw = load_data[dropped_load_idx][3]
            corrected_loads.remove(dropped_load)
            print(f"[AUTO-CORRECT] Dropped {dropped_load} (P×W={dropped_pw:.1f}), {len(corrected_loads)} loads remaining")

    print(f"[AUTO-CORRECT] {mps_name} WARNING: All loads dropped - constraints too restrictive")
    return []

def validate_llm_plan(env: DSREnvironment, plan: dict) -> dict:
    """
    Validate the LLM-suggested plan for MPS power constraints and radiality.
    
    Returns:
        dict: Validation results with 'valid' boolean and detailed issues
    """
    validation_result = {
        'valid': True,
        'issues': [],
        'warnings': [],
        'corrected_plan': plan.copy()
    }
    
    # 1. VALIDATE MPS ASSIGNMENTS
    mps_plan = plan.get('mps_assignments', {})
    
    for mps_name, assignment in mps_plan.items():
        if mps_name not in env.scenario.mps:
            validation_result['issues'].append(f"Unknown MPS: {mps_name}")
            validation_result['valid'] = False
            continue
            
        mps_obj = env.scenario.mps[mps_name]
        
        # Extract connection node and target loads
        if isinstance(assignment, dict):
            connection_node = assignment.get('connection_node')
            target_loads = assignment.get('target_loads', [])
        else:
            # Handle simple node assignment format
            connection_node = assignment
            target_loads = []
            validation_result['warnings'].append(f"{mps_name}: No target_loads specified, will serve all reachable loads")
        
        # Validate connection node format
        if not (connection_node and connection_node.startswith('N') and connection_node[1:].isdigit()):
            validation_result['issues'].append(f"{mps_name}: Invalid connection_node '{connection_node}' - must be N-node (e.g., N5)")
            validation_result['valid'] = False
            continue
        
        # Calculate actual loads that would be served
        if target_loads:
            # Validate specified loads exist
            invalid_loads = [load for load in target_loads if load not in env.scenario.loads]
            if invalid_loads:
                validation_result['issues'].append(f"{mps_name}: Invalid target_loads {invalid_loads}")
                validation_result['valid'] = False
                continue
            
            # Check power constraints for specified loads
            total_P = sum(env.scenario.loads[load].P for load in target_loads if load in env.scenario.loads)
            total_Q = sum(env.scenario.loads[load].Q for load in target_loads if load in env.scenario.loads)
            total_S = math.sqrt(total_P**2 + total_Q**2)
        else:
            # Calculate loads that would actually be served by connecting at this node
            # This is complex as it depends on current network topology, so we'll use environment's validation
            power_check = env._validate_mps_power_constraints(mps_name, connection_node)
            total_P = power_check.get('total_P', 0)
            total_Q = power_check.get('total_Q', 0) 
            total_S = power_check.get('total_S', 0)
        
        # Check MPS power limits and auto-correct if needed
        max_Q_capability = math.sqrt(mps_obj.Smax**2 - total_P**2) if total_P <= mps_obj.Smax else 0

        # Check if any constraints are violated
        p_violation = total_P > mps_obj.Pmax
        s_violation = total_S > mps_obj.Smax
        q_violation = abs(total_Q) > max_Q_capability

        if (p_violation or s_violation or q_violation) and target_loads:
            # Log the original violations
            original_issues = []
            if p_violation:
                original_issues.append(f"{mps_name}: P={total_P:.1f}W > Pmax={mps_obj.Pmax}W")
            if s_violation:
                original_issues.append(f"{mps_name}: S={total_S:.1f}VA > Smax={mps_obj.Smax}VA")
            if q_violation:
                original_issues.append(f"{mps_name}: |Q|={abs(total_Q):.1f}VAR > max_Q_capability={max_Q_capability:.1f}VAR")

            print(f"[WARNING] MPS constraint violations detected:")
            for issue in original_issues:
                print(f"   • {issue}")

            # Attempt auto-correction
            corrected_loads = auto_correct_mps_loads(env, mps_name, target_loads, mps_obj)

            if corrected_loads:
                # Update the plan with corrected loads
                validation_result['corrected_plan']['mps_assignments'][mps_name]['target_loads'] = corrected_loads
                validation_result['warnings'].append(f"{mps_name}: Auto-corrected loads from {len(target_loads)} to {len(corrected_loads)}")
                print(f"[OK] {mps_name}: Auto-correction successful!")
            else:
                # Auto-correction failed, mark as invalid
                validation_result['issues'].extend(original_issues)
                validation_result['issues'].append(f"{mps_name}: Auto-correction failed - no feasible load combination")
                validation_result['valid'] = False
    
    # 2. VALIDATE SWITCH ACTIONS FOR RADIALITY
    switch_plan = plan.get('switch_actions', [])
    
    if switch_plan:
        # Save current switch states
        original_switch_states = env.switch_states.copy()
        
        # Apply proposed switch changes
        for switch_name in switch_plan:
            if switch_name not in env.switch_states:
                validation_result['issues'].append(f"Unknown switch: {switch_name}")
                validation_result['valid'] = False
                continue
            
            # Toggle the switch (simulate the proposed action)
            env.switch_states[switch_name] = not env.switch_states[switch_name]
        
        # Check if resulting configuration maintains radiality
        if not env._is_radial():
            validation_result['issues'].append(f"Switch actions {switch_plan} would create loops in the network")
            validation_result['valid'] = False
        
        # Restore original switch states
        env.switch_states = original_switch_states
    
    # 3. VALIDATE CREW ASSIGNMENTS
    crew_plan = plan.get('crew_assignments', {})
    
    for crew_name, target_dp in crew_plan.items():
        if crew_name not in env.scenario.crews:
            validation_result['issues'].append(f"Unknown crew: {crew_name}")
            validation_result['valid'] = False
            continue
            
        if target_dp not in env.scenario.damage_points:
            validation_result['issues'].append(f"Unknown damage point: {target_dp}")
            validation_result['valid'] = False
            continue
        
        # Check if damage point still needs repair
        if env.damage_work_left.get(target_dp, 0) <= 0:
            validation_result['warnings'].append(f"{crew_name} assigned to {target_dp} which is already repaired")
    
    return validation_result

def get_corrected_plan_from_llm(env: DSREnvironment, original_plan: dict, validation_errors: list,
                               model_name: str, max_attempts: int = 2, prompt_path: str = None) -> dict:
    """
    Send validation errors back to LLM to get a corrected plan.
    
    Args:
        env: DSR environment
        original_plan: The plan that failed validation
        validation_errors: List of validation error messages
        model_name: LLM model to use
        max_attempts: Maximum correction attempts
        
    Returns:
        dict: Corrected plan from LLM
    """
    from agents.llm_advisor import get_llm_plan
    
    print(f"\n Plan validation failed. Requesting corrected plan from LLM...")

    # Create error feedback for LLM
    error_feedback = "\n".join([f"- {error}" for error in validation_errors])
    
    # Temporarily modify the LLM context to include error feedback
    # We'll do this by creating a special "correction" request
    correction_prompt = f"""
PLAN VALIDATION FAILED - CORRECTIONS NEEDED:

Your previous plan had the following validation errors:
{error_feedback}

ORIGINAL PLAN:
{json.dumps(original_plan, indent=2)}

Please provide a CORRECTED plan that addresses ALL validation errors above.

CRITICAL REQUIREMENTS:
1. MPS assignments must respect power limits: P ≤ Pmax, S ≤ Smax, |Q| within reactive capability
2. Switch actions must NOT create loops (maintain radiality)
3. All crew/MPS/switch names must exist in the system
4. Target loads must be valid node names

Respond with ONLY a valid JSON object with the corrected plan.
"""
    
    try:
        # Call LLM with correction context
        corrected_plan_array = get_llm_plan(env, model_name=model_name, correction_context=correction_prompt, prompt_path=prompt_path)
        if corrected_plan_array and len(corrected_plan_array) > 0:
            corrected_plan = corrected_plan_array[0]  # Extract the first plan from the array
            print(f"[OK] Received corrected plan from LLM")
            return corrected_plan
        else:
            print(f"[ERROR] No valid corrected plan received from LLM")
            return None
        
    except Exception as e:
        print(f"[ERROR] Failed to get corrected plan from LLM: {e}")
        return original_plan

def backup_environment_state(env: DSREnvironment) -> dict:
    """Create a complete backup of environment state for restoration."""
    return {
        'timestep': env.timestep,
        'crew_states': copy.deepcopy(env.crew_states),
        'agent_states': copy.deepcopy(env.agent_states),
        'damage_work_left': env.damage_work_left.copy(),
        'switch_states': env.switch_states.copy(),
        'cumulative_reward': env.cumulative_reward,
        'current_power_graph': env.power_graph.copy(),
        '_action_map': env._action_map.copy() if hasattr(env, '_action_map') else {},
    }

def restore_environment_state(env: DSREnvironment, state_backup: dict):
    """Restore environment to a previously backed up state."""
    env.timestep = state_backup['timestep']
    env.crew_states = state_backup['crew_states']
    env.agent_states = state_backup['agent_states']
    env.damage_work_left = state_backup['damage_work_left']
    env.switch_states = state_backup['switch_states']
    env.cumulative_reward = state_backup['cumulative_reward']
    env.power_graph = state_backup['current_power_graph']
    if '_action_map' in state_backup:
        env._action_map = state_backup['_action_map']

def evaluate_plan_reward(env: DSREnvironment, plan: dict, max_simulation_steps: int = 5) -> float:
    """
    Simulate a plan for a few timesteps to get actual reward.
    
    Args:
        env: DSR environment 
        plan: Plan to evaluate
        max_simulation_steps: Number of timesteps to simulate
        
    Returns:
        float: Actual simulated reward from the plan
    """
    print(f"[Plan Evaluation] Starting simulation for {max_simulation_steps} steps...")
    
    # Backup the current environment state
    original_state = backup_environment_state(env)
    
    total_reward = 0.0
    
    try:
        # Get no-op action ID
        no_op_action = max(env._action_map.keys())
        
        # Run simulation for specified steps
        for step in range(max_simulation_steps):
            print(f"[Plan Evaluation] Simulation step {step + 1}/{max_simulation_steps}")
            
            # Execute plan for this timestep (skip reassignment during evaluation)
            actions_for_this_step = hybrid_plan_execution_for_evaluation(env, plan)
            
            # If no commands needed, send NO-OP
            if not actions_for_this_step:
                actions_for_this_step.append(no_op_action)
            
            # Execute actions and get reward
            try:
                _, reward, terminated, truncated, _ = env.step(actions_for_this_step)
                total_reward += reward
                print(f"[Plan Evaluation] Step {step + 1} reward: {reward:.2f}, cumulative: {total_reward:.2f}")
                
                # Stop if environment terminates
                if terminated or truncated:
                    print(f"[Plan Evaluation] Environment terminated/truncated at step {step + 1}")
                    break
                    
            except Exception as e:
                print(f"[Plan Evaluation] Error during simulation step {step + 1}: {e}")
                # Don't break, try to continue simulation
                
    except Exception as e:
        print(f"[Plan Evaluation] Error during plan simulation: {e}")
        total_reward = 0.0
    
    finally:
        # Always restore the original environment state
        try:
            restore_environment_state(env, original_state)
            print(f"[Plan Evaluation] Environment state restored. Final reward: {total_reward:.2f}")
        except Exception as restore_error:
            print(f"[Plan Evaluation] ERROR restoring environment state: {restore_error}")
    
    return total_reward

def select_best_plan_from_multiple(env: DSREnvironment, plans: list, model_name: str) -> dict:
    """
    Evaluate multiple plans and select the one with highest estimated reward.
    
    Args:
        env: DSR environment
        plans: List of plans to evaluate
        model_name: LLM model name for logging
        
    Returns:
        dict: Best plan selected
    """
    if not plans:
        print("[Plan Selection] No plans provided, using fallback")
        return {
            'crew_assignments': {'R1': 'DP2', 'R2': 'DP1'},
            'mps_assignments': {'MPS1': {'connection_node': 'N5', 'target_loads': []}},
            'switch_actions': []
        }
    
    if len(plans) == 1:
        print("[Plan Selection] Only one plan provided, using it directly")
        return plans[0]
    
    print(f"\n Evaluating {len(plans)} plans using simulator...")
    
    # Evaluate each plan
    plan_rewards = []
    
    for i, plan in enumerate(plans):
        print(f"\n Evaluating Plan {i+1}:")
        print(f"   Crews: {plan.get('crew_assignments', {})}")
        print(f"   MPS: {plan.get('mps_assignments', {})}")
        print(f"   Switches: {plan.get('switch_actions', [])}")
        
        # First validate the plan
        validation = validate_llm_plan(env, plan)
        if not validation['valid']:
            print(f"   [ERROR] Plan {i+1} failed validation: {validation['issues']}")
            plan_rewards.append((i, plan, -1000.0))  # Penalty for invalid plans
            continue
        elif validation['warnings']:
            print(f"   [WARNING] Plan {i+1} has warnings: {validation['warnings']}")

        # Use corrected plan if auto-corrections were made
        final_plan = validation['corrected_plan']

        # Simulate and evaluate
        estimated_reward = evaluate_plan_reward(env, final_plan, max_simulation_steps=5)
        plan_rewards.append((i, final_plan, estimated_reward))
        
        print(f"   [OK] Plan {i+1} estimated reward: {estimated_reward:.2f}")
    
    # Select best plan
    best_plan_info = max(plan_rewards, key=lambda x: x[2])
    best_index, best_plan, best_reward = best_plan_info
    
    print(f"\n Selected Plan {best_index+1} with estimated reward: {best_reward:.2f}")
    print(f"   Crews: {best_plan.get('crew_assignments', {})}")
    print(f"   MPS: {best_plan.get('mps_assignments', {})}")
    print(f"   Switches: {best_plan.get('switch_actions', [])}")
    
    # Log the plan selection details
    env.log_llm_plan(best_plan, f"Selected_Plan_{best_index+1}_Reward_{best_reward:.2f}")
    
    return best_plan

def get_validated_llm_plan(env: DSREnvironment, model_name: str, max_attempts: int = 3, prompt_path: str = None, auto_switches: bool = False) -> dict:
    """
    Get LLM plan and validate it (deterministic - uses first plan from LLM).

    Args:
        env: DSR environment
        model_name: LLM model to use
        max_attempts: Maximum attempts to get valid plans
        auto_switches: If True, remove switch actions from plan (auto-optimization will handle switches)

    Returns:
        dict: Validated LLM plan (first plan from array)
    """
    from agents.llm_advisor import get_llm_plan

    print(f"\n Getting LLM plan (deterministic mode - first plan only)...")

    try:
        # Get multiple plans from LLM (k=3)
        plans_array = get_llm_plan(env, model_name=model_name, prompt_path=prompt_path)

        # Check if we got an array of plans or fallback to single plan
        if isinstance(plans_array, list) and len(plans_array) > 0:
            print(f" Received {len(plans_array)} plans from LLM")

            # DETERMINISTIC: Always use the first plan (no simulation-based selection)
            first_plan = plans_array[0]

            # If auto-switches enabled, remove LLM switch actions (auto-optimization will handle)
            if auto_switches:
                first_plan['switch_actions'] = []

            # Log the first plan
            env.log_llm_plan(first_plan, "Selected_Plan_1_Deterministic")
            print(f"[OK] Using Plan 1 (deterministic): crews={first_plan.get('crew_assignments', {})}")
            print(f"                                  mps={first_plan.get('mps_assignments', {})}")
            print(f"                                  switches={first_plan.get('switch_actions', [])}")

            # Validate the first plan
            validation = validate_llm_plan(env, first_plan)
            if validation['valid']:
                print(f"[OK] Plan validation passed!")
                if validation['warnings']:
                    print(f"[WARNING] Auto-corrections applied: {validation['warnings']}")
                return validation['corrected_plan']  # Return corrected plan
            else:
                print(f"[ERROR] Plan validation failed: {validation['issues']}")
                env.log_llm_failure(f"Plan validation failed: {'; '.join(validation['issues'][:2])}")
                # Fall through to fallback plan

        elif isinstance(plans_array, dict):
            # Fallback: LLM returned single plan in old format
            print(" Received single plan (old format), using it directly")

            # If auto-switches enabled, remove LLM switch actions
            if auto_switches:
                plans_array['switch_actions'] = []

            # Validate the single plan
            validation = validate_llm_plan(env, plans_array)
            if validation['valid']:
                print(f"[OK] Single plan validation passed!")
                if validation['warnings']:
                    print(f"[WARNING] Auto-corrections applied: {validation['warnings']}")
                return validation['corrected_plan']  # Return corrected plan
            else:
                print(f"[ERROR] Single plan validation failed: {validation['issues']}")
                env.log_llm_failure(f"Single plan validation failed: {'; '.join(validation['issues'][:2])}")
        else:
            print("[ERROR] LLM returned invalid format")
            env.log_llm_failure("LLM returned invalid format")

    except Exception as e:
        print(f"[ERROR] Error getting LLM plans: {e}")
        env.log_llm_failure(f"Exception getting plans: {str(e)[:50]}")

    # Fallback plan if all attempts failed
    print(f" Using fallback plan due to LLM failures")
    env.log_llm_failure("Fallback: LLM planning failed, using fallback plan")
    fallback_plan = {
        'crew_assignments': {'R1': 'DP2', 'R2': 'DP1'},
        'mps_assignments': {'MPS1': {'connection_node': 'N5', 'target_loads': []}},
        'switch_actions': []
    }
    return fallback_plan

def find_action_id(env: DSREnvironment, crew_name: str, task_type: str, task_target: str) -> int:
    """Find the action ID for a specific crew task."""
    for id, details in env._action_map.items():
        if (details.get('agent') == crew_name and 
            details.get('type') == task_type and 
            details.get('target') == task_target):
            return id
    return -1

def log_performance_metrics(model_name: str, testcase_number: int, initial_response_time: float, 
                           timesteps_to_completion: int, total_reward: float, completed: bool):
    """Log performance metrics to CSV file for tracking LLM performance across runs."""
    
    # Create metrics directory if it doesn't exist
    os.makedirs('metrics', exist_ok=True)
    
    # Prepare performance data
    performance_data = {
        'timestamp': datetime.now().isoformat(),
        'model_name': model_name,
        'testcase_number': testcase_number,
        'initial_response_time_seconds': round(initial_response_time, 3),
        'timesteps_to_completion': timesteps_to_completion,
        'total_reward': round(total_reward, 2),
        'completed_successfully': completed
    }
    
    # CSV file path
    csv_file = 'metrics/llm_performance_log.csv'
    
    # Write to CSV (create header if file doesn't exist)
    file_exists = os.path.isfile(csv_file)
    
    with open(csv_file, 'a', newline='') as csvfile:
        fieldnames = ['timestamp', 'model_name', 'testcase_number', 'initial_response_time_seconds', 
                     'timesteps_to_completion', 'total_reward', 'completed_successfully']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(performance_data)
    
    # JSON logging removed - only using CSV and environment logs
    
    print(f"\n Performance metrics logged:")
    print(f"   Model: {model_name}")
    print(f"   Testcase: {testcase_number}")
    print(f"   Initial Response Time: {initial_response_time:.3f}s")
    print(f"   Timesteps to Complete: {timesteps_to_completion}")
    print(f"   Total Reward: {total_reward:.2f}")
    print(f"   Success: {completed}")
    print(f"   CSV: {csv_file}")

def debug_edge_distances(env):
    """Debug function to print edge distances and damage point locations"""
    print("\n=== EDGE DISTANCE DEBUG ===")
    
    # Print all power edges
    for edge in env.scenario.power_edges:
        print(f"Edge {edge[0]} <-> {edge[1]}: distance = {edge[2]}")
    
    # Print damage point locations
    for dp_name, dp in env.scenario.damage_points.items():
        print(f"{dp_name}: edge {dp.edge}, position {dp.pos}")
        
        # Calculate actual distances
        edge_data = env.power_graph.get_edge_data(dp.edge[0], dp.edge[1])
        if edge_data is None:
            edge_data = env.power_graph.get_edge_data(dp.edge[1], dp.edge[0])
            print(f"  -> Found edge in reverse direction")
        
        if edge_data:
            total_dist = edge_data['distance']
            dist_from_first = dp.pos
            dist_from_second = total_dist - dp.pos
            print(f"  -> Total edge distance: {total_dist}")
            print(f"  -> Distance from {dp.edge[0]}: {dist_from_first}")
            print(f"  -> Distance from {dp.edge[1]}: {dist_from_second}")
    
    # Calculate direct distance between DP1 and DP2
    dp1 = env.scenario.damage_points['DP1']
    dp2 = env.scenario.damage_points['DP2']
    print(f"\nDirect distance calculation DP2 -> DP1:")
    print(f"DP2 at {dp2.edge}, pos {dp2.pos}")
    print(f"DP1 at {dp1.edge}, pos {dp1.pos}")
    
    # If both are on edges connected to N2, calculate via N2
    if 'N2' in dp1.edge and 'N2' in dp2.edge:
        # Distance from DP2 to N2
        dp2_edge_data = env.power_graph.get_edge_data(dp2.edge[0], dp2.edge[1])
        if dp2_edge_data is None:
            dp2_edge_data = env.power_graph.get_edge_data(dp2.edge[1], dp2.edge[0])
        
        # Find which end is N2 for DP2
        if dp2.edge[0] == 'N2':
            dist_dp2_to_n2 = dp2.pos
        else:
            dist_dp2_to_n2 = dp2_edge_data['distance'] - dp2.pos
            
        # Distance from N2 to DP1
        dp1_edge_data = env.power_graph.get_edge_data(dp1.edge[0], dp1.edge[1])
        if dp1_edge_data is None:
            dp1_edge_data = env.power_graph.get_edge_data(dp1.edge[1], dp1.edge[0])
        
        if dp1.edge[0] == 'N2':
            dist_n2_to_dp1 = dp1.pos
        else:
            dist_n2_to_dp1 = dp1_edge_data['distance'] - dp1.pos
        
        total_distance = dist_dp2_to_n2 + dist_n2_to_dp1
        print(f"Total distance DP2 -> N2 -> DP1: {dist_dp2_to_n2} + {dist_n2_to_dp1} = {total_distance}")
        
        # Expected travel time
        crew_speed = env.scenario.crews['R1'].speed
        expected_time = math.ceil(total_distance / crew_speed)
        print(f"Expected travel time at speed {crew_speed}: {expected_time} timesteps")

def hybrid_plan_execution_for_evaluation(env, plan):
    """
    Simplified plan execution for evaluation - no reassignment logic, just execute the initial plan.
    """
    actions_for_this_step = []
    
    # Extract plans
    crew_plan = plan.get('crew_assignments', {})
    mps_plan = plan.get('mps_assignments', {})
    switch_plan = plan.get('switch_actions', [])
    
    # Handle crew assignments (no reassignment during evaluation)
    unrepaired_dps = [dp_name for dp_name, work in env.damage_work_left.items() if work > 0]
    
    for crew_name, state in env.crew_states.items():
        if state['task'] == 'IDLE' and state['resources'] > 0:
            target_dp = None
            
            # Only try original assignment, no LLM reassignment
            if crew_name in crew_plan and env.damage_work_left.get(crew_plan[crew_name], 0) > 0:
                target_dp = crew_plan[crew_name]
            elif unrepaired_dps:
                # Simple heuristic fallback for evaluation
                target_dp = unrepaired_dps[0]  # Just pick first available
            
            # Execute assignment
            if target_dp:
                action_id = find_action_id(env, crew_name, 'REPAIR', target_dp)
                if action_id != -1:
                    actions_for_this_step.append(action_id)
                    if target_dp in unrepaired_dps:
                        unrepaired_dps.remove(target_dp)
    
    # Handle MPS assignments (same as original)
    for mps_name, assignment in mps_plan.items():
        if mps_name in env.agent_states:
            mps_state = env.agent_states[mps_name]
            if mps_state['task'] == 'IDLE':
                
                # Extract connection node and target loads
                if isinstance(assignment, dict):
                    target_node = assignment.get('connection_node')
                    target_loads = assignment.get('target_loads', [])
                else:
                    # Fallback for old format
                    target_node = assignment
                    target_loads = []
                
                current_location = mps_state['location']
                
                # If at target node, try to connect
                if current_location[0] == 'NODE' and current_location[1] == target_node:
                    action_id = find_action_id(env, mps_name, 'CONNECT', target_node)
                    if action_id != -1:
                        actions_for_this_step.append(action_id)
                
                # If not at target, move there
                else:
                    action_id = find_action_id(env, mps_name, 'MOVE', target_node)
                    if action_id != -1:
                        actions_for_this_step.append(action_id)
    
    # Handle switch operations (same as original)
    for switch_name in switch_plan:
        action_id = find_action_id(env, 'system', 'TOGGLE_SWITCH', switch_name)
        if action_id != -1:
            actions_for_this_step.append(action_id)
    
    return actions_for_this_step

def hybrid_plan_execution(env, plan, model_name: str = "meta-llama/llama-3-70b-instruct", auto_switches: bool = False):
    """
    Enhanced orchestration to handle crews, MPS, AND switches

    Args:
        env: DSR environment
        plan: LLM plan with crew/MPS/switch assignments
        model_name: LLM model name for reassignment
        auto_switches: If True, skip manual switch operations (auto-optimizer handles switches)
    """
    actions_for_this_step = []
    print("Plan Execution:")

    # Extract plans
    crew_plan = plan.get('crew_assignments', {})
    mps_plan = plan.get('mps_assignments', {})
    switch_plan = plan.get('switch_actions', []) if not auto_switches else []
    
    # Handle crew assignments (RESTORE MISSING LOGIC)
    unrepaired_dps = [dp_name for dp_name, work in env.damage_work_left.items() if work > 0]
    print(f"  - DEBUG: Unrepaired DPs: {[(dp, env.damage_work_left[dp]) for dp in unrepaired_dps]}")
    
    for crew_name in env.scenario.crews.keys():
        state = env.agent_states[crew_name]  # Use agent_states instead of crew_states
        print(f"  - DEBUG: {crew_name} status - task: {state['task']}, resources: {state['resources']}")
        if state['task'] == 'IDLE' and state['resources'] > 0:
            target_dp = None
            
            # Step 1: Try original assignment first
            if crew_name in crew_plan and env.damage_work_left.get(crew_plan[crew_name], 0) > 0:
                target_dp = crew_plan[crew_name]
                print(f"  - {crew_name} continuing with original target {target_dp}")
            
            # Step 2: Original target done - ask LLM for reassignment!
            elif unrepaired_dps:
                print(f"  - {crew_name} needs reassignment (original task complete)")
                
                # Ask LLM for the best reassignment
                llm_choice = get_llm_reassignment(env, crew_name, unrepaired_dps, model_name)
                
                if llm_choice:
                    target_dp = llm_choice
                    print(f"  - LLM assigned {crew_name} → {target_dp}")
                else:
                    # Fallback to heuristic if LLM fails
                    completable = [dp for dp in unrepaired_dps if env.damage_work_left[dp] <= state['resources']]
                    if completable:
                        target_dp = max(completable, key=lambda dp: env.damage_work_left[dp])
                        print(f"  - Heuristic fallback: {crew_name} → {target_dp}")
                    else:
                        target_dp = min(unrepaired_dps, key=lambda dp: env.damage_work_left[dp])
                        print(f"  - Heuristic fallback: {crew_name} → {target_dp} (partial)")
            
            # Execute assignment with debug info
            if target_dp:
                print(f"  - DEBUG: Looking for action ID for {crew_name} REPAIR {target_dp}")
                action_id = find_action_id(env, crew_name, 'REPAIR', target_dp)
                print(f"  - DEBUG: Found action ID: {action_id}")
                
                if action_id != -1:
                    actions_for_this_step.append(action_id)
                    print(f"  - DEBUG: Added action {action_id} to execution list")
                    # Only remove from unrepaired_dps if the crew can actually complete it
                    if target_dp in unrepaired_dps and state['resources'] >= env.damage_work_left[target_dp]:
                        unrepaired_dps.remove(target_dp)
                        print(f"  - DEBUG: Removed {target_dp} from unrepaired_dps (crew can complete it)")
                    else:
                        print(f"  - DEBUG: Keeping {target_dp} in unrepaired_dps (crew resources: {state['resources']}, work needed: {env.damage_work_left[target_dp]})")
                else:
                    print(f"  - ERROR: Could not find action ID for {crew_name} REPAIR {target_dp}")
            else:
                print(f"  - {crew_name} is IDLE but no targets available")
        elif state['task'] == 'IDLE' and state['resources'] <= 0:
            print(f"  - {crew_name} is IDLE but has no resources ({state['resources']}) - skipping")
    
    # Handle MPS assignments
    for mps_name, assignment in mps_plan.items():
        if mps_name in env.agent_states:
            mps_state = env.agent_states[mps_name]
            if mps_state['task'] == 'IDLE':
                
                # Extract connection node and target loads
                if isinstance(assignment, dict):
                    target_node = assignment.get('connection_node')
                    target_loads = assignment.get('target_loads', [])
                else:
                    # Fallback for old format
                    target_node = assignment
                    target_loads = []
                
                current_location = mps_state['location']
                
                # If at target node, try to connect
                if current_location[0] == 'NODE' and current_location[1] == target_node:
                    action_id = find_action_id(env, mps_name, 'CONNECT', target_node)
                    if action_id != -1:
                        actions_for_this_step.append(action_id)
                        print(f"  - {mps_name} connecting at {target_node} to serve loads: {target_loads}")
                
                # If not at target, move there
                else:
                    action_id = find_action_id(env, mps_name, 'MOVE', target_node)
                    if action_id != -1:
                        actions_for_this_step.append(action_id)
                        print(f"  - {mps_name} moving to {target_node} to serve loads: {target_loads}")
    
    # Handle switch operations (skip if auto_switches enabled)
    if not auto_switches:
        for switch_name in switch_plan:
            action_id = find_action_id(env, 'system', 'TOGGLE_SWITCH', switch_name)
            if action_id != -1:
                actions_for_this_step.append(action_id)
                print(f"  - Toggling switch {switch_name}")
            else:
                print(f"  - ERROR: Could not find action ID for TOGGLE_SWITCH {switch_name}")
    elif switch_plan:
        print(f"  - [AUTO-SWITCH MODE] Ignoring {len(switch_plan)} LLM switch actions - auto-optimizer controls switches")
    
    print(f"  - DEBUG: Total actions to execute: {actions_for_this_step}")
    return actions_for_this_step

def run_all_scenarios_integrated(max_timesteps: int = 20, auto_switches: bool = False, prompt_path: str = None) -> str:
    """
    Run model on all scenarios in the scenarios folder using the same logging system as run_poc.
    Returns path to results CSV file.
    """
    import pandas as pd

    print(" INTEGRATED ALL SCENARIOS ANALYSIS")
    print("Using main.py's organized logging system")
    print("=" * 60)

    # Find all scenario files
    scenarios_dir = "scenarios"
    ieee13_dir = os.path.join(scenarios_dir, "ieee13")
    scenario_files = []

    if not os.path.exists(scenarios_dir):
        print(f"[ERROR] Scenarios directory '{scenarios_dir}' not found!")
        return None

    # Get original fault scenario files (1-10)
    for i in range(1, 11):
        scenario_file = f"{scenarios_dir}/fault_scenario_{i}.pkl"
        if os.path.exists(scenario_file):
            scenario_files.append((scenario_file, i))
        else:
            print(f"[WARNING] Original scenario file not found: {scenario_file}")

    # Get IEEE13 fault scenario files (11+ only, avoid duplicates with main scenarios)
    if os.path.exists(ieee13_dir):
        import glob
        ieee13_files = glob.glob(f"{ieee13_dir}/fault_scenario_*.pkl")
        ieee13_count = 0
        for file_path in sorted(ieee13_files):
            # Extract scenario number from filename
            filename = os.path.basename(file_path)
            scenario_match = re.search(r'fault_scenario_(\d+)\.pkl', filename)
            if scenario_match:
                scenario_num = int(scenario_match.group(1))
                # Only include IEEE13 scenarios 11+ to avoid duplicates with main scenarios 1-10
                if scenario_num >= 11:
                    scenario_files.append((file_path, scenario_num))
                    ieee13_count += 1

        print(f" Found {ieee13_count} IEEE13 scenarios (11+) in {ieee13_dir}")
    else:
        print(f"[WARNING] IEEE13 directory not found: {ieee13_dir}")

    if not scenario_files:
        print("[ERROR] No valid scenario files found!")
        return None

    print(f" Found {len(scenario_files)} scenario files")
    print(f" Model: {llm_model_name}")
    print(f" Target timesteps: {max_timesteps}")
    print()

    # Run all scenarios
    results = []
    total_start_time = time.time()

    for scenario_file, scenario_num in scenario_files:
        print(f"\n{'='*60}")
        print(f" RUNNING SCENARIO {scenario_num}")
        print(f"File: {scenario_file}")
        print(f"Target timesteps: {max_timesteps}")
        print('='*60)

        result = {
            'scenario': scenario_num,
            'scenario_file': scenario_file,
            'success': False,
            'completion_timestep': None,
            'environment_reward': 0.0,
            'extended_total_reward': 0.0,
            'execution_time': 0.0,
            'error': None
        }

        start_execution_time = time.time()

        try:
            # Use the same run_poc function but capture completion info
            completion_info = run_poc_with_completion_tracking(scenario_file, scenario_num, max_timesteps, auto_switches, prompt_path)

            result.update({
                'success': True,
                'completion_timestep': completion_info.get('completion_timestep'),
                'environment_reward': completion_info.get('environment_reward', 0.0),
                'extended_total_reward': completion_info.get('extended_total_reward', 0.0),
                'timesteps_executed': completion_info.get('timesteps_executed', 0)
            })

            print(f"\n[OK] Scenario {scenario_num} Results:")
            print(f"   Completion: {'T' + str(completion_info.get('completion_timestep')) if completion_info.get('completion_timestep') else 'Not completed'}")
            print(f"   Environment reward: {completion_info.get('environment_reward', 0.0):.1f}")
            print(f"   Extended reward (T{max_timesteps}): {completion_info.get('extended_total_reward', 0.0):.1f}")

        except Exception as e:
            result['error'] = str(e)
            print(f"[ERROR] Scenario {scenario_num} failed: {e}")

        result['execution_time'] = time.time() - start_execution_time
        results.append(result)

        # Add delay between scenarios to respect rate limits
        time.sleep(2)

        # Brief summary after each scenario
        status = "[OK] SUCCESS" if result['success'] else "[ERROR] FAILED"
        reward = result['extended_total_reward']
        print(f"\n{status} Scenario {scenario_num}: Extended Reward = {reward:.1f}")

    total_execution_time = time.time() - total_start_time

    # Save results to CSV in the same metrics structure
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = "metrics/all_scenarios_summary"
    os.makedirs(results_dir, exist_ok=True)

    # Extract simplified model name for filename
    if 'deepseek' in llm_model_name:
        clean_model_name = 'deepseek-r1'
    elif 'llama' in llm_model_name:
        clean_model_name = 'llama-3.3-70b-instruct'
    else:
        clean_model_name = llm_model_name.replace('/', '_').replace(':', '_')

    csv_path = f"{results_dir}/{clean_model_name}_all_scenarios_summary_{timestamp}.csv"

    # Convert to DataFrame and save
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)

    # Print summary
    print(f"\n{'='*60}")
    print(" FINAL SUMMARY")
    print('='*60)
    print(f" Results saved to: {csv_path}")
    print(f"  Total execution time: {total_execution_time:.1f} seconds")

    successful_scenarios = df[df['success'] == True]
    completed_scenarios = df[df['completion_timestep'].notna()]
    total_scenarios = len(scenario_files)

    print(f"[OK] Successful runs: {len(successful_scenarios)}/{total_scenarios}")
    print(f" Completed scenarios: {len(completed_scenarios)}/{total_scenarios}")

    if len(successful_scenarios) > 0:
        rewards = successful_scenarios['extended_total_reward']
        print(f" Average extended reward: {rewards.mean():.1f}")
        print(f" Best scenario: {successful_scenarios.loc[rewards.idxmax(), 'scenario']} (Reward: {rewards.max():.1f})")
        print(f"[WARNING]  Worst scenario: {successful_scenarios.loc[rewards.idxmin(), 'scenario']} (Reward: {rewards.min():.1f})")
        print(f" Standard deviation: {rewards.std():.1f}")

        if len(completed_scenarios) > 0:
            avg_completion = completed_scenarios['completion_timestep'].mean()
            print(f"  Average completion timestep: {avg_completion:.1f}")

    print(f"\n CSV file created: {csv_path}")
    print(f"CSV columns: scenario, success, completion_timestep, environment_reward, extended_total_reward")

    return csv_path

def calculate_extended_reward(env: DSREnvironment, completion_timestep: int, final_env_reward: float, max_timesteps: int = 20) -> float:
    """
    Calculate extended reward until timestep 20
    If faults completed before timestep 20, add 10440 for each additional timestep
    """
    if completion_timestep is None:
        return final_env_reward

    if completion_timestep >= max_timesteps:
        return final_env_reward

    # Faults completed before max_timesteps, add bonus for remaining timesteps
    remaining_timesteps = max_timesteps - completion_timestep

    # Calculate actual total weighted power for this scenario (dynamic calculation)
    total_weighted_power = 0
    for node, load in env.scenario.loads.items():
        total_weighted_power += load.P * load.W

    bonus_reward = total_weighted_power * remaining_timesteps

    extended_reward = final_env_reward + bonus_reward

    print(f" Extended reward calculation:")
    print(f"   Completed at timestep: {completion_timestep}")
    print(f"   Environment reward: {final_env_reward:.1f}")
    print(f"   Remaining timesteps: {remaining_timesteps}")
    print(f"   Total weighted power (scenario-specific): {total_weighted_power:.1f}")
    print(f"   Bonus reward ({total_weighted_power:.1f} × {remaining_timesteps}): {bonus_reward:.1f}")
    print(f"   Extended total reward: {extended_reward:.1f}")

    return extended_reward

def run_poc_with_completion_tracking(scenario_file: str, testcase_number: int = 1, max_timesteps: int = 20, auto_switches: bool = False, prompt_path: str = None):
    """
    Modified version of run_poc that returns completion tracking information for all-scenarios mode.
    """
    completion_info = {
        'completion_timestep': None,
        'environment_reward': 0.0,
        'extended_total_reward': 0.0,
        'timesteps_executed': 0
    }

    # Run the normal POC function but capture completion data
    env = DSREnvironment(scenario_path=scenario_file)
    obs, info = env.reset()

    scenario_name = os.path.splitext(os.path.basename(scenario_file))[0]
    log_path = env.setup_logging(scenario_name, llm_model_name, testcase_number)

    # AUTO SWITCH OPTIMIZATION (if enabled)
    if auto_switches:
        print("\n AUTO-SWITCH: Finding optimal switch configuration...")
        closed_switches = env.apply_optimal_switches()
        print(f"[OK] AUTO-SWITCH: Optimized configuration: {closed_switches}")

        # Show initial switch states after optimization
        print("\nInitial Switch Configuration:")
        for switch_name, is_closed in env.switch_states.items():
            switch_obj = env.scenario.switches[switch_name]
            state_str = "CLOSED" if is_closed else "OPEN"
            edge_str = f"{switch_obj.edge[0]}<->{switch_obj.edge[1]}"
            print(f"  - {switch_name}: {state_str} (on line {edge_str})")

    print("\n--- Getting validated strategic plan from LLM ---")
    initial_response_time = None

    try:
        start_time = time.time()
        plan = get_validated_llm_plan(env, model_name=llm_model_name, max_attempts=3, prompt_path=prompt_path, auto_switches=auto_switches)
        end_time = time.time()
        initial_response_time = end_time - start_time

        env.log_llm_plan(plan, "Initial")

        if not plan or not plan.get('crew_assignments'):
            print("[ERROR] Failed to get valid LLM plan, using fallback")
            plan = {
                'crew_assignments': {'R1': 'DP1', 'R2': 'DP2'},
                'mps_assignments': {'MPS1': {'connection_node': 'N5', 'target_loads': []}},
                'switch_actions': []
            }

        crew_plan = plan.get('crew_assignments', {})
        mps_plan = plan.get('mps_assignments', {})
        switch_plan = plan.get('switch_actions', [])

        print(f"[OK] Plan validated: {len(crew_plan)} crews, {len(mps_plan)} MPS, {len(switch_plan)} switches")

    except Exception as e:
        print(f"LLM validation system unavailable ({e}), using fallback plan...")
        initial_response_time = 0.0
        plan = {
            'crew_assignments': {'R1': 'DP2', 'R2': 'DP1'},
            'mps_assignments': {'MPS1': {'connection_node': 'N5', 'target_loads': []}},
            'switch_actions': []
        }

    no_op_action = max(env._action_map.keys())
    start_timestep = env.timestep
    completion_timestep = None
    last_work_remaining = sum(env.damage_work_left.values()) if auto_switches else None

    # Main simulation loop
    for i in range(50):
        print(f"\n{'='*40}")
        print(f"TIMESTEP {env.timestep}")
        print('='*40)

        # AUTO-SWITCH: Re-optimize when faults are repaired
        if auto_switches:
            current_work_remaining = sum(env.damage_work_left.values())
            if last_work_remaining is not None and current_work_remaining < last_work_remaining:
                print(f"\n AUTO-SWITCH: Fault repaired detected ({last_work_remaining:.0f} → {current_work_remaining:.0f}), re-optimizing switches...")
                closed_switches = env.apply_optimal_switches()
                print(f"[OK] AUTO-SWITCH: New configuration: {closed_switches}\n")
            last_work_remaining = current_work_remaining

        env.render()

        actions_for_this_step = hybrid_plan_execution(env, plan, llm_model_name, auto_switches)

        if not actions_for_this_step:
            actions_for_this_step.append(no_op_action)
            print("  - All agents busy or no targets available, sending NO-OP")

        current_reward = env.cumulative_reward if env.timestep > 0 else 0.0
        print(f"Cumulative Reward: {current_reward:.2f}")

        obs, reward, terminated, truncated, info = env.step(actions_for_this_step)
        env.log_timestep_reward(reward)

        # Check if all faults are repaired
        all_repaired = all(work <= 0 for work in env.damage_work_left.values())
        if all_repaired and completion_timestep is None:
            completion_timestep = env.timestep
            print(f"\n ALL FAULTS REPAIRED! Completed at timestep {completion_timestep}")
            terminated = True

        if terminated or truncated:
            break

    # Calculate results
    timesteps_to_completion = env.timestep - start_timestep
    environment_reward = reward

    # Calculate extended reward
    extended_reward = calculate_extended_reward(
        env, completion_timestep, environment_reward, max_timesteps
    )

    completion_info.update({
        'completion_timestep': completion_timestep,
        'environment_reward': environment_reward,
        'extended_total_reward': extended_reward,
        'timesteps_executed': timesteps_to_completion
    })

    # Log performance metrics
    log_performance_metrics(
        model_name=llm_model_name,
        testcase_number=testcase_number,
        initial_response_time=initial_response_time,
        timesteps_to_completion=timesteps_to_completion,
        total_reward=extended_reward,
        completed=(completion_timestep is not None)
    )

    env.close_logging()
    return completion_info

def run_poc(scenario_file: str, testcase_number: int = 1, prompt_path: str = None, auto_switches: bool = False, manual_rc_assignments: dict = None, enable_visualization: bool = False, save_frames: bool = False):
    """Main function to run the enhanced 'LLM as a Planner + Reassignment' demo.

    Args:
        scenario_file: Path to the scenario pickle file
        testcase_number: Test case identifier for performance tracking
        prompt_path: Path to custom prompt file
        auto_switches: If True, automatically optimize switches (overrides LLM switch actions)
        manual_rc_assignments: Dictionary of manual RC assignments (e.g., {'R1': 'DP2', 'R2': 'DP1'})
        enable_visualization: If True, show real-time network visualization
        save_frames: If True, save visualization frames to disk
    """
    print("--- Initializing Enhanced DSR Proof of Concept ---")

    # 1. Instantiate and reset
    env = DSREnvironment(scenario_path=scenario_file)
    obs, info = env.reset()

    # 2. Set up environment logging
    # Extract scenario name from file path
    scenario_name = os.path.splitext(os.path.basename(scenario_file))[0]  # e.g. 'fault_scenario_5'

    log_path = env.setup_logging(scenario_name, llm_model_name, testcase_number)

    # 3. Initialize visualization (if enabled)
    visualizer = None
    if enable_visualization:
        # Use Plotly for true fullscreen browser-based visualization
        from dsr_engine.visualizer_plotly import PlotlyVisualizer
        print("\n Initializing interactive browser visualization...")
        visualizer = PlotlyVisualizer(env, auto_open=True)
        visualizer.update(timestep=0)  # Show initial state
        print("[OK] Visualization will open in your browser!")
        print(" Press F11 in browser for TRUE fullscreen - uses entire screen!")

    # AUTO SWITCH OPTIMIZATION (if enabled)
    if auto_switches:
        print("\n AUTO-SWITCH: Finding optimal switch configuration...")
        closed_switches = env.apply_optimal_switches()
        print(f"[OK] AUTO-SWITCH: Optimized configuration: {closed_switches}")

        # Show initial switch states after optimization
        print("\nInitial Switch Configuration:")
        for switch_name, is_closed in env.switch_states.items():
            switch_obj = env.scenario.switches[switch_name]
            state_str = "CLOSED" if is_closed else "OPEN"
            edge_str = f"{switch_obj.edge[0]}<->{switch_obj.edge[1]}"
            print(f"  - {switch_name}: {state_str} (on line {edge_str})")

    # 3. Get the LLM plan with validation and feedback loop
    print("\n--- Getting validated strategic plan from LLM ---")
    initial_response_time = None

    try:
        start_time = time.time()
        plan = get_validated_llm_plan(env, model_name=llm_model_name, max_attempts=3, prompt_path=prompt_path, auto_switches=auto_switches)
        end_time = time.time()
        initial_response_time = end_time - start_time

        # Apply manual RC override if provided
        if manual_rc_assignments:
            print(f"\n MANUAL RC OVERRIDE APPLIED:")
            print(f"   Original LLM assignments: {plan.get('crew_assignments', {})}")
            plan['crew_assignments'] = manual_rc_assignments
            print(f"   Overridden assignments: {plan['crew_assignments']}")

            # Validate manual assignments
            invalid_crews = [crew for crew in manual_rc_assignments.keys() if crew not in env.scenario.crews]
            invalid_dps = [dp for dp in manual_rc_assignments.values() if dp not in env.scenario.damage_points]

            if invalid_crews:
                print(f"   [WARNING] WARNING: Invalid crew names: {invalid_crews}")
                print(f"   Available crews: {list(env.scenario.crews.keys())}")
            if invalid_dps:
                print(f"   [WARNING] WARNING: Invalid damage point names: {invalid_dps}")
                print(f"   Available damage points: {list(env.scenario.damage_points.keys())}")

            if invalid_crews or invalid_dps:
                print(f"   [ERROR] Manual override contains invalid assignments, reverting to LLM plan")
                plan['crew_assignments'] = get_validated_llm_plan(env, model_name=llm_model_name, max_attempts=3, prompt_path=prompt_path, auto_switches=auto_switches).get('crew_assignments', {})

        # Log the initial LLM plan (with manual override if applied)
        env.log_llm_plan(plan, "Initial" if not manual_rc_assignments else "Initial-ManualOverride")

        crew_plan = plan.get('crew_assignments', {})
        mps_plan = plan.get('mps_assignments', {})
        switch_plan = plan.get('switch_actions', [])
        print(f"\n[OK] Final validated plan received in {initial_response_time:.2f}s:")
        print(f"   Crews: {crew_plan}")
        print(f"   MPS: {mps_plan}")
        print(f"   Switches: {switch_plan}")
    except Exception as e:
        print(f"LLM validation system unavailable ({e}), using fallback plan...")
        initial_response_time = 0.0
        plan = {
            'crew_assignments': manual_rc_assignments if manual_rc_assignments else {'R1': 'DP2', 'R2': 'DP1'},
            'mps_assignments': {'MPS1': {'connection_node': 'N5', 'target_loads': []}},
            'switch_actions': []
        }
    
    no_op_action = max(env._action_map.keys())

    # 3. Main simulation loop with hybrid LLM + heuristic orchestration
    start_timestep = env.timestep
    last_work_remaining = sum(env.damage_work_left.values()) if auto_switches else None

    for i in range(50):
        print(f"\n{'='*40}")
        print(f"TIMESTEP {env.timestep}")
        print('='*40)

        # AUTO-SWITCH: Re-optimize when faults are repaired
        if auto_switches:
            current_work_remaining = sum(env.damage_work_left.values())
            if last_work_remaining is not None and current_work_remaining < last_work_remaining:
                print(f"\n AUTO-SWITCH: Fault repaired detected ({last_work_remaining:.0f} → {current_work_remaining:.0f}), re-optimizing switches...")
                closed_switches = env.apply_optimal_switches()
                print(f"[OK] AUTO-SWITCH: New configuration: {closed_switches}\n")
            last_work_remaining = current_work_remaining

        # Use the environment's render method which includes MPS
        env.render()

        # Update visualization if enabled
        if visualizer:
            visualizer.update(timestep=env.timestep)

        # Use hybrid plan execution with FULL PLAN (not just crew_plan)
        actions_for_this_step = hybrid_plan_execution(env, plan, llm_model_name, auto_switches)
        
        # If no commands needed, send NO-OP
        if not actions_for_this_step:
            actions_for_this_step.append(no_op_action)
            print("  - All agents busy or no targets available, sending NO-OP")
        
        # Show current reward before step (0 for timestep 0, actual reward for subsequent timesteps)
        current_reward = env.cumulative_reward if env.timestep > 0 else 0.0
        print(f"Cumulative Reward: {current_reward:.2f}")
        
        # Execute the list of actions in the environment
        obs, reward, terminated, truncated, info = env.step(actions_for_this_step)
        
        # Log the timestep reward to file (this logs the post-step reward)
        env.log_timestep_reward(reward)
        
        # Check if all faults are repaired
        all_repaired = all(work <= 0 for work in env.damage_work_left.values())
        if all_repaired:
            print(f"\n ALL FAULTS REPAIRED! Simulation completed successfully at timestep {env.timestep}")
            terminated = True
        
        if terminated or truncated:
            break
        
        # time.sleep(1)
    
    # Final Status
    print(f"\n{'='*40}")
    timesteps_to_completion = env.timestep - start_timestep
    final_reward = reward
    
    if terminated:
        print("---  SIMULATION FINISHED: All faults have been repaired! ---")
        print(f"Completed in {timesteps_to_completion} timesteps with total reward: {final_reward:.2f}")
    else:
        print("---  SIMULATION TIMEOUT ---")
        print(f"Timeout after {timesteps_to_completion} timesteps with total reward: {final_reward:.2f}")
    
    # Use environment's render for final status (includes MPS)
    env.render()
    
    # Log performance metrics
    log_performance_metrics(
        model_name=llm_model_name,
        testcase_number=testcase_number,
        initial_response_time=initial_response_time,
        timesteps_to_completion=timesteps_to_completion,
        total_reward=final_reward,
        completed=terminated
    )
    
    # Close environment logging
    env.close_logging()

    # Close visualization if enabled
    if visualizer:
        if save_frames:
            print(f"\n Visualization frames saved to: visualizations/{scenario_name}/")
            print("   To create animation: from dsr_engine.visualizer import create_animation_from_frames")
            print(f"   create_animation_from_frames('visualizations/{scenario_name}', 'animation.mp4')")
        if enable_visualization:
            input("\n Press Enter to close visualization...")
        visualizer.close()

if __name__ == "__main__":
    import sys

    # Check for --all-scenarios flag
    if '--all-scenarios' in sys.argv:
        print(" RUNNING ALL SCENARIOS MODE")
        max_timesteps = 29
        auto_switches = '--auto' in sys.argv

        # Parse prompt parameter
        prompt_path = None
        if '--prompt' in sys.argv:
            prompt_index = sys.argv.index('--prompt')
            if prompt_index + 1 < len(sys.argv):
                prompt_path = sys.argv[prompt_index + 1]

        # Check for custom timesteps
        for i, arg in enumerate(sys.argv):
            if arg == '--max-timesteps' and i + 1 < len(sys.argv):
                try:
                    max_timesteps = int(sys.argv[i + 1])
                    print(f" Custom max timesteps: {max_timesteps}")
                except ValueError:
                    print("[WARNING] Invalid max-timesteps value, using default 20")

        try:
            csv_file = run_all_scenarios_integrated(max_timesteps, auto_switches, prompt_path)
            if csv_file:
                print(f"\n SUCCESS! All scenarios completed. Results saved to: {csv_file}")
            else:
                print("\n[ERROR] Failed to run all scenarios")
        except KeyboardInterrupt:
            print("\n[WARNING] All scenarios analysis interrupted by user")
        except Exception as e:
            print(f"\n[ERROR] All scenarios analysis failed: {e}")
            import traceback
            traceback.print_exc()
        sys.exit(0)

    # Standard single scenario mode
    if len(sys.argv) < 2:
        print("Usage: python main.py <scenario_file> [testcase_number] [OPTIONS]")
        print("       python main.py --all-scenarios [OPTIONS]")
        print("\nSingle Scenario Examples:")
        print("  python main.py scenarios/fault_scenario_5.pkl 1")
        print("  python main.py scenarios/fault_scenario_5.pkl 1 --auto")
        print("  python main.py scenarios/fault_scenario_5.pkl 1 --viz")
        print("  python main.py scenarios/fault_scenario_5.pkl 1 --viz --save-frames")
        print("  python main.py scenarios/fault_scenario_5.pkl 1 --model deepseek")
        print("  python main.py scenarios/fault_scenario_5.pkl 1 --prompt prompts/new_prompt.txt")
        print("  python main.py scenarios/fault_scenario_5.pkl 1 --manual-rc 'R1:DP2,R2:DP1'")
        print("\nAll Scenarios Examples:")
        print("  python main.py --all-scenarios")
        print("  python main.py --all-scenarios --max-timesteps 25 --auto --model gemini --prompt prompts/new_prompt.txt")
        print("\nOptions:")
        print("  --auto: Enable automatic switch optimization (overrides LLM switch actions)")
        print("  --viz: Enable real-time network visualization")
        print("  --save-frames: Save visualization frames to disk (requires --viz)")
        print("  --all-scenarios: Run on all fault scenarios (1-10)")
        print("  --max-timesteps N: Set maximum timesteps for extended reward calculation (default: 20)")
        print(f"  --model MODEL_NAME: Choose LLM model. Available: {list(model_list.keys())} (default: llama)")
        print("  --prompt PROMPT_PATH: Path to prompt file (default: hardcoded system prompt)")
        print("  --manual-rc 'ASSIGNMENTS': Manually override RC assignments (e.g., 'R1:DP2,R2:DP1')")
        sys.exit(1)

    scenario_file = sys.argv[1]
    testcase_number = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1
    auto_switches = '--auto' in sys.argv
    enable_visualization = '--viz' in sys.argv
    save_frames = '--save-frames' in sys.argv

    # Parse model parameter
    if '--model' in sys.argv:
        model_index = sys.argv.index('--model')
        if model_index + 1 < len(sys.argv):
            model_key = sys.argv[model_index + 1]
            if model_key in model_list:
                llm_model_name = model_list[model_key]
                print(f" Using model: {model_key} -> {llm_model_name}")
            else:
                print(f"[ERROR] Invalid model name '{model_key}'. Available: {list(model_list.keys())}")
                sys.exit(1)
        else:
            print("[ERROR] --model flag requires a model name")
            sys.exit(1)

    # Parse prompt parameter
    prompt_path = None
    if '--prompt' in sys.argv:
        prompt_index = sys.argv.index('--prompt')
        if prompt_index + 1 < len(sys.argv):
            prompt_path = sys.argv[prompt_index + 1]
            print(f" Using custom prompt: {prompt_path}")
        else:
            print("[ERROR] --prompt flag requires a file path")
            sys.exit(1)
    else:
        print(" Using hardcoded system prompt")

    # Parse manual RC assignments
    manual_rc_assignments = None
    if '--manual-rc' in sys.argv:
        manual_rc_index = sys.argv.index('--manual-rc')
        if manual_rc_index + 1 < len(sys.argv):
            manual_rc_string = sys.argv[manual_rc_index + 1]
            try:
                # Parse format: "R1:DP2,R2:DP1"
                manual_rc_assignments = {}
                for assignment in manual_rc_string.split(','):
                    crew, dp = assignment.strip().split(':')
                    manual_rc_assignments[crew.strip()] = dp.strip()
                print(f" Manual RC Override: {manual_rc_assignments}")
            except Exception as e:
                print(f"[ERROR] Invalid --manual-rc format: {manual_rc_string}")
                print(f"   Expected format: 'R1:DP2,R2:DP1'")
                print(f"   Error: {e}")
                sys.exit(1)
        else:
            print("[ERROR] --manual-rc flag requires assignments string")
            sys.exit(1)

    print(f"Running POC with scenario: {scenario_file}, testcase: {testcase_number}")

    if auto_switches:
        print(" AUTO-SWITCH mode ENABLED")
        print("Switches will be automatically optimized:")
        print("  - Initial optimization after environment reset")
        print("  - Re-optimization after each fault repair")
        print("  - LLM switch actions will be ignored")
    else:
        print(" Manual switch mode (LLM controls switch actions)")

    if enable_visualization:
        print(" VISUALIZATION ENABLED")
        print("Real-time network visualization will be displayed")
        if save_frames:
            print(" Frames will be saved to disk for animation creation")
    else:
        print(" Text-only mode (no visualization)")

    run_poc(scenario_file, testcase_number, prompt_path, auto_switches,
            manual_rc_assignments, enable_visualization, save_frames)