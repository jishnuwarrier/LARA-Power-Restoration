import pickle
import os
import sys
import re
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from dsr_engine.components import (
    Load,
    Switch,
    DamagePoint,
    RepairCrew,
    MobilePS,
    Scenario,
)

def parse_archive_case(case_file_path):
    """
    Parse an archive case file to extract crew, MPS, and damage point configurations.

    Args:
        case_file_path: Path to the case file (e.g., 'archives/More Cases/Case11.txt')

    Returns:
        dict: Parsed configuration with crew_overrides, mps_overrides, and damage_points
    """
    with open(case_file_path, 'r') as f:
        content = f.read()

    # Extract the randomized case section
    randomized_section = re.search(r'=== Randomized case ===(.*?)(?===|$)', content, re.DOTALL)
    if not randomized_section:
        raise ValueError(f"Could not find randomized case section in {case_file_path}")

    section_text = randomized_section.group(1)

    # Parse RC information
    crew_overrides = {}
    rc_start_match = re.search(r"start:\s*\{([^}]+)\}", section_text)
    rc_speed_match = re.search(r"speed:\s*\{([^}]+)\}", section_text)
    rc_res_match = re.search(r"res\s*:\s*\{([^}]+)\}", section_text)
    rc_eff_match = re.search(r"eff\s*:\s*\{([^}]+)\}", section_text)

    if rc_start_match:
        # Parse crew parameters
        start_data = eval(f"{{{rc_start_match.group(1)}}}")
        speed_data = eval(f"{{{rc_speed_match.group(1)}}}")
        res_data = eval(f"{{{rc_res_match.group(1)}}}")
        eff_data = eval(f"{{{rc_eff_match.group(1)}}}")

        for crew_name in start_data:
            crew_overrides[crew_name] = {
                "start_node": start_data[crew_name],
                "speed": speed_data[crew_name],
                "resource": res_data[crew_name],
                "efficiency": eff_data[crew_name]
            }

    # Parse MPS information
    mps_overrides = {}
    mps_start_match = re.search(r"MPSs:.*?start:\s*\{([^}]+)\}", section_text, re.DOTALL)
    mps_speed_match = re.search(r"speed:\s*\{([^}]+)\}", section_text.split("MPSs:")[1])
    mps_pmax_match = re.search(r"Pmax\s*:\s*\{([^}]+)\}", section_text)
    mps_smax_match = re.search(r"Smax\s*:\s*\{([^}]+)\}", section_text)
    mps_e0_match = re.search(r"E0\s*:\s*\{([^}]+)\}", section_text)

    if mps_start_match:
        # Parse MPS parameters
        start_data = eval(f"{{{mps_start_match.group(1)}}}")
        speed_data = eval(f"{{{mps_speed_match.group(1)}}}")
        pmax_data = eval(f"{{{mps_pmax_match.group(1)}}}")
        smax_data = eval(f"{{{mps_smax_match.group(1)}}}")
        e0_data = eval(f"{{{mps_e0_match.group(1)}}}")

        for mps_name in start_data:
            mps_overrides[mps_name] = {
                "start_node": start_data[mps_name],
                "speed": speed_data[mps_name],
                "Pmax": pmax_data[mps_name],
                "Smax": smax_data[mps_name],
                "resource": e0_data[mps_name]
            }

    # Parse damage points
    damage_points = {}
    damage_matches = re.findall(r"(DP\d+)\s*:\s*\{([^}]+)\}", section_text)

    for dp_name, dp_data_str in damage_matches:
        dp_data = eval(f"{{{dp_data_str}}}")

        if dp_data['type'] == 'node':
            # Node damage - convert to edge damage at distance 0 from the node
            # Map node to a connected edge based on IEEE13 topology
            node = dp_data['node']

            # Handle switch locations by mapping to actual network positions
            if node == 'S1':
                # S1 is equidistant from N2 and N3, position at distance 8 from N2 on N2-N3 edge
                damage_points[dp_name] = DamagePoint(
                    edge=('N2', 'N3'),
                    pos=8,  # Distance 8 from N2 (total edge length is 16)
                    capacity=dp_data['cap'],
                    demand=dp_data['demand']
                )
                print(f"Mapped switch S1 damage point {dp_name} to N2-N3 edge at distance 8 from N2")
            elif node == 'S2':
                # S2 is at distance 2 from V3 on V1-V3 edge
                damage_points[dp_name] = DamagePoint(
                    edge=('V1', 'V3'),
                    pos=4,  # Distance 4 from V1 (which means distance 2 from V3, since edge length is 6)
                    capacity=dp_data['cap'],
                    demand=dp_data['demand']
                )
                print(f"Mapped switch S2 damage point {dp_name} to V1-V3 edge at distance 2 from V3")
            else:
                # Define node-to-edge mapping based on IEEE13 network
                node_edge_map = {
                    'N2': ('N1', 'N2'),
                    'N3': ('N2', 'N3'),
                    'N4': ('N2', 'N4'),
                    'N5': ('N4', 'N5'),
                    'N6': ('N2', 'N6'),
                    'N7': ('N6', 'N7'),
                    'N8': ('N3', 'N8'),
                    'N9': ('N8', 'N9'),
                    'N10': ('N3', 'N10'),
                    'N11': ('N10', 'N11'),
                    'N12': ('N10', 'N12'),
                    'N13': ('N3', 'N13'),
                    'V1': ('N13', 'V1'),
                    'V2': ('N1', 'V2'),
                    'V3': ('V1', 'V3'),
                }

                if node in node_edge_map:
                    edge = node_edge_map[node]
                    # Position damage at the end of the edge (at the node)
                    damage_points[dp_name] = DamagePoint(
                        edge=edge,
                        pos=0 if edge[1] == node else 2,  # Adjust pos based on which end the node is
                        capacity=dp_data['cap'],
                        demand=dp_data['demand']
                    )
                elif node == 'N1':
                    # Handle grid source N1 specially - place damage on N1-N2 edge near N1
                    damage_points[dp_name] = DamagePoint(
                        edge=('N1', 'N2'),
                        pos=0,  # At N1 end of the edge
                        capacity=dp_data['cap'],
                        demand=dp_data['demand']
                    )
                    print(f"Mapped grid source N1 damage point {dp_name} to N1-N2 edge at N1")
                else:
                    print(f"Warning: Unknown node {node} for damage point {dp_name}")
        else:
            # Edge damage
            edge = tuple(dp_data['edge'])
            offset_from = dp_data['offset_from']
            offset = dp_data['offset']

            # Handle edges involving switches by mapping to actual network edges
            if 'S1' in edge or 'S2' in edge:
                if 'S1' in edge:
                    # Map S1 edges to N2-N3 edge
                    if edge == ('N2', 'S1') or edge == ('S1', 'N2'):
                        # Damage on N2 to S1 portion -> map to N2-N3 edge from N2
                        mapped_edge = ('N2', 'N3')
                        if offset_from == 'N2' or offset_from == 'S1':
                            pos = min(offset, 8)  # Clamp to S1 position (8 units from N2)
                        else:
                            pos = offset
                    elif edge == ('N3', 'S1') or edge == ('S1', 'N3'):
                        # Damage on N3 to S1 portion -> map to N2-N3 edge from N3
                        mapped_edge = ('N2', 'N3')
                        if offset_from == 'N3':
                            pos = 16 - min(offset, 8)  # From N3 side (16 total length)
                        elif offset_from == 'S1':
                            pos = 8 + offset  # From S1 toward N3
                        else:
                            pos = offset
                    else:
                        # Other S1 combinations - default mapping
                        mapped_edge = ('N2', 'N3')
                        pos = 8  # At S1 position
                    print(f"Mapped S1 edge damage {dp_name} from {edge} to {mapped_edge} at pos {pos}")

                elif 'S2' in edge:
                    # Map S2 edges to V1-V3 edge
                    if edge == ('S2', 'V1') or edge == ('V1', 'S2'):
                        # Damage on S2 to V1 portion -> map to V1-V3 edge from V1
                        mapped_edge = ('V1', 'V3')
                        if offset_from == 'S2':
                            pos = 4 - offset  # S2 is at pos 4, so offset back toward V1
                        elif offset_from == 'V1':
                            pos = offset  # From V1 toward S2
                        else:
                            pos = offset
                    elif edge == ('S2', 'V3') or edge == ('V3', 'S2'):
                        # Damage on S2 to V3 portion -> map to V1-V3 edge from V3
                        mapped_edge = ('V1', 'V3')
                        if offset_from == 'S2':
                            pos = 4 + offset  # S2 is at pos 4, so offset toward V3
                        elif offset_from == 'V3':
                            pos = 6 - offset  # From V3 side (6 total length)
                        else:
                            pos = offset
                    else:
                        # Other S2 combinations - default mapping
                        mapped_edge = ('V1', 'V3')
                        pos = 4  # At S2 position (distance 2 from V3)
                    print(f"Mapped S2 edge damage {dp_name} from {edge} to {mapped_edge} at pos {pos}")

                damage_points[dp_name] = DamagePoint(
                    edge=mapped_edge,
                    pos=pos,
                    capacity=dp_data['cap'],
                    demand=dp_data['demand']
                )
            else:
                # Standard edge damage - no switch involvement
                # Calculate position on edge based on offset_from
                if edge[0] == offset_from:
                    pos = offset
                else:
                    pos = offset  # Might need to calculate from the other end

                damage_points[dp_name] = DamagePoint(
                    edge=edge,
                    pos=pos,
                    capacity=dp_data['cap'],
                    demand=dp_data['demand']
                )

    return {
        "damage_points": damage_points,
        "crew_overrides": crew_overrides,
        "mps_overrides": mps_overrides
    }

def create_and_save_scenarios():
    """
    Defines a base template and then creates multiple scenario files by
    looping through different damage point configurations with optional
    crew and MPS parameter overrides.
    """

    # Default crew and MPS configurations
    default_crews = {
        "R1": RepairCrew("R1", "N13", speed=4, resource=6, efficiency=2),
        "R2": RepairCrew("R2", "N1", speed=2, resource=10, efficiency=4),
    }

    default_mps = {
        "MPS1": MobilePS("MPS1", "N10", speed=2, Pmax=1000, Smax=1200, resource=8000),
    }

    base_template = {
        "grid_source": "N1",  # Define the grid source explicitly
        "loads": {
            "N1": Load(P=0, Q=0, W=0), "N2": Load(P=250, Q=120, W=1),
            "N3": Load(P=400, Q=300, W=6), "N4": Load(P=0, Q=0, W=0),
            "N5": Load(P=500, Q=300, W=5), "N6": Load(P=10, Q=5, W=4),
            "N7": Load(P=40, Q=15, W=5), "N8": Load(P=150, Q=70, W=2),
            "N9": Load(P=500, Q=200, W=4), "N10": Load(P=0, Q=0, W=0),
            "N11": Load(P=200, Q=80, W=10), "N12": Load(P=150, Q=-80, W=5),
            "N13": Load(P=0, Q=0, W=0),
        },
        "power_edges": [
            ("N1", "N2", 2), ("N2", "N3", 16), ("N2", "N4", 4),
            ("N4", "N5", 2), ("N2", "N6", 4), ("N6", "N7", 2),
            ("N3", "N8", 2), ("N8", "N9", 4), ("N3", "N13", 8),
            ("N3", "N10", 2), ("N10", "N11", 4), ("N10", "N12", 2),
            ("N13", "V1", 4), ("N1", "V2", 8), ("V1", "V3", 6),
            ("V2", "V3", 2),
        ],
        "road_only_edges": [("V1", "N12", 4), ("N7", "V3", 4)],
        "switches": {
            "S1": Switch(edge=("N2", "N3"), is_closed=True),
            "S2": Switch(edge=("V1", "V3"), is_closed=False),
        },
        # crews and mps will be set per scenario with possible overrides
    }

    # Scenario configurations with damage points and optional crew/MPS overrides
    all_scenario_configurations = {
        "fault_scenario_1": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N1", "N2"), pos=1, capacity=2, demand=14),
                "DP2": DamagePoint(edge=("N3", "N2"), pos=2, capacity=1, demand=2),
            },
            # Uses default crews and MPS
        },

        "fault_scenario_2": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N1", "N2"), pos=1, capacity=2, demand=13),
                "DP2": DamagePoint(edge=("N13", "V1"), pos=2, capacity=1, demand=1),
                "DP3": DamagePoint(edge=("N1", "V2"), pos=6, capacity=1, demand=2),
            },
            # Example: Override crew starting positions
            "crew_overrides": {
                "R1": {"start_node": "N5"},  # R1 starts at N5 instead of N13
                "R2": {"start_node": "N7"},  # R2 starts at N7 instead of N1
            },
        },

        "fault_scenario_3": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N1", "N2"), pos=1, capacity=1, demand=6),
                "DP2": DamagePoint(edge=("N2", "N3"), pos=4, capacity=1, demand=6),
                "DP3": DamagePoint(edge=("V1", "V3"), pos=4, capacity=1, demand=4),
            },
            # Example: Override MPS parameters
            "mps_overrides": {
                "MPS1": {"start_node": "N5", "speed": 3},  # MPS1 starts at N5 with speed 3
            },
        },

        "fault_scenario_4": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N2", "N3"), pos=4, capacity=1, demand=4),
                "DP2": DamagePoint(edge=("N3", "N2"), pos=4, capacity=1, demand=4),
                "DP3": DamagePoint(edge=("V2", "V3"), pos=0, capacity=2, demand=8),
            },
            # Example: Override both crews and MPS
            "crew_overrides": {
                "R1": {"speed": 6, "resource": 8},  # Faster crew with more resources
            },
            "mps_overrides": {
                "MPS1": {"Pmax": 1500, "Smax": 1800, "resource": 12000},  # More powerful MPS
            },
        },

        "fault_scenario_5": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N2", "N3"), pos=8, capacity=1, demand=2),
                "DP2": DamagePoint(edge=("N2", "N4"), pos=3, capacity=1, demand=12),
                "DP3": DamagePoint(edge=("N3", "N8"), pos=1, capacity=1, demand=2),
            },
            # Uses default crews and MPS
        },

        "fault_scenario_6": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N2", "N3"), pos=8, capacity=1, demand=2),
                "DP2": DamagePoint(edge=("V1", "V3"), pos=2, capacity=1, demand=12),
                "DP3": DamagePoint(edge=("N3", "N10"), pos=1, capacity=1, demand=2),
            },
            # Example: Add additional crew
            "crew_overrides": {
                "R3": RepairCrew("R3", "N8", speed=3, resource=5, efficiency=3),  # New crew
            },
        },

        "fault_scenario_7": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N1", "N2"), pos=1, capacity=1, demand=8),
                "DP2": DamagePoint(edge=("V3", "V1"), pos=2, capacity=1, demand=4),
                "DP3": DamagePoint(edge=("N10", "N3"), pos=0, capacity=1, demand=4),
            },
            # Uses default crews and MPS
        },

        "fault_scenario_8": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N2", "N3"), pos=0, capacity=1, demand=12),
                "DP2": DamagePoint(edge=("V2", "N1"), pos=0, capacity=1, demand=4),
            },
            # Example: Different crew configurations
            "crew_overrides": {
                "R1": {"start_node": "N12", "efficiency": 5},  # More efficient crew at different location
                "R2": {"resource": 15},  # Crew with more resources
            },
        },

        "fault_scenario_9": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N3", "N8"), pos=1, capacity=1, demand=8),
                "DP2": DamagePoint(edge=("N2", "N6"), pos=1, capacity=1, demand=8),
            },
            # Uses default crews and MPS
        },

        "fault_scenario_10": {
            "damage_points": {
                "DP1": DamagePoint(edge=("V3", "V1"), pos=2, capacity=1, demand=10),
                "DP2": DamagePoint(edge=("N3", "N10"), pos=1, capacity=1, demand=4),
                "DP3": DamagePoint(edge=("N1", "N2"), pos=1, capacity=1, demand=2),
            },
            # Example: Multiple MPS units
            "mps_overrides": {
                "MPS1": MobilePS("MPS1", "N3", speed=1, Pmax=800, Smax=1000, resource=6000),  # Additional MPS
            },
        },

        "fault_scenario_base": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N1", "N2"), pos=1, capacity=2, demand=4),
                "DP2": DamagePoint(edge=("N3", "N2"), pos=2, capacity=1, demand=2),
            },
            # Uses default crews and MPS
        },

        "fault_scenario_rewardtest": {
            "damage_points": {
                "DP1": DamagePoint(edge=("N1", "N2"), pos=1, capacity=2, demand=2),
                "DP2": DamagePoint(edge=("N3", "N2"), pos=2, capacity=1, demand=14),
            },
            # Uses default crews and MPS
        }
    }

    # Add archived scenarios with switch location mapping
    # Only exclude cases where crews start at switch locations (can't be easily mapped): 12, 15, 16, 19, 20
    # Damage points at switches are now mapped to actual network positions
    crew_problematic_cases = [12, 15, 16, 19, 20]
    usable_cases = [i for i in range(11, 51) if i not in crew_problematic_cases]

    archives_dir = Path(__file__).parent.parent / "archives" / "More Cases"
    if archives_dir.exists():
        try:
            # Look for usable Case files only
            for case_num in usable_cases:
                case_file = archives_dir / f"Case{case_num}.txt"
                if case_file.exists():
                    try:
                        case_config = parse_archive_case(case_file)
                        scenario_name = f"fault_scenario_{case_num}"
                        all_scenario_configurations[scenario_name] = case_config
                        print(f"Added {scenario_name} from {case_file.name}")
                    except Exception as e:
                        print(f"Error parsing {case_file.name}: {e}")
                else:
                    print(f"{case_file.name} not found")

            print(f"\nArchive Summary:")
            print(f"   Total archive cases available: 40 (Case11-Case50)")
            print(f"   Excluded cases (crews start at S1/S2): {len(crew_problematic_cases)} - {crew_problematic_cases}")
            print(f"   Processed cases with switch mapping: {len(usable_cases)} ({len(usable_cases)/40*100:.1f}%)")
            print(f"   Switch damage points automatically mapped to network positions")

        except Exception as e:
            print(f"Error scanning archive cases: {e}")
            print("Continuing with manually defined scenarios only...")
    else:
        print(f"Archives directory not found at {archives_dir}")
        print("Continuing with manually defined scenarios only...")
    
    def apply_overrides(base_config, overrides):
        """Apply parameter overrides to base configuration."""
        result = base_config.copy()
        for name, params in overrides.items():
            # Check if params is already a complete object (RepairCrew or MobilePS)
            if isinstance(params, (RepairCrew, MobilePS)):
                # Directly use the complete object
                result[name] = params
            elif name in result:
                # Update existing crew/MPS with new parameters (params is a dict)
                existing = result[name]
                new_params = {
                    "name": existing.name,
                    "start_node": existing.start_node,
                    "speed": existing.speed,
                    "resource": existing.resource,
                }

                # Add crew-specific parameters
                if hasattr(existing, 'efficiency'):
                    new_params["efficiency"] = existing.efficiency

                # Add MPS-specific parameters
                if hasattr(existing, 'Pmax'):
                    new_params.update({
                        "Pmax": existing.Pmax,
                        "Smax": existing.Smax,
                    })

                # Apply overrides (params should be a dict here)
                if isinstance(params, dict):
                    new_params.update(params)
                else:
                    raise TypeError(f"Override for existing {name} must be dict, got {type(params)}")

                # Create new instance
                if hasattr(existing, 'efficiency'):
                    result[name] = RepairCrew(**new_params)
                else:
                    result[name] = MobilePS(**new_params)
            else:
                # Add new crew/MPS - must be complete object
                if isinstance(params, dict):
                    raise ValueError(f"Cannot add new {name} with dict params - provide complete RepairCrew/MobilePS object")
                result[name] = params

        return result

    # Create output directories - use absolute path relative to script location
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    ieee13_dir = project_root / "scenarios" / "ieee13"
    ieee13_dir.mkdir(parents=True, exist_ok=True)

    for name, config in all_scenario_configurations.items():
        # Start with base template
        scenario_data = base_template.copy()

        # Set damage points
        scenario_data["damage_points"] = config["damage_points"]

        # Apply crew configurations (default + overrides)
        crews = default_crews.copy()
        if "crew_overrides" in config:
            crews = apply_overrides(crews, config["crew_overrides"])
        scenario_data["crews"] = crews

        # Apply MPS configurations (default + overrides)
        mps = default_mps.copy()
        if "mps_overrides" in config:
            mps = apply_overrides(mps, config["mps_overrides"])
        scenario_data["mps"] = mps

        # Create and save scenario
        scenario = Scenario(**scenario_data)

        # All scenarios go to ieee13 directory
        file_path = ieee13_dir / f"{name}.pkl"

        with open(file_path, "wb") as f:
            pickle.dump(scenario, f)

        # Print summary
        crew_info = [f"{name}@{crew.start_node}" for name, crew in crews.items()]
        mps_info = [f"{name}@{mps.start_node}" for name, mps in mps.items()]
        print(f"Scenario '{name}' saved to '{file_path}'")
        print(f"  Crews: {', '.join(crew_info)}")
        print(f"  MPS: {', '.join(mps_info)}")
        print(f"  Damage Points: {len(config['damage_points'])}")


if __name__ == "__main__":
    create_and_save_scenarios()