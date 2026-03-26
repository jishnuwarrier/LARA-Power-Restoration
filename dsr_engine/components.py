from dataclasses import dataclass
from typing import Dict, Tuple, List

@dataclass
class Load:
    """Represents a load at a specific node in the network."""
    P: float  # Active power in kW
    Q: float  # Reactive power in kVAr
    W: float  # Priority weight

@dataclass
class Switch:
    """Represents a controllable switch on a power line."""
    edge: Tuple[str, str]  # The (u, v) nodes the switch connects
    is_closed: bool        # Initial state of the switch

@dataclass
class DamagePoint:
    """Represents a fault on a power line."""
    edge: Tuple[str, str]  # The power line (u, v) where the fault is located
    pos: int               # Distance from the first node in the edge tuple
    capacity: int          # Maximum number of repair crews that can work simultaneously
    demand: int            # Total work units required to fix the fault

@dataclass
class RepairCrew:
    """Represents a repair crew agent."""
    name: str              # Unique identifier for the crew
    start_node: str        # The starting node in the road network
    speed: int             # Travel speed in distance units per timestep
    resource: int          # Total repair resources available
    efficiency: int        # Work units performed per timestep

@dataclass
class MobilePS:
    """Represents a Mobile Power Source (MPS) agent."""
    name: str              # Unique identifier for the MPS
    start_node: str        # The starting node in the road network
    speed: int             # Travel speed in distance units per timestep
    Pmax: int              # Maximum active power output in kW
    Smax: int              # Maximum apparent power output in kVA
    resource: int          # Total energy resource (e.g., fuel)

@dataclass
class Scenario:
    """A container for all static components of a single restoration problem instance."""
    power_edges: List[Tuple[str, str, int]]      # Edges that are both power lines and roads
    road_only_edges: List[Tuple[str, str, int]]  # Edges that are only for travel
    loads: Dict[str, Load]                       # Mapping of node names to Load objects
    switches: Dict[str, Switch]                  # Mapping of switch IDs to Switch objects
    damage_points: Dict[str, DamagePoint]        # Mapping of damage IDs to DamagePoint objects
    crews: Dict[str, RepairCrew]                 # Mapping of crew IDs to RepairCrew objects
    mps: Dict[str, MobilePS]                     # Mapping of MPS IDs to MobilePS objects
    grid_source: str                             # Explicitly defined grid source node