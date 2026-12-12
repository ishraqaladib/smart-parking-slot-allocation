"""Smart Parking Slot Allocation using AI search and constraint satisfaction."""
from . import config
from .lot import generate_lot, ParkingLot, Slot
from .vehicles import Vehicle, random_vehicle
from .search import astar, bfs, ucs, RouteCache
from .csp import ParkingCSP, legal_domain, rule_violations
from .cost import CostModel, BatchProblem
from .allocators import make_allocator, ALLOCATORS
from .simulator import Simulator, make_batch_scenario, run_batch, evaluate

__all__ = [
    "config", "generate_lot", "ParkingLot", "Slot", "Vehicle", "random_vehicle",
    "astar", "bfs", "ucs", "RouteCache", "ParkingCSP", "legal_domain", "rule_violations",
    "CostModel", "BatchProblem", "make_allocator", "ALLOCATORS", "Simulator",
    "make_batch_scenario", "run_batch", "evaluate",
]
