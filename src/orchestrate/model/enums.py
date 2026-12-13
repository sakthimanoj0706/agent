from enum import Enum

class Objective(str, Enum):
    COST_PER_OUTCOME = "cost_per_outcome"
    MAX_CONFIRMED_OUTCOMES = "max_confirmed_outcomes"
    NET_VALUE = "net_value"

class MetricStatus(str, Enum):
    CONFIRMED = "confirmed"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"
    PARTIAL_WINDOW = "partial_window"
    PROJECTED = "projected"
