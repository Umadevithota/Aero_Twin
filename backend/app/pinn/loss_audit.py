"""Check the loss values before training."""
import math


def audit(parts: dict) -> list:
    """Returns a list of problems (empty list means OK)."""
    problems = []
    for name, value in parts.items():
        if not math.isfinite(value):
            problems.append(f"{name} loss is not finite ({value})")
        elif value < 0:
            problems.append(f"{name} loss is negative ({value})")
    return problems
