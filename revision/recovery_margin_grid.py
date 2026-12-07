"""Reproduce the complete-annulus margin comparison in Section 6.4."""

import math

from scipy.optimize import minimize_scalar


EPSILON = 0.25
INNER_OUTER_RADIUS = 0.5
OUTER_INNER_RADIUS = 1.0
OUTER_TRANSVERSE_RADIUS = math.sqrt(OUTER_INNER_RADIUS**2 - EPSILON**2)
DIRECTIONAL_GAP = OUTER_TRANSVERSE_RADIUS - INNER_OUTER_RADIUS


def separation_gap(delta):
    """Evaluate (17) by minimizing the outer profile over the full interval."""
    magnitude = abs(delta)
    breakpoint = EPSILON**2 / OUTER_INNER_RADIUS
    if magnitude <= breakpoint:
        outer_minimum = OUTER_TRANSVERSE_RADIUS * math.sqrt(
            1 - (magnitude / EPSILON)**2
        )
    else:
        outer_minimum = OUTER_INNER_RADIUS - magnitude
    inner_maximum = INNER_OUTER_RADIUS + magnitude
    return outer_minimum - inner_maximum


def best_margin(angular_scale):
    def margin(delta):
        return separation_gap(delta) / (2 * math.hypot(1, (EPSILON - delta) / angular_scale))

    result = minimize_scalar(
        lambda delta: -margin(delta),
        bounds=(0.0, DIRECTIONAL_GAP),
        method="bounded",
        options={"xatol": 1e-14},
    )
    if not result.success:
        raise RuntimeError(result.message)

    # The bounded solver searches the interior. Include the exact-recovery endpoint.
    delta = max((0.0, float(result.x)), key=margin)
    return delta, margin(delta)


def main():
    threshold = math.sqrt(max(0.0, EPSILON * (DIRECTIONAL_GAP - EPSILON)))
    previous_bound = math.sqrt(max(0.0, DIRECTIONAL_GAP**2 - EPSILON**2))
    print(f"Condition (18) threshold: {threshold:.9f}")
    print(f"Previous sufficient threshold: {previous_bound:.9f}")
    print("lambda,centre_recovery_error,margin")
    for scale in (0.03, 0.1, 0.204, 0.248, 0.396):
        delta, margin = best_margin(scale)
        print(f"{scale:.3f},{delta:.9f},{margin:.9f}")


if __name__ == "__main__":
    main()
