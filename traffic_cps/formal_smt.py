"""Negated exact-real proof obligations; SAT is never reported as a proof."""
from __future__ import annotations

from pathlib import Path
import z3

from .formal import rational, savla_fixed_embedding, validate_config


def numeral(value):
    fraction = rational(value)
    return z3.RealVal(f"{fraction.numerator}/{fraction.denominator}")


def minimum(left, right):
    return z3.If(left <= right, left, right)


def maximum(left, right):
    return z3.If(left >= right, left, right)


def check_obligation(name, assumptions, violation, directory=None, timeout_ms=30000, witness_symbols=None):
    solver = z3.SolverFor("QF_LRA")
    solver.set(timeout=timeout_ms)
    solver.add(*assumptions, violation)
    if directory is not None:
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / f"{name}.smt2").write_text(solver.to_smt2())
    result = solver.check()
    record = {"name": name, "solver_result": str(result),
              "status": "proved" if result == z3.unsat else "refuted" if result == z3.sat else "inconclusive"}
    if result == z3.sat:
        model = solver.model()
        record["witness"] = ({str(symbol): str(model.eval(symbol, model_completion=True)) for symbol in witness_symbols}
                             if witness_symbols is not None else
                             {str(declaration): str(model[declaration]) for declaration in model.decls()})
    elif result == z3.unknown:
        record["reason"] = solver.reason_unknown()
    return record


def ctm_obligations(cfg, directory=None, timeout_ms=30000):
    capacity = numeral(validate_config(cfg))
    step, spacing, speed, wave, jam = map(numeral, (cfg.dt, cfg.dx, cfg.free_speed, cfg.wave_speed, cfg.jam_density))
    count = cfg.n_cells

    def transition(prefix):
        road = z3.Reals(" ".join(f"{prefix}_rho_{index}" for index in range(count)))
        queue, arrivals, saturation = z3.Reals(f"{prefix}_q {prefix}_arr {prefix}_sat")
        assumptions = [queue >= 0, arrivals >= 0, saturation >= 0, saturation <= capacity]
        assumptions.extend(condition for value in road for condition in (value >= 0, value <= jam))
        admission = minimum((queue + arrivals) / step, minimum(capacity, wave * (jam - road[0])))
        internal = [minimum(capacity, minimum(speed * left, wave * (jam - right)))
                    for left, right in zip(road, road[1:])]
        departure = minimum(speed * road[-1], minimum(capacity, saturation))
        fluxes = [admission, *internal, departure]
        next_road = [value + step / spacing * (incoming - outgoing)
                     for value, incoming, outgoing in zip(road, fluxes[:-1], fluxes[1:])]
        next_queue = queue + arrivals - step * admission
        return road, queue, arrivals, saturation, next_road, next_queue, departure, assumptions

    low = transition("lo")
    road, queue, arrivals, saturation, next_road, next_queue, departure, assumptions = low
    invariant_failure = z3.Or(next_queue < 0, *[z3.Or(value < 0, value > jam) for value in next_road])
    mass_failure = spacing * z3.Sum(next_road) + next_queue != spacing * z3.Sum(road) + queue + arrivals - step * departure
    results = [check_obligation("ctm_invariant", assumptions, invariant_failure, directory, timeout_ms),
               check_obligation("ctm_mass", assumptions, mass_failure, directory, timeout_ms)]
    high = transition("hi")
    order = [left <= right for left, right in zip(road, high[0])]
    order.extend([queue <= high[1], arrivals <= high[2], saturation >= high[3]])
    monotonicity_failure = z3.Or(next_queue > high[5], *[left > right for left, right in zip(next_road, high[4])])
    results.append(check_obligation("ctm_monotonicity", [*assumptions, *high[-1], *order],
                                    monotonicity_failure, directory, timeout_ms))
    return results


def savla_obligations(directory=None, timeout_ms=30000):
    lower = z3.Reals("lower_0 lower_1")
    middle = z3.Reals("middle_0 middle_1")
    upper = z3.Reals("upper_0 upper_1")
    auxiliary = z3.Reals("auxiliary_0 auxiliary_1")
    assumptions = [condition for values in (lower, middle, upper, auxiliary) for value in values
                   for condition in (value >= 0, value <= 15)]
    assumptions.extend(condition for left, center, right in zip(lower, middle, upper)
                       for condition in (left <= center, center <= right))

    def embedding(first, second):
        return savla_fixed_embedding(first, second, minimum, maximum,
                                     lambda condition, yes, no: z3.If(condition, numeral(yes), numeral(no)))

    def plant(state):
        left, right = state
        sending_left = minimum(numeral("0.4") * left, z3.If(left <= 5, numeral(2), numeral("1.6")))
        sending_right = minimum(numeral("0.4") * right, z3.If(right <= 5, numeral(2), numeral("1.6")))
        supply = maximum(numeral(0), minimum(numeral("2/9") * (15 - right), numeral(2)))
        transfer = minimum(sending_left, supply)
        return left - transfer, right + numeral("0.9") * transfer - sending_right

    actual = plant(middle)
    low_next, high_next = embedding(lower, upper), embedding(upper, lower)
    containment_failure = z3.Or(*[z3.Or(low > center, center > high)
                                  for low, center, high in zip(low_next, actual, high_next)])
    first_low, first_high = embedding(lower, auxiliary), embedding(upper, auxiliary)
    second_low, second_high = embedding(auxiliary, lower), embedding(auxiliary, upper)
    return [check_obligation("savla_M1", assumptions,
                             z3.Or(*[left != right for left, right in zip(embedding(middle, middle), actual)]),
                             directory, timeout_ms),
            check_obligation("savla_containment", assumptions, containment_failure, directory, timeout_ms),
            check_obligation("savla_M2", assumptions, z3.Or(*[left > right for left, right in zip(first_low, first_high)]),
                             directory, timeout_ms),
            check_obligation("savla_M3", assumptions, z3.Or(*[left < right for left, right in zip(second_low, second_high)]),
                             directory, timeout_ms),
            check_obligation("savla_not_monotone", assumptions,
                             z3.Or(*[left > right for left, right in zip(plant(lower), plant(upper))]),
                             directory, timeout_ms)]


def network_action_obligations(network, observation, prefix, directory=None, timeout_ms=5000):
    inputs = z3.Reals(" ".join(f"{prefix}_input_{index}" for index in range(len(observation.lo))))
    assumptions = [condition for value, low, high in zip(inputs, observation.lo, observation.hi)
                   for condition in (value >= numeral(low), value <= numeral(high))]
    values = inputs
    low, high = observation.lo, observation.hi
    for layer_index, (weights, biases) in enumerate(network.layers):
        expressions = [numeral(bias) + z3.Sum([numeral(weight) * value for weight, value in zip(row, values)])
                       for row, bias in zip(weights, biases)]
        next_low = [bias + sum(weight * (left if weight >= 0 else right) for weight, left, right in zip(row, low, high))
                    for row, bias in zip(weights, biases)]
        next_high = [bias + sum(weight * (right if weight >= 0 else left) for weight, left, right in zip(row, low, high))
                     for row, bias in zip(weights, biases)]
        if layer_index < len(network.layers) - 1:
            values = z3.Reals(" ".join(f"{prefix}_hidden_{layer_index}_{index}" for index in range(len(biases))))
            for value, expression, lower, upper in zip(values, expressions, next_low, next_high):
                assumptions.append(value == (0 if upper <= 0 else expression if lower >= 0 else z3.If(expression >= 0, expression, 0)))
                assumptions.extend([value >= numeral(max(0, lower)), value <= numeral(max(0, upper))])
            low, high = tuple(max(0, value) for value in next_low), tuple(max(0, value) for value in next_high)
        else:
            gap = expressions[1] - expressions[0]
    center = [(left + right) / 2 for left, right in zip(observation.lo, observation.hi)]
    center_constraints = [value == numeral(point) for value, point in zip(inputs, center)]
    results = []
    for suffix, violation in (("always_keep", gap > 0), ("always_switch", gap <= 0)):
        name = f"{prefix}_{suffix}"
        witness = check_obligation(name, [*assumptions, *center_constraints], violation, None, timeout_ms, inputs)
        if witness["status"] == "refuted":
            result = check_obligation(name, [*assumptions, *center_constraints], violation, directory, timeout_ms, inputs)
            result["query_domain"] = "box midpoint counterexample to uniform action"
        else:
            result = check_obligation(name, assumptions, violation, directory, timeout_ms, inputs)
            result["query_domain"] = "entire observation box"
        results.append(result)
    if all(result["status"] == "proved" for result in results):
        raise RuntimeError("Contradictory action certificates on a nonempty box")
    if results[0]["status"] == "proved":
        network._action_certificates[observation] = 0
    elif results[1]["status"] == "proved":
        network._action_certificates[observation] = 1
    return results
