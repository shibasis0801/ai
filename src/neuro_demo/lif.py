from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from brian2 import (
    Mohm,
    Network,
    NeuronGroup,
    SpikeMonitor,
    StateMonitor,
    amp,
    mV,
    ms,
    nA,
)


@dataclass(frozen=True)
class LIFResult:
    simulated_ms: float
    spike_count: int
    first_spike_ms: float | None
    final_voltage_mv: float
    peak_voltage_mv: float


def run_lif_demo(simulated_ms: float = 200.0) -> LIFResult:
    """Run one leaky integrate-and-fire neuron with constant injected current."""
    tau = 10 * ms
    v_rest = -70 * mV
    v_reset = -65 * mV
    v_threshold = -50 * mV
    membrane_resistance = 100 * Mohm
    injected_current = 0.25 * nA

    equations = """
    dv/dt = (v_rest - v + membrane_resistance * injected_current) / tau : volt
    """

    neuron = NeuronGroup(
        1,
        model=equations,
        threshold="v > v_threshold",
        reset="v = v_reset",
        method="exact",
        namespace={
            "v_rest": v_rest,
            "v_threshold": v_threshold,
            "v_reset": v_reset,
            "tau": tau,
            "membrane_resistance": membrane_resistance,
            "injected_current": injected_current,
        },
    )
    neuron.v = v_rest

    spikes = SpikeMonitor(neuron)
    voltage = StateMonitor(neuron, "v", record=True)
    network = Network(neuron, spikes, voltage)
    network.run(simulated_ms * ms)

    spike_times_ms = [float(time / ms) for time in spikes.t]
    trace_mv = voltage.v[0] / mV
    return LIFResult(
        simulated_ms=simulated_ms,
        spike_count=len(spike_times_ms),
        first_spike_ms=spike_times_ms[0] if spike_times_ms else None,
        final_voltage_mv=float(neuron.v[0] / mV),
        peak_voltage_mv=float(max(trace_mv)),
    )


def main() -> int:
    result = run_lif_demo()
    if result.spike_count == 0:
        raise RuntimeError("LIF neuron did not spike; increase injected_current")
    print(json.dumps(asdict(result), indent=2))
    return 0

