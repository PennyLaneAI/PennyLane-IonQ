# Copyright 2026 Xanadu Quantum Technologies Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Device interface integration tests against a simulated IonQ backend."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pennylane2 as qp
import pytest
from pennylane2.core import QuantumScript
from pennylane2.devices import Device, ExecutionConfig, MCMConfig

from pennylane_ionq.device import IonQDevice, QPUDevice, SimulatorDevice
from pennylane_ionq.ops import GPI, GPI2, MS


@pytest.fixture
def ionq_backend(monkeypatch):
    """Simulate submitted QIS gates and return IonQ little-endian histograms."""
    jobs = []
    gates = {
        "x": qp.X,
        "y": qp.Y,
        "z": qp.Z,
        "h": qp.H,
        "rx": qp.RX,
        "ry": qp.RY,
        "rz": qp.RZ,
        "s": qp.S,
        "t": qp.T,
        "v": qp.SX,
        "si": qp.adjoint(qp.S),
        "ti": qp.adjoint(qp.T),
        "vi": qp.adjoint(qp.SX),
    }

    def submit(device, payload):
        jobs.append(deepcopy(payload))
        circuits = payload["input"].get("circuits", [payload["input"]])
        histograms = []
        reference = qp.devices.DefaultQubit(wires=device.num_wires)
        for circuit in circuits:
            operations = []
            for gate in circuit["circuit"]:
                if "controls" in gate:
                    operation = qp.Toffoli(wires=gate["controls"] + [gate["target"]])
                elif "control" in gate:
                    operation = qp.CNOT(wires=[gate["control"], gate["target"]])
                else:
                    parameters = [gate["rotation"]] if "rotation" in gate else []
                    operation = gates[gate["gate"]](*parameters, wires=gate["target"])
                operations.append(operation)
            tape = QuantumScript(operations, [qp.probs(wires=range(device.num_wires))])
            probabilities = reference.execute(tape)
            histograms.append(
                {
                    str(int(format(index, f"0{device.num_wires}b")[::-1], 2)): float(prob)
                    for index, prob in enumerate(probabilities)
                    if prob > 1e-14
                }
            )
        return histograms

    monkeypatch.setattr(IonQDevice, "_submit_job", submit)
    return jobs


@pytest.mark.parametrize(
    "device_class, name",
    [(IonQDevice, "ionq"), (SimulatorDevice, "ionq.simulator"), (QPUDevice, "ionq.qpu")],
)
def test_device_interface(device_class, name):
    """Plugin devices implement Device without a LegacyDeviceFacade."""
    device = device_class(2)
    assert isinstance(device, Device)
    assert device.name == name
    assert not any(hasattr(device, attribute) for attribute in ("short_name", "version", "author"))
    assert not isinstance(device, qp.devices.LegacyDevice)
    assert device.supports_derivatives() is False
    assert device.shots.total_shots is None
    assert device.setup_execution_config().mcm_config.mcm_method == "device"


def test_preprocessing_decomposes_and_preserves_supported_gates(ionq_backend):
    """State preparation and rotations compile while Toffoli and inverses stay native."""
    device = SimulatorDevice(3)
    tape = QuantumScript(
        [
            qp.BasisState([1, 1, 0], wires=[0, 1, 2]),
            qp.Rot(0.1, 0.2, 0.3, 2),
            qp.Toffoli(wires=[0, 1, 2]),
            qp.adjoint(qp.S(0)),
        ],
        [qp.probs(wires=[0, 1, 2])],
        shots=20,
    )
    (result,) = qp.execute((tape,), device)
    expected = qp.devices.DefaultQubit().execute(tape.copy(shots=None))
    np.testing.assert_allclose(result, expected, atol=1e-12)
    gates = ionq_backend[0]["input"]["circuit"]
    assert {"gate": "x", "controls": [0, 1], "target": 2} in gates
    assert {"gate": "si", "target": 0} in gates


def test_noncommuting_observables_and_hamiltonians(ionq_backend):
    """Preprocessing splits incompatible bases and reconstructs sums."""
    device = QPUDevice(1)

    @qp.set_shots(10000)
    @qp.qnode(device)
    def circuit():
        qp.RY(0.7, 0)
        return qp.expval(qp.X(0)), qp.expval(2 * qp.X(0) + 3 * qp.Z(0))

    result = circuit()
    np.testing.assert_allclose(result, [np.sin(0.7), 2 * np.sin(0.7) + 3 * np.cos(0.7)], atol=0.001)
    assert ionq_backend[0]["type"] == "ionq.multi-circuit.v1"


@pytest.mark.parametrize("observable", [qp.X(0), qp.Y(0), qp.Hadamard(0), qp.X(0) @ qp.Y(1)])
def test_preprocessed_measurements_execute_in_computational_basis(ionq_backend, observable):
    """Prepared operations include all rotations and execute with diagonal measurements."""
    device = QPUDevice(2)
    tape = QuantumScript([qp.RY(0.4, 0), qp.RX(0.7, 1)], [qp.expval(observable)], shots=10000)
    program = device.preprocess_transforms()
    prepared, postprocess = program((tape,))
    expected = qp.devices.DefaultQubit().execute(tape.copy(shots=None))

    assert prepared[0].diagonalizing_gates == []
    np.testing.assert_allclose(postprocess(device.execute(prepared))[0], expected, atol=0.001)
    assert len(ionq_backend[0]["input"]["circuit"]) == len(prepared[0].operations)
    # Preparing a circuit preserves the caller's operations and observable.
    assert len(tape.operations) == 2
    assert tape.measurements[0].obs is observable


def test_invalid_batch_fails_before_any_submission(ionq_backend):
    """Validation of the full batch happens before an otherwise valid circuit can execute."""
    device = SimulatorDevice(1)
    valid = QuantumScript([qp.X(0)], [qp.probs(wires=0)], shots=5)
    analytic = valid.copy(shots=None)
    with pytest.raises(qp.exceptions.DeviceError, match="does not support analytic"):
        qp.execute((valid, analytic), device)
    assert ionq_backend == []


def test_parameter_shift_gradient(ionq_backend):
    """QNode differentiation uses transforms when device derivatives are unavailable."""
    device = QPUDevice(1)

    @qp.set_shots(10000)
    @qp.qnode(device, diff_method="parameter-shift")
    def circuit(angle):
        qp.RX(angle, 0)
        return qp.expval(qp.Z(0))

    angle = qp.numpy.array(0.7, requires_grad=True)
    assert qp.grad(circuit)(angle) == pytest.approx(-np.sin(0.7), abs=0.001)


def test_broadcasting(ionq_backend):
    """Broadcasted parameters expand to separate IonQ circuits."""
    tape = QuantumScript([qp.RX(np.array([0.0, np.pi]), 0)], [qp.expval(qp.Z(0))], shots=3)
    (result,) = qp.execute((tape,), SimulatorDevice(1))
    np.testing.assert_array_equal(result, [1, -1])
    assert len(ionq_backend[0]["input"]["circuits"]) == 2


def test_mixed_shots_preserve_result_order_and_tracker(ionq_backend):
    """Different shot counts use separate jobs without reordering results."""
    device = SimulatorDevice(wires=[2, 5])
    tapes = (
        QuantumScript([qp.X(2)], [qp.sample(wires=[5, 2])], shots=2),
        QuantumScript([qp.X(5)], [qp.sample(wires=[5, 2])], shots=5),
        QuantumScript([qp.X(5)], [qp.sample(wires=[5, 2])], shots=2),
    )
    with qp.Tracker(device) as tracker:
        results = qp.execute(tapes, device)
    for result, shots, state in zip(results, [2, 5, 2], [[0, 1], [1, 0], [1, 0]]):
        np.testing.assert_array_equal(result, np.tile(state, (shots, 1)))
    assert [job["shots"] for job in ionq_backend] == [2, 5]
    assert tracker.totals["executions"] == 3
    assert tracker.totals["shots"] == 9
    assert tracker.totals["batches"] == 1
    assert tracker.totals["simulations"] == 3
    assert tracker.history["executions"] == [1, 1, 1]
    assert tracker.history["shots"] == [2, 5, 2]
    for recorded, result in zip(tracker.history["results"], results):
        np.testing.assert_array_equal(recorded, result)
    assert device.shots.total_shots is None


@pytest.mark.parametrize("device_class", [SimulatorDevice, QPUDevice])
@pytest.mark.parametrize("memory", [False, True])
def test_execution_results_remain_local(monkeypatch, device_class, memory):
    """Batches and later executions do not retain or overwrite circuit results."""
    kwargs = {"noise_model": "aria-1"} if device_class is SimulatorDevice and memory else {}
    device = device_class(wires=["a", "b"], memory=memory, **kwargs)
    first_result = np.tile([1, 0], (2, 1)) if memory else {"1": 1.0}
    second_result = np.tile([0, 1], (2, 1)) if memory else {"2": 1.0}
    later_result = np.tile([1, 1], (3, 1)) if memory else {"3": 1.0}
    submissions = iter([[first_result, second_result], RuntimeError("Job failed"), [later_result]])

    def submit(device, payload):
        result = next(submissions)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(IonQDevice, "_submit_job", submit)
    original_state = vars(device).copy()
    tapes = [
        QuantumScript([qp.X("a")], [qp.sample(wires=["b", "a"])], shots=2),
        QuantumScript([qp.X("b")], [qp.sample(wires=["b", "a"])], shots=2),
    ]
    results = device.execute(tapes)
    with pytest.raises(RuntimeError, match="Job failed"):
        device.execute(tapes[0])
    later = device.execute(tapes[0].copy(shots=3))

    np.testing.assert_array_equal(results[0], np.tile([0, 1], (2, 1)))
    np.testing.assert_array_equal(results[1], np.tile([1, 0], (2, 1)))
    np.testing.assert_array_equal(later, np.ones((3, 2), dtype=int))
    assert vars(device) == original_state


@pytest.mark.parametrize("multiple_measurements", [False, True])
def test_shot_vector_shapes(ionq_backend, multiple_measurements):
    """Shot partitions, measurement tuples, and single-shot sample axes are preserved."""
    measurements = [qp.sample(wires=[0, 1])]
    if multiple_measurements:
        measurements.append(qp.counts(wires=[0, 1], all_outcomes=True))
    tape = QuantumScript([qp.X(0)], measurements, shots=[1, (3, 2)])
    device = QPUDevice(2)
    with qp.Tracker(device) as tracker:
        result = device.execute(tape)
    assert tracker.totals["batches"] == 1
    assert tracker.totals["executions"] == 1
    assert tracker.totals["simulations"] == 1
    assert tracker.totals["shots"] == 7
    assert len(result) == 3
    for partition, shots in zip(result, [1, 3, 3]):
        samples = partition[0] if multiple_measurements else partition
        np.testing.assert_array_equal(samples, np.tile([1, 0], (shots, 1)))
        if multiple_measurements:
            assert partition[1] == {"00": 0, "01": 0, "10": shots, "11": 0}
    assert ionq_backend[0]["shots"] == 7


def test_probabilities_and_wire_order(ionq_backend):
    """Histogram marginals respect requested wire order, including wire zero."""
    device = SimulatorDevice(3)
    tape = QuantumScript([qp.X(0)], [qp.probs(wires=[2, 0]), qp.probs(wires=0)], shots=2)
    joint, marginal = device.execute(tape)
    np.testing.assert_array_equal(joint, [0, 1, 0, 0])
    np.testing.assert_array_equal(marginal, [0, 1])


def test_memory_shot_vector(monkeypatch):
    """Shotwise results are partitioned in API order for every measurement."""

    def submit(device, payload):
        return [np.array([[1, 0], [0, 1], [1, 1], [0, 0]])]

    monkeypatch.setattr(IonQDevice, "_submit_job", submit)
    device = SimulatorDevice(2, noise_model="aria-1", memory=True)
    tape = QuantumScript([qp.X(0)], [qp.probs(wires=[1, 0])], shots=[1, 3])
    first, second = device.execute(tape)
    np.testing.assert_array_equal(first, [0, 1, 0, 0])
    np.testing.assert_allclose(second, [1 / 3, 0, 1 / 3, 1 / 3])


def test_native_gates_survive_preprocessing(submitted_jobs):
    """Native operations are sent unchanged through the modern execution workflow."""
    device = SimulatorDevice(2, gateset="native", dry_run=True)
    tape = QuantumScript(
        [GPI(0.1, 0), GPI2(0.2, 1), MS(0.3, 0.4, wires=[0, 1])], [qp.probs(wires=[0, 1])], shots=3
    )
    assert qp.execute((tape,), device) == ([],)
    assert [gate["gate"] for gate in submitted_jobs[-1]["input"]["circuit"]] == [
        "gpi",
        "gpi2",
        "ms",
    ]


def test_mid_circuit_qnode_uses_qasm3(submitted_jobs):
    """A terminal measurement after a reset follows the QASM 3 execution path."""
    device = SimulatorDevice(1, dry_run=True)

    @qp.set_shots(5)
    @qp.qnode(device)
    def circuit():
        qp.H(0)
        qp.measure(0, reset=True)
        return qp.expval(qp.X(0))

    assert circuit() == []
    assert submitted_jobs[-1]["type"] == "ionq.qasm3.v1"
    assert submitted_jobs[-1]["shots"] == 5
    assert submitted_jobs[-1]["input"]["data"].count("reset q[0]") == 1
    assert submitted_jobs[-1]["input"]["data"].rfind("ry(") > submitted_jobs[-1]["input"][
        "data"
    ].rfind("reset q[0]")


def test_invalid_circuits_fail_before_submission(monkeypatch):
    """Unsupported shots, measurements, observables, and wires fail in preprocessing."""

    def unexpected_submit(self, payload):
        pytest.fail("An invalid circuit was submitted")

    monkeypatch.setattr(IonQDevice, "_submit_job", unexpected_submit)
    device = SimulatorDevice(1)
    cases = [
        (
            QuantumScript([qp.X(0)], [qp.probs(wires=0)]),
            qp.exceptions.DeviceError,
            "does not support analytic",
        ),
        (
            QuantumScript([qp.X(0)], [qp.state()], shots=2),
            qp.exceptions.DeviceError,
            "not accepted",
        ),
        (
            QuantumScript([], [qp.expval(qp.Hermitian(np.eye(2), 0))], shots=2),
            qp.exceptions.DeviceError,
            "not supported",
        ),
        (QuantumScript([qp.X(1)], [qp.probs(wires=0)], shots=2), qp.exceptions.WireError, "wires"),
    ]
    for tape, exception, message in cases:
        with pytest.raises(exception, match=message):
            qp.execute((tape,), device)


def test_qpu_sample_count_matches_shots(monkeypatch):
    """Rounding histogram probabilities cannot change the requested sample count."""
    monkeypatch.setattr(
        IonQDevice,
        "_submit_job",
        lambda self, payload: [{"0": 0.26, "1": 0.26, "2": 0.26, "3": 0.22}],
    )
    device = QPUDevice(2)
    tape = QuantumScript([qp.X(0)], [qp.sample(wires=[0, 1])], shots=2)
    assert device.execute(tape).shape == (2, 2)


@pytest.mark.parametrize("device_class", [IonQDevice, SimulatorDevice, QPUDevice])
def test_constructor_rejects_shots(device_class):
    """Shots are configured on circuits rather than device constructors."""
    with pytest.raises(TypeError, match="unexpected keyword argument 'shots'"):
        device_class(1, shots=100)


@pytest.mark.parametrize("mode", ["postselection", "conditional", "return_value"])
def test_mid_circuit_restrictions(mode):
    """Unsupported MCM features fail before serialization or submission."""
    with qp.queuing.AnnotatedQueue() as queue:
        value = qp.measure(0, postselect=0 if mode == "postselection" else None)
        if mode == "conditional":
            qp.cond(value, qp.X)(1)
        if mode == "return_value":
            qp.sample(value)
        else:
            qp.probs(wires=0)
    tape = QuantumScript.from_queue(queue, shots=5)
    program = SimulatorDevice(2).preprocess_transforms()
    messages = {
        "postselection": "postselection",
        "conditional": "qp.cond",
        "return_value": "measurement values",
    }
    exception = NotImplementedError if mode == "postselection" else qp.exceptions.DeviceError
    with pytest.raises(exception, match=messages[mode]):
        program((tape,))


def test_deferred_conditionals(ionq_backend):
    """Explicit deferred measurement support turns conditionals into controlled gates."""
    device = SimulatorDevice(2)

    @qp.set_shots(5)
    @qp.qnode(device, mcm_method="deferred")
    def circuit():
        qp.X(0)
        value = qp.measure(0)
        qp.cond(value, qp.X)(1)
        return qp.probs(wires=1)

    np.testing.assert_array_equal(circuit(), [0, 1])
    assert ionq_backend[0]["type"] == "ionq.circuit.v1"


def test_preprocess_config_postselection_warning(ionq_backend):
    """Preprocessing warns about unsupported options before the prepared circuit executes."""
    device = SimulatorDevice(1)
    config = ExecutionConfig(mcm_config=MCMConfig(postselect_mode="hw-like"))
    tape = QuantumScript([qp.X(0)], [qp.expval(qp.Z(0))], shots=3)
    with pytest.warns(UserWarning, match="'postselect_mode' is ignored"):
        program = device.preprocess_transforms(config)
    prepared, postprocess = program((tape,))
    assert postprocess(device.execute(prepared, config)) == (-1,)


@pytest.mark.parametrize("mcm_method", [None, "deferred", "device"])
def test_setup_execution_config_preserves_options(mcm_method):
    """Configuration setup preserves transform gradients and supported MCM options."""
    device = SimulatorDevice(2)
    config = ExecutionConfig(
        gradient_method="parameter-shift",
        grad_on_execution=False,
        use_device_gradient=False,
        mcm_config=MCMConfig(mcm_method=mcm_method),
    )
    original_config = deepcopy(config)
    circuit = QuantumScript([qp.X(0)], [qp.probs(wires=0)], shots=5)

    resolved_config = device.setup_execution_config(config, circuit)

    expected_config = replace(
        original_config, mcm_config=MCMConfig(mcm_method=mcm_method or "device")
    )
    assert resolved_config == expected_config
    assert config == original_config


@pytest.mark.parametrize("mcm_method", ["one-shot", "single-branch-statistics"])
def test_setup_execution_config_rejects_unsupported_mcm_method(mcm_method):
    """Unsupported MCM execution methods fail during configuration setup."""
    config = ExecutionConfig(mcm_config=MCMConfig(mcm_method=mcm_method))
    circuit = QuantumScript([qp.X(0)], [qp.probs(wires=0)], shots=5)

    with pytest.raises(qp.exceptions.QuantumFunctionError, match=f"{mcm_method}.*unsupported"):
        SimulatorDevice(1).setup_execution_config(config, circuit)


@pytest.mark.parametrize("gateset", ["qis", "native"])
def test_capabilities_select_gate_set(gateset):
    """Each device keeps the capabilities of its selected gate set."""
    device = SimulatorDevice(2, gateset=gateset)
    other_gateset = "native" if gateset == "qis" else "qis"
    other_device = SimulatorDevice(2, gateset=other_gateset)

    assert device.capabilities.supports_operation(qp.RX(0.1, 0)) == (gateset == "qis")
    assert device.capabilities.supports_operation(GPI(0.1, 0)) == (gateset == "native")
    assert other_device.capabilities.supports_operation(qp.RX(0.1, 0)) == (gateset == "native")
    assert other_device.capabilities.supports_operation(GPI(0.1, 0)) == (gateset == "qis")
    assert device.capabilities.filter(finite_shots=False).measurement_processes == {}


def test_capabilities_are_independent_per_instance():
    """Customizing one device's capabilities does not affect other instances."""
    device = SimulatorDevice(1, gateset="native")
    device.capabilities.operations.pop("GPI")
    assert SimulatorDevice(1, gateset="native").capabilities.supports_operation("GPI")
    assert IonQDevice.capabilities.supports_operation("GPI")


def test_overlapping_observables_are_diagonalized_once(ionq_backend):
    """Capabilities request shared basis rotations for overlapping observables."""
    device = QPUDevice(2)
    tape = QuantumScript(
        [qp.RY(0.4, 0), qp.RY(0.7, 1)],
        [qp.expval(qp.X(0)), qp.expval(qp.X(0) @ qp.X(1))],
        shots=10000,
    )

    (result,) = qp.execute((tape,), device)

    np.testing.assert_allclose(result, [np.sin(0.4), np.sin(0.4) * np.sin(0.7)], atol=0.001)
    assert len(ionq_backend) == 1
    assert ionq_backend[0]["type"] == "ionq.circuit.v1"
