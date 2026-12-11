# Copyright 2019-2021 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
This module contains the device class for constructing IonQ devices for PennyLane.
"""

# pylint: disable=too-many-arguments

import inspect
import logging
import warnings
from time import sleep

import numpy as np
from pennylane2 import SparseHamiltonian, pauli_decompose
from pennylane2.core import CompilePipeline, QuantumScript, SampleMeasurement, transform
from pennylane2.devices import Device, ExecutionConfig
from pennylane2.devices.preprocess import (
    decompose,
    validate_device_wires,
    validate_measurements,
    validate_observables,
)
from pennylane2.measurements import ProbabilityMP
from pennylane2.ops import Identity, MidMeasure, PauliX, PauliY, PauliZ
from pennylane2.ops.op_math import Conditional, Exp, LinearCombination, Prod, SProd, Sum
from pennylane2.resource import resources_from_tape
from pennylane2.transforms import (
    broadcast_expand,
    defer_measurements,
    diagonalize_measurements,
    split_non_commuting,
)
from pennylane2.wires import Wires

from .api_client import Job, JobExecutionError, ResultsTypes
from .exceptions import (
    CircuitIndexNotSetException,
    ComplexEvolutionCoefficientsNotSupported,
    NotSupportedEvolutionInstance,
    OperatorNotSupportedInEvolutionGateGenerator,
)
from .qasm3 import operations_to_qasm3

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_qis_operation_map = {
    # native PennyLane operations also native to IonQ
    "PauliX": "x",
    "PauliY": "y",
    "PauliZ": "z",
    "Hadamard": "h",
    "CNOT": "cnot",
    # IonQ expresses multi-controlled gates with a list of controls
    "Toffoli": "x",
    "Evolution": "pauliexp",
    "SWAP": "swap",
    "RX": "rx",
    "RY": "ry",
    "RZ": "rz",
    "S": "s",
    "Adjoint(S)": "si",
    "T": "t",
    "Adjoint(T)": "ti",
    "SX": "v",
    "Adjoint(SX)": "vi",
    # Ising gates defined in this plugin for IonQ hardware
    "XX": "xx",
    "YY": "yy",
    "ZZ": "zz",
    # PennyLane native Ising gates (equivalent to plugin gates above)
    "IsingXX": "xx",
    "IsingYY": "yy",
    "IsingZZ": "zz",
}

_native_operation_map = {
    "GPI": "gpi",
    "GPI2": "gpi2",
    "MS": "ms",
}

_GATESET_OPS = {
    "native": _native_operation_map,
    "qis": _qis_operation_map,
}

PAULI_MAP = {"PauliX": "X", "PauliY": "Y", "PauliZ": "Z", "Identity": "I"}

NO_ANALYTIC_MSG = "The ionq device does not support analytic expectation values."

NO_RESULTS_MSG = "No results are available. Execute a circuit on the device first."

NO_CONDITIONAL_MSG = (
    "Classically controlled operations (qp.cond) are not supported by the "
    "IonQ device. Apply qp.defer_measurements to the circuit (or use "
    'mcm_method="deferred") to convert conditionals to controlled gates.'
)


def circuit_requires_qasm3(circuit):
    """Whether a circuit must be submitted as an ``ionq.qasm3.v1`` job.

    True for circuits containing a mid-circuit measurement (including
    measurements with reset); these are not expressible as a flat
    ``ionq.circuit.v1`` gate list and are submitted as an OpenQASM 3
    program instead.

    Args:
        circuit (QuantumTape or Iterable[Operation]): a tape, or its operations

    Returns:
        bool: whether the qasm3 submission path is required

    Raises:
        ValueError: if the circuit contains a classically controlled
            operation (``qp.cond``), which is not supported
    """
    operations = list(getattr(circuit, "operations", circuit))
    if any(isinstance(operation, Conditional) for operation in operations):
        raise ValueError(NO_CONDITIONAL_MSG)
    return any(isinstance(operation, MidMeasure) for operation in operations)


@transform
def _validate_circuit(circuit):
    """Reject unsupported execution modes before submitting a job."""
    if not circuit.shots:
        raise ValueError(NO_ANALYTIC_MSG)
    circuit_requires_qasm3(circuit)
    for operation in circuit.operations:
        if isinstance(operation, MidMeasure) and operation.postselect is not None:
            raise NotImplementedError(
                "Mid-circuit measurement with postselection is not supported on IonQ hardware."
            )
    if any(measurement.mv is not None for measurement in circuit.measurements):
        raise ValueError("IonQ does not support returning mid-circuit measurement values.")
    return (circuit,), lambda results: results[0]


class IonQDevice(Device):
    r"""IonQ device for PennyLane.

    Set finite shots on the QNode with ``qp.set_shots`` or on each input script.

    Args:
        wires (int or Iterable[Number, str]]): Number of wires to initialize the device with,
            or iterable that contains unique labels for the subsystems as numbers (i.e., ``[-1, 0, 2]``)
            or strings (``['ancilla', 'q1', 'q2']``).

            .. note::

                Custom wire labels (e.g., strings or non-consecutive integers) are used for user convenience only.
                They have no effect on the transpilation process or the final qubit layout on the hardware.

    Kwargs:
        target (str): the target device, either ``"simulator"`` or ``"qpu"``. Defaults to ``simulator``.
        gateset (str): the target gateset, either ``"qis"`` or ``"native"``. Defaults to ``qis``.
        job_name (str | None): Optional job name. Defaults to None.
        api_key (str): The IonQ API key. If not provided, the environment
            variable ``IONQ_API_KEY`` is used.
        compilation (dict | None): Settings for compilation when creating a job. Defaults to None.
            Example: ``{"opt": 0, "precision": "1E-3"}``. See
            `IonQ API Job Creation <https://docs.ionq.com/api-reference/v0.4/jobs/create-job>`_ for details.
        error_mitigation (dict | None): settings for error mitigation when creating a job. Defaults to None.
            Not available on all backends. Set by default on some hardware systems. See
            `IonQ API Job Creation <https://docs.ionq.com/api-reference/v0.4/jobs/create-job>`_  and
            `IonQ Debiasing and Sharpening <https://ionq.com/resources/debiasing-and-sharpening>`_ for details.
            Valid keys include: ``debiasing`` (bool).
        sharpen (bool): whether to use sharpening when accessing the results of an executed job. Defaults to None
            (no value passed at job retrieval). Will generally return more accurate results if your expected output
            distribution has peaks. See `IonQ Debiasing and Sharpening
            <https://ionq.com/resources/debiasing-and-sharpening>`_ for details.
        noise_model (str): the noise model to use for simulation. Only applies when ``target="simulator"``.
            Valid values are ``"ideal"``, ``"harmony"``, ``"aria-1"``, ``"aria-2"``, ``"forte-1"``,
            and ``"forte-enterprise-1"``. Defaults to None (ideal simulation). See
            `IonQ Simulation with Noise Models <https://docs.ionq.com/guides/simulation-with-noise-models>`_
            for details.
        noise_seed (int): seed for the noise model random number generator, for reproducible noisy
            simulation results. Must be an integer between 1 and 2\ :sup:`31` - 1. Only used when ``noise_model`` is set.
            Defaults to None (random seed).
        memory (bool): if True, use the shotwise measurement outcomes returned by the IonQ API as the
            device samples, instead of generating samples locally from the returned probabilities.
            Shotwise results are not available for ideal simulation. Defaults to False.
        dry_run (bool): If True, the job will be submitted by the API client but not processed remotely.
            Useful for obtaining cost estimates. Defaults to False.
        metadata (dict | None): optional metadata to attach to the job. Defaults to None.
        timeout (float): Request timeout in seconds. Defaults to None, which uses the
            ``APIClient`` default.
        max_retries (int): Maximum number of retries for retriable HTTP errors. Defaults to
            None, which uses the ``APIClient`` default.
        retry_delay (float): Base delay in seconds between retries (uses exponential backoff).
            Defaults to None, which uses the ``APIClient`` default.
    """

    # pylint: disable=too-many-instance-attributes
    name = "ionq"

    # QubitUnitary and the Hermitian observable are not supported.
    observables = {"PauliX", "PauliY", "PauliZ", "Hadamard", "Identity", "Prod"}

    # pylint: disable=too-many-arguments
    NOISE_MODELS = {
        "ideal",
        "harmony",
        "aria-1",
        "aria-2",
        "forte-1",
        "forte-enterprise-1",
    }

    def __init__(
        self,
        wires,
        *,
        target="simulator",
        gateset="qis",
        job_name=None,
        api_key=None,
        compilation=None,
        error_mitigation=None,
        sharpen=None,
        noise_model=None,
        noise_seed=None,
        memory=False,
        dry_run=False,
        metadata=None,
        timeout=None,
        max_retries=None,
        retry_delay=None,
    ):

        if noise_model is not None and noise_model not in self.NOISE_MODELS:
            raise ValueError(
                f"Invalid noise model '{noise_model}'. Valid options are: "
                f"{', '.join(sorted(self.NOISE_MODELS))}."
            )
        if noise_seed is not None and noise_model is None:
            raise ValueError("noise_seed requires noise_model to be set.")
        if noise_seed is not None:
            if (
                isinstance(noise_seed, bool)
                or not isinstance(noise_seed, int)
                or not 1 <= noise_seed <= 2**31 - 1
            ):
                raise ValueError(
                    f"noise_seed must be an integer between 1 and 2^31 - 1, got {noise_seed}."
                )
        if memory and target == "simulator" and noise_model in (None, "ideal"):
            warnings.warn(
                "Shotwise results are not available for ideal simulation; samples "
                "will be generated from the returned probabilities.",
                UserWarning,
            )
            memory = False

        super().__init__(wires=wires)
        self._current_circuit_index = None
        self.job_name = job_name
        self.target = target
        self.api_key = api_key
        self.gateset = gateset
        self.compilation = compilation
        self.error_mitigation = error_mitigation
        self.sharpen = sharpen
        self.noise_model = noise_model
        self.noise_seed = noise_seed
        self.memory = memory
        self.dry_run = dry_run
        self.metadata = metadata
        self._operation_map = _GATESET_OPS[gateset]
        self.histograms = []
        self.memory_results = None
        self._samples = None

        # API client configuration.
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self.reset()

    @property
    def num_wires(self):
        """Number of physical qubits allocated to this device."""
        return len(self.wires)

    def supports_observable(self, observable):
        """Whether an observable can be measured using the supported bases."""
        if isinstance(observable, (Prod, Sum, LinearCombination)):
            return all(self.supports_observable(op) for op in observable.operands)
        if isinstance(observable, SProd):
            return self.supports_observable(observable.base)
        return observable.name in self.observables

    def setup_execution_config(
        self, config: ExecutionConfig | None = None, circuit: QuantumScript | None = None
    ) -> ExecutionConfig:
        """Validate execution options and resolve the standard device configuration."""
        config = config or ExecutionConfig()
        mcm_method = config.mcm_config.mcm_method
        if mcm_method not in (None, "deferred"):
            raise ValueError(f"Mid-circuit measurement method {mcm_method!r} is not supported.")
        return super().setup_execution_config(config, circuit)

    def preprocess_transforms(
        self, execution_config: ExecutionConfig | None = None
    ) -> CompilePipeline:
        """Compile circuits into supported operations and compatible measurements."""
        execution_config = execution_config or self.setup_execution_config()
        program = CompilePipeline()
        if execution_config.mcm_config.mcm_method == "deferred":
            program.add_transform(defer_measurements, allow_postselect=False)
        program.add_transform(_validate_circuit)
        program.add_transform(validate_device_wires, wires=self.wires, name=self.name)
        program.add_transform(
            validate_measurements,
            sample_measurements=lambda measurement: isinstance(measurement, SampleMeasurement),
            name=self.name,
        )
        program.add_transform(
            validate_observables, stopping_condition=self.supports_observable, name=self.name
        )
        program.add_transform(split_non_commuting)
        program.add_transform(diagonalize_measurements)
        program.add_transform(
            decompose,
            target_gates=self.operations | {"Identity", "GlobalPhase", "Barrier"},
            stopping_condition=self.stopping_condition,
            skip_initial_state_prep=False,
            name=self.name,
        )
        program.add_transform(broadcast_expand)
        return program

    def reset(self, circuits_array_length=1):
        """Reset the device"""
        self._current_circuit_index = None
        self._samples = None
        self.histograms = []
        self.memory_results = None
        self.input = {
            "qubits": self.num_wires,
            "gateset": self.gateset,
        }
        if circuits_array_length > 1:
            self.input["circuits"] = [{"circuit": []} for _ in range(circuits_array_length)]
        else:
            self.input["circuit"] = []
        self.job = {
            "type": ("ionq.multi-circuit.v1" if circuits_array_length > 1 else "ionq.circuit.v1"),
            "input": self.input,
            "backend": self.target,
        }
        if self.job_name is not None:
            self.job["name"] = self.job_name
        if self.dry_run:
            self.job["dry_run"] = self.dry_run
        if self.noise_model is not None:
            noise = {"model": self.noise_model}
            if self.noise_seed is not None:
                noise["seed"] = self.noise_seed
            self.job["noise"] = noise
        if self.metadata is not None:
            self.job["metadata"] = self.metadata
        if self.compilation is not None:
            self.job["settings"] = {"compilation": self.compilation}
        if self.error_mitigation is not None:
            if "settings" not in self.job:
                self.job["settings"] = {}
            self.job["settings"]["error_mitigation"] = self.error_mitigation
        if self.job["backend"] == "qpu":
            self.job["backend"] = "qpu.aria-1"
            warnings.warn(
                "The ionq_qpu backend is deprecated. Defaulting to ionq_qpu.aria-1.",
                UserWarning,
                stacklevel=2,
            )

    def set_current_circuit_index(self, circuit_index):
        """Sets the index of the current circuit for which operations are applied upon.
        In case of multiple circuits being submitted via batch_execute method
        self._current_circuit_index tracks the index of the current circuit.
        """
        self._current_circuit_index = circuit_index

    def execute(self, circuits, execution_config=None):
        """Execute a script or batch, using the shots specified on each script.

        IonQ requires a common shot count for all circuits in one job. Circuits
        with different total shots are submitted in separate jobs, as are QASM 3
        circuits, which require single-circuit jobs. Results retain input order.
        """
        single_circuit = isinstance(circuits, QuantumScript)
        circuits = (circuits,) if single_circuit else tuple(circuits)
        if execution_config is not None:
            self._warn_postselect_mode(execution_config.mcm_config.postselect_mode)

        groups = {}
        for index, circuit in enumerate(circuits):
            _validate_circuit(circuit)
            qasm3_index = index if circuit_requires_qasm3(circuit) else None
            key = (circuit.shots.total_shots, qasm3_index)
            groups.setdefault(key, []).append((index, circuit))

        results = [None] * len(circuits)
        for group in groups.values():
            batch_results = self._execute_batch([circuit for _, circuit in group])
            for (index, _), result in zip(group, batch_results):
                results[index] = result
        return results[0] if single_circuit else tuple(results)

    @staticmethod
    def _warn_postselect_mode(postselect_mode):
        if postselect_mode is not None:
            warnings.warn(
                "'postselect_mode' is ignored: postselection is not supported on IonQ hardware.",
                UserWarning,
            )

    def batch_execute(self, circuits, postselect_mode=None):
        """Execute a batch through the Device interface, returning a list."""
        self._warn_postselect_mode(postselect_mode)
        return list(self.execute(circuits))

    def _execute_batch(self, circuits):
        """Submit one IonQ job and process each circuit's measurements."""
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Entry with args=(circuits=%s) called by=%s",
                circuits,
                "::L".join(
                    str(i) for i in inspect.getouterframes(inspect.currentframe(), 2)[1][1:3]
                ),
            )

        self.reset(circuits_array_length=len(circuits))
        self.job["shots"] = circuits[0].shots.total_shots

        for circuit_index, circuit in enumerate(circuits):
            rotations = circuit.diagonalizing_gates
            if circuit_requires_qasm3(circuit):
                self._apply_qasm3(list(circuit.operations) + rotations)
            else:
                self.batch_apply(
                    circuit.operations, rotations=rotations, circuit_index=circuit_index
                )

        self._submit_job()
        if self.dry_run:
            return [[] for _ in circuits]

        results = []
        try:
            for circuit_index, circuit in enumerate(circuits):
                self.set_current_circuit_index(circuit_index)
                self._samples = self.generate_samples(circuit.shots.total_shots)
                partitions = []
                for shot_range in circuit.shots.bins():
                    measurements = tuple(
                        (
                            self.probability(wires=measurement.wires)
                            if isinstance(measurement, ProbabilityMP)
                            and not circuit.shots.has_partitioned_shots
                            else measurement.process_samples(
                                self._samples, self.wires, shot_range=shot_range
                            )
                        )
                        for measurement in circuit.measurements
                    )
                    partitions.append(measurements[0] if len(measurements) == 1 else measurements)
                result = tuple(partitions) if circuit.shots.has_partitioned_shots else partitions[0]
                results.append(result)
        finally:
            self.set_current_circuit_index(None)
            self._samples = None

        if self.tracker.active:
            for circuit, result in zip(circuits, results):
                self.tracker.update(
                    executions=1,
                    shots=circuit.shots.total_shots,
                    results=result,
                    resources=resources_from_tape(circuit),
                )
            self.tracker.update(batches=1, batch_len=len(circuits))
            self.tracker.record()
        return results

    def batch_apply(self, operations, circuit_index, **kwargs):
        "Apply circuit operations when submitting for execution a batch of circuits."

        rotations = kwargs.pop("rotations", [])

        if len(operations) == 0 and len(rotations) == 0:
            warnings.warn("Circuit is empty. Empty circuits return failures. Submitting anyway.")

        for operation in operations:
            self._apply_operation(operation, circuit_index)

        # diagonalize observables
        for operation in rotations:
            self._apply_operation(operation, circuit_index)

    @property
    def operations(self):
        """Get the supported set of operations.

        Returns:
            set[str]: the set of PennyLane operation names the device supports
        """
        return set(self._operation_map.keys())

    @property
    def stopping_condition(self):
        """Callable: Returns the stopping condition for the device.

        Extends the default to accept mid-circuit measurements, which are
        submitted via the qasm3 path. Classically controlled operations
        (``qp.cond``) are also accepted here so that they reach the device
        intact and are rejected with a clear error instead of a failed
        decomposition.
        """

        def accepts_obj(obj):
            if isinstance(obj, MidMeasure):
                return True
            if isinstance(obj, Conditional):
                return accepts_obj(obj.base)
            return obj.name in self.operations | {"Identity", "GlobalPhase", "Barrier"}

        return accepts_obj

    def apply(self, operations, *, shots, **kwargs):
        """Submit operations and optional rotations with an explicit job shot count."""

        self.reset()
        self.job["shots"] = shots
        rotations = kwargs.pop("rotations", [])

        if len(operations) == 0 and len(rotations) == 0:
            warnings.warn("Circuit is empty. Empty circuits return failures. Submitting anyway.")

        if circuit_requires_qasm3(operations):
            self._apply_qasm3(list(operations) + list(rotations))
        else:
            for operation in operations:
                self._apply_operation(operation)

            # diagonalize observables
            for operation in rotations:
                self._apply_operation(operation)

        self._submit_job()

    def _apply_qasm3(self, operations):
        """Turns the job prepared by ``reset`` into an ``ionq.qasm3.v1`` job.

        Job-level fields (shots, name, noise, settings, metadata, ...) are kept;
        only the type and input are replaced.
        """
        self.input = {
            "qubits": self.num_wires,
            "data": operations_to_qasm3(operations, wires=self.wires, gateset=self.gateset),
        }
        self.job["type"] = "ionq.qasm3.v1"
        self.job["input"] = self.input

        settings = dict(self.job.get("settings") or {})
        compilation = dict(settings.get("compilation") or {})
        settings["compilation"] = compilation
        self.job["settings"] = settings

    def _apply_operation(self, operation, circuit_index=0):
        """Applies operations to the internal device state.

        Args:
            operation (.Operation): operation to apply on the device
            circuit_index: index of the circuit to apply operation to
        """
        if operation.name in {"Identity", "GlobalPhase", "Barrier"}:
            return
        wires = self.wires.indices(operation.wires)
        if operation.name == "Evolution":
            self._apply_evolution_operation(operation, circuit_index, wires)
        else:
            self._apply_simple_operation(operation, circuit_index, wires)

    def _append_gate(self, gate, circuit_index):
        """Appends a gate dict to the appropriate circuit in the input payload."""
        if "circuits" in self.input:
            self.input["circuits"][circuit_index]["circuit"].append(gate)
        else:
            self.input["circuit"].append(gate)

    def _apply_evolution_operation(self, operation, circuit_index, wires):
        """Applies Evolution operations to the internal device state.
        The number of steps argument for Evolution gate will be ignored even if provided because
        IonQ implements hardware-efficient approximate compilation schemes for pauliexp gates.
        """
        warnings.warn(
            "The 'num_steps' argument for the Evolution gate will be ignored. The API maps this "
            "gate to IonQ's 'pauliexp' gate, for which IonQ implements its own hardware-efficient "
            "approximate compilation schemes.",
            UserWarning,
        )
        name = operation.name
        terms, coefficients = self._decompose_evolution(operation, wires)
        terms, coefficients = self._remove_trivial_terms(terms, coefficients)
        if len(terms) > 0:
            gate = {"gate": self._operation_map[name]}
            gate["targets"] = wires
            gate["terms"] = terms
            # 1. Float conversion to prevent numpy types (np.float64) in the JSON payload.
            # 2. IonQ API expects positive time values for their `pauliexp` gate.
            gate["time"] = abs(float(operation.param))
            # 3. Add missing sign convention to coefficients by multiplying by -1.
            gate["coefficients"] = [
                np.sign(operation.param) * (-1) * float(v) for v in coefficients
            ]
            self._append_gate(gate, circuit_index)

    def _apply_simple_operation(self, operation, circuit_index, wires):
        """Applies regular operations (gates) to the internal device state."""
        name = operation.name
        params = operation.parameters
        gate = {"gate": self._operation_map[name]}
        if name == "Toffoli":
            gate["controls"] = wires[:2]
            gate["target"] = wires[2]
        elif len(wires) == 2:
            if name in {
                "SWAP",
                "XX",
                "YY",
                "ZZ",
                "IsingXX",
                "IsingYY",
                "IsingZZ",
                "MS",
            }:
                # these gates takes two targets
                gate["targets"] = wires
            else:
                gate["control"] = wires[0]
                gate["target"] = wires[1]
        else:
            gate["target"] = wires[0]

        if self.gateset == "native":
            if len(params) > 1:
                gate["phases"] = [float(v) for v in params[:2]]
                if len(params) > 2:
                    gate["angle"] = float(params[2])
            else:
                gate["phase"] = float(params[0])
        elif params:
            gate["rotation"] = float(params[0])
        self._append_gate(gate, circuit_index)

    def _remove_trivial_terms(self, terms, coefficients):
        """Removes all-identity (II..I) terms from the list of terms."""
        filtered = [(t, c) for t, c in zip(terms, coefficients) if "X" in t or "Y" in t or "Z" in t]
        if not filtered:
            return [], []
        terms, coefficients = zip(*filtered)
        return list(terms), list(coefficients)

    def _decompose_evolution(self, operation, wires: list[int]) -> tuple[list[str], list[float]]:
        """Decompose an Evolution gate's generator into IonQ Pauli terms and coefficients.

        Returns:
            tuple: (terms, coefficients) where terms is a list of Pauli strings
                and coefficients is a list of floats.
        """
        ops = None
        coefficients = None
        generator = operation.generator()

        if isinstance(generator, LinearCombination):
            ops = []
            coefficients = []
            coeffs = generator.coeffs.tolist()
            gen_ops = generator.ops
            for coeff, gen_op in zip(coeffs, gen_ops):
                scaled = coeff * gen_op
                if isinstance(gen_op, (Sum, Prod, PauliX, PauliY, PauliZ, Identity)):
                    c, o = scaled.terms()
                    coefficients.extend(c)
                    ops.extend(o)
                else:
                    op_wires = scaled.wires.tolist()
                    decomp = pauli_decompose(scaled.matrix(), wire_order=op_wires, pauli=False)
                    coefficients.extend(decomp.coeffs.tolist())
                    ops.extend(decomp.ops)
        elif isinstance(generator, SparseHamiltonian):
            decomp = pauli_decompose(generator.H.toarray(), wire_order=wires, pauli=False)
            ops = decomp.ops
            coefficients = decomp.coeffs.tolist()
        elif isinstance(generator, SProd):
            if isinstance(generator.base, (PauliX, PauliY, PauliZ, Identity)):
                ops = [generator.base]
                coefficients = [generator.scalar]
            elif isinstance(generator.base, (Sum, Prod)):
                base_coeffs, base_ops = generator.base.terms()
                coefficients = [generator.scalar * float(c) for c in base_coeffs]
                ops = base_ops
            elif isinstance(generator.base, Exp):
                decomp = pauli_decompose(generator.matrix(), wire_order=wires, pauli=False)
                ops = decomp.ops
                coefficients = decomp.coeffs.tolist()

        if ops is None:
            raise NotSupportedEvolutionInstance()

        if any(isinstance(c, complex) for c in coefficients):
            raise ComplexEvolutionCoefficientsNotSupported()

        terms = self._operations_to_ionq_pauli_names(ops, wires)
        return terms, coefficients

    def _operations_to_ionq_pauli_names(self, ops, wires) -> list[str]:
        """Converts a list of operations to a list of IonQ compatible Pauli matrix names."""

        def map_operand_to_term(operand):
            try:
                return PAULI_MAP[operand.name]
            except KeyError as exc:
                supported = ", ".join(PAULI_MAP.keys())
                raise KeyError(
                    f"Operand {operand.name} is not supported for Evolution gate. "
                    f"Supported operands: {supported}."
                ) from exc

        def join_terms(terms, wires):
            """Pennylane uses big-endian ordering, IonQ uses little-endian ordering."""
            big_endian_term = "".join(terms.get(wire, "I") for wire in wires)
            little_endian_term = big_endian_term[::-1]
            return little_endian_term

        ionq_terms = []
        for op in ops:
            terms = {}
            if isinstance(op, Prod):
                for operand in op.operands:
                    term_name = map_operand_to_term(operand)
                    term_wire = operand.wires[0]
                    terms[term_wire] = term_name
                ionq_terms.append(join_terms(terms, wires))
            elif isinstance(op, (PauliX, PauliY, PauliZ)):
                term_name = map_operand_to_term(op)
                term_wire = op.wires[0]
                terms[term_wire] = term_name
                ionq_terms.append(join_terms(terms, wires))
            elif isinstance(op, Identity):
                ionq_terms.append(join_terms(terms, wires))
            else:
                raise OperatorNotSupportedInEvolutionGateGenerator(
                    f"Unsupported operator in generator of Evolution gate: {op}"
                )
        return ionq_terms

    def _submit_job(self):
        job = Job(
            api_key=self.api_key,
            timeout=self.timeout,
            max_retries=self.max_retries,
            retry_delay=self.retry_delay,
        )

        # send job for execution
        job.manager.create(**self.job)

        if self.dry_run:
            return

        # retrieve results
        while not job.is_complete:
            sleep(0.01)
            job.reload()
            if job.is_failed:
                raise JobExecutionError("Job failed")

        params = {} if self.sharpen is None else {"sharpen": self.sharpen}

        if self.memory:
            # Shotwise outputs using memory
            if self.job.get("type") == "ionq.multi-circuit.v1":
                # Multi-circuit job shots:
                # ------------------------
                # Parent job only carries aggregated probabilities;
                # Results are keyed by child job ID. Each child job advertises
                # its own shotwise results URL so store these IDs.
                child_ids = job.data.value.keys()
                job_ids = list(child_ids)
            else:
                job_ids = [job.id.value]

            memory_results = []
            for job_id in job_ids:
                job.manager.get(resource_id=job_id, params=params, results_type=ResultsTypes.SHOTS)
                memory_results.append(self._shotwise_to_samples(job.data.value))
            self.memory_results = memory_results
        else:
            job.manager.get(
                resource_id=job.id.value, params=params, results_type=ResultsTypes.PROBS
            )

            # The returned job histogram is of the form
            # dict[str, float], and maps the computational basis
            # state (as a base-10 integer string) to the probability
            # as a floating point value between 0 and 1.
            # e.g., {"0": 0.413, "9": 0.111, "17": 0.476}
            some_inner_value = next(iter(job.data.value.values()))
            if isinstance(some_inner_value, dict):
                self.histograms = list(job.data.value.values())
            else:
                self.histograms = [job.data.value]

    def _shotwise_to_samples(self, raw_shots):
        """Convert IonQ API shotwise results into PennyLane binary samples.

        The API encodes each shot as a basis-state integer using little-endian
        ordering, like the histogram keys. The least significant bit corresponds
        to the first device wire.

        Args:
            raw_shots (list[str]): one little-endian basis-state integer per shot.

        Returns:
            array[int]: binary samples of shape ``(shots, num_wires)``.
        """
        basis_states = np.fromiter((int(s) for s in raw_shots), dtype=np.int64)
        return ((basis_states[:, None] >> np.arange(self.num_wires)) & 1).astype(int)

    def _current_circuit_results(self, results):
        """Select the entry of the current circuit from per-circuit results.

        Args:
            results (list): one results entry per submitted circuit, i.e.
                ``self.histograms`` or ``self.memory_results``.

        Returns:
            the entry belonging to ``self._current_circuit_index``

        Raises:
            ValueError: if no results are available
            CircuitIndexNotSetException: if several circuits were submitted but no
                circuit index is set
        """
        if not results:
            raise ValueError(NO_RESULTS_MSG)

        if self._current_circuit_index is None and len(results) > 1:
            raise CircuitIndexNotSetException()

        return results[self._current_circuit_index or 0]

    @property
    def prob(self):
        """array[float]: Array of computational basis state probabilities
        computed from the histogram returned by the API. Returns ``None`` if no
        histogram is available, i.e., if no job has been submitted or if the
        device uses shotwise results (``memory=True``).
        """
        histogram = self._current_circuit_results(self.histograms)

        # The IonQ API returns basis states using little-endian ordering.
        # Here, we rearrange the states to match the big-endian ordering
        # expected by PennyLane.
        basis_states = (int(bin(int(k))[2:].rjust(self.num_wires, "0")[::-1], 2) for k in histogram)
        idx = np.fromiter(basis_states, dtype=int)

        # convert the sparse probs into a probability array
        prob_array = np.zeros([2**self.num_wires])

        # histogram values don't always perfectly sum to exactly one
        histogram_values = histogram.values()
        norm = sum(histogram_values)
        prob_array[idx] = np.fromiter(histogram_values, float) / norm

        return prob_array

    def probability(self, wires=None, shot_range=None, bin_size=None):
        """Return histogram probabilities, or estimates from shotwise results."""
        wires = self.wires if wires is None or len(Wires(wires)) == 0 else Wires(wires)
        if self.memory or shot_range is not None or bin_size is not None:
            if self._samples is None:
                raise ValueError(NO_RESULTS_MSG)
            return ProbabilityMP(wires=wires).process_samples(
                self._samples, self.wires, shot_range=shot_range, bin_size=bin_size
            )

        axes = self.wires.indices(wires)
        inactive = tuple(axis for axis in range(self.num_wires) if axis not in axes)
        probabilities = self.prob.reshape([2] * self.num_wires).sum(axis=inactive)
        return probabilities.transpose(np.argsort(np.argsort(axes))).reshape(-1)

    def generate_samples(self, shots):
        """Generate the requested number of samples, or use fetched shotwise results."""
        if self.memory:
            return self._current_circuit_results(self.memory_results)
        samples = np.random.choice(2**self.num_wires, size=shots, p=self.prob)
        return self._states_to_binary(samples)

    def _states_to_binary(self, states):
        """Convert big-endian basis states to rows in device wire order."""
        return ((states[:, None] >> np.arange(self.num_wires - 1, -1, -1)) & 1).astype(int)


class SimulatorDevice(IonQDevice):
    r"""Simulator device for IonQ.

    Args:
        wires (int or Iterable[Number, str]]): Number of wires to initialize the device with,
            or iterable that contains unique labels for the subsystems as numbers (i.e., ``[-1, 0, 2]``)
            or strings (``['ancilla', 'q1', 'q2']``).

            .. note::

                Custom wire labels (e.g., strings or non-consecutive integers) are used for user convenience only.
                They have no effect on the transpilation process or the final qubit layout on the hardware.

        gateset (str): the target gateset, either ``"qis"`` or ``"native"``. Defaults to ``qis``.
        api_key (str): The IonQ API key. If not provided, the environment
            variable ``IONQ_API_KEY`` is used.
        noise_model (str): the noise model to use for simulation. Valid values are ``"ideal"``,
            ``"harmony"``, ``"aria-1"``, ``"aria-2"``, ``"forte-1"``, and ``"forte-enterprise-1"``.
            Defaults to None (ideal simulation). See
            `IonQ Simulation with Noise Models <https://docs.ionq.com/guides/simulation-with-noise-models>`_
            for details.
        noise_seed (int): seed for the noise model random number generator, for reproducible noisy
            simulation results. Must be an integer between 1 and 2\ :sup:`31` - 1. Only used when ``noise_model`` is set.
            Defaults to None (random seed).
        memory (bool): if True, use the shotwise measurement outcomes returned by the IonQ API as the
            device samples, instead of generating samples locally from the returned probabilities.
            Shotwise results are not available for ideal simulation. Defaults to False.
        metadata (dict | None): optional metadata to attach to the job. Defaults to None.
        timeout (float): Request timeout in seconds. Defaults to None, which uses the
            ``APIClient`` default.
        max_retries (int): Maximum number of retries for retriable HTTP errors. Defaults to
            None, which uses the ``APIClient`` default.
        retry_delay (float): Base delay in seconds between retries (uses exponential backoff).
            Defaults to None, which uses the ``APIClient`` default.
    """

    name = "ionq.simulator"

    def __init__(
        self,
        wires,
        *,
        gateset="qis",
        job_name=None,
        compilation=None,
        api_key=None,
        noise_model=None,
        noise_seed=None,
        memory=False,
        dry_run=False,
        metadata=None,
        timeout=None,
        max_retries=None,
        retry_delay=None,
    ):
        super().__init__(
            wires=wires,
            target="simulator",
            gateset=gateset,
            job_name=job_name,
            api_key=api_key,
            compilation=compilation,
            noise_model=noise_model,
            noise_seed=noise_seed,
            memory=memory,
            dry_run=dry_run,
            metadata=metadata,
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )


class QPUDevice(IonQDevice):
    r"""QPU device for IonQ.

    Args:
        wires (int or Iterable[Number, str]]): Number of wires to initialize the device with,
            or iterable that contains unique labels for the subsystems as numbers (i.e., ``[-1, 0, 2]``)
            or strings (``['ancilla', 'q1', 'q2']``).

            .. note::

                Custom wire labels (e.g., strings or non-consecutive integers) are used for user convenience only.
                They have no effect on the transpilation process or the final qubit layout on the hardware.

        gateset (str): the target gateset, either ``"qis"`` or ``"native"``. Defaults to ``qis``.
        backend (str): Optional specifier for an IonQ backend. Can be ``"aria-1"``, ``"aria-2"``, etc.
            Default to ``aria-1``.
        api_key (str): The IonQ API key. If not provided, the environment
            variable ``IONQ_API_KEY`` is used.
        error_mitigation (dict | None): settings for error mitigation when creating a job. Defaults to None.
            Not available on all backends. Set by default on some hardware systems. See
            `IonQ API Job Creation <https://docs.ionq.com/api-reference/v0.4/jobs/create-job>`_  and
            `IonQ Debiasing and Sharpening <https://ionq.com/resources/debiasing-and-sharpening>`_ for details.
            Valid keys include: ``debiasing`` (bool).
        sharpen (bool): whether to use sharpening when accessing the results of an executed job.
            Defaults to None (no value passed at job retrieval). Will generally return more accurate results if
            your expected output distribution has peaks. See `IonQ Debiasing and Sharpening
            <https://ionq.com/resources/debiasing-and-sharpening>`_ for details.
        memory (bool): if True, use the shotwise measurement outcomes returned by the API as the
            device samples, instead of generating samples locally from the returned probabilities.
            Defaults to False.
        dry_run (bool): whether to run the job in dry run mode. Defaults to False.
        metadata (dict | None): optional metadata to attach to the job. Defaults to None.
        timeout (float): Request timeout in seconds. Defaults to None, which uses the
            ``APIClient`` default.
        max_retries (int): Maximum number of retries for retriable HTTP errors. Defaults to
            None, which uses the ``APIClient`` default.
        retry_delay (float): Base delay in seconds between retries (uses exponential backoff).
            Defaults to None, which uses the ``APIClient`` default.
    """

    name = "ionq.qpu"

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        wires,
        *,
        gateset="qis",
        job_name=None,
        backend="aria-1",
        compilation=None,
        error_mitigation=None,
        sharpen=None,
        api_key=None,
        memory=False,
        dry_run=False,
        metadata=None,
        timeout=None,
        max_retries=None,
        retry_delay=None,
    ):
        target = "qpu"
        self.backend = backend
        if self.backend is not None:
            target += "." + self.backend
        super().__init__(
            wires=wires,
            target=target,
            gateset=gateset,
            job_name=job_name,
            api_key=api_key,
            compilation=compilation,
            error_mitigation=error_mitigation,
            sharpen=sharpen,
            memory=memory,
            dry_run=dry_run,
            metadata=metadata,
            timeout=timeout,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )

    def generate_samples(self, shots):
        """Generate the requested number of samples from the QPU results.

        If ``memory=True``, the shotwise results retrieved from the API are used
        as the samples, in the order the shots were measured. Otherwise, samples
        are generated from the returned probabilities, and their order is not
        indicative of the order in which the experiments were done, but is instead
        controlled by a random shuffle (and hence set by numpy random seed).
        """
        if self.memory:
            return self._current_circuit_results(self.memory_results)

        number_of_states = 2**self.num_wires
        expected_counts = self.prob * shots
        counts = np.floor(expected_counts).astype(int)
        # Allocate rounding remainders so every shot partition has enough samples.
        remainder = shots - counts.sum()
        if remainder:
            counts[np.argsort(expected_counts - counts)[-remainder:]] += 1
        samples = np.repeat(np.arange(number_of_states), counts)
        np.random.shuffle(samples)
        return self._states_to_binary(samples)
