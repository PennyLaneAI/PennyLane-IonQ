# Copyright 2018 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests that plugin devices are accessible and integrate with PennyLane"""

import json
import logging
import warnings
import numpy as np
import pennylane2 as qp
import pytest
import requests

from conftest import device_names
from pennylane_ionq.api_client import JobExecutionError, ResourceManager, Job
from pennylane_ionq.device import (
    QPUDevice,
    IonQDevice,
    SimulatorDevice,
    CircuitIndexNotSetException,
    circuit_requires_qasm3,
)
from pennylane_ionq.ops import GPI, GPI2, MS, XX, YY, ZZ
from pennylane2.core import SampleMeasurement
from unittest import mock

FAKE_API_KEY = "ABC123"


class MockPOSTResponse:
    """Mock POST response for tests that need a response object with status_code."""

    def __init__(self, status_code=201, url=None, data=None, headers=None):
        self.status_code = status_code
        self.url = url
        self.data = data
        self.headers = headers

    def json(self):
        return {}


class TestDevice:
    """Tests for the IonQDevice class."""

    @pytest.mark.parametrize(
        "wires,histogram",
        [
            (1, {"0": 0.6, "1": 0.4}),
            (2, {"0": 0.1, "1": 0.2, "2": 0.3, "3": 0.4}),
            (4, {"0": 0.413, "6": 0.111, "15": 0.476}),
            (4, {"7": 0.413, "3": 0.111, "2": 0.476}),
        ],
    )
    def test_generate_samples_qpu_device(self, wires, histogram):
        """Test that the generate_samples method for QPUDevices shuffles the samples between calls."""

        dev = QPUDevice(wires, api_key=FAKE_API_KEY)
        dev.histograms = [histogram]

        sample1 = dev.generate_samples(1024)
        assert dev.histograms[0] == histogram  # make sure histogram is still the same
        sample2 = dev.generate_samples(1024)
        assert not np.all(sample1 == sample2)  # some rows are different

        unique_outcomes1 = np.unique(sample1, axis=0)
        unique_outcomes2 = np.unique(sample2, axis=0)
        assert np.all(unique_outcomes1 == unique_outcomes2)  # possible outcomes are the same

        sorted_outcomes1 = np.sort(sample1, axis=0)
        sorted_outcomes2 = np.sort(sample2, axis=0)
        assert np.all(sorted_outcomes1 == sorted_outcomes2)  # set of outcomes is the same


class TestDeviceIntegration:
    """Test the devices work correctly from the PennyLane frontend."""

    @pytest.mark.parametrize("d", device_names)
    def test_load_device(self, d):
        """Test that the device loads correctly"""
        dev = qp.device(d, wires=2)
        assert dev.num_wires == 2
        assert dev.shots.total_shots is None
        assert dev.name == d

    @pytest.mark.parametrize("d", device_names)
    def test_args(self, d):
        """Test that the device requires correct arguments"""
        with pytest.raises(TypeError, match="missing 1 required positional argument"):
            qp.device(d)

        # IonQ devices require finite shots on the QNode
        dev = qp.device(d, wires=1)

        # But the execution will raise error
        @qp.qnode(dev, shots=None)
        def circuit():
            """Reference QNode"""
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="does not support analytic"):
            circuit()

    def test_emptycircuit_warning(self, mocker):
        """Test warning raised on submission of an empty circuit."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0,))

        with pytest.warns(UserWarning, match=r"Circuit is empty."):
            dev.apply([], shots=1024)

    def test_failedcircuit(self, monkeypatch):
        monkeypatch.setattr(
            requests, "post",
            lambda url, timeout, data, headers: MockPOSTResponse(201, url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", False)
        monkeypatch.setattr(Job, "is_failed", True)

        dev = IonQDevice(wires=(0,), api_key="test")
        with pytest.raises(JobExecutionError):
            dev._submit_job()

    @pytest.mark.parametrize("shots", [100, 500, 8192])
    def test_shots(self, shots, monkeypatch, mocker, tol):
        """Test that shots are correctly specified when submitting a job to the API."""

        monkeypatch.setattr(
            requests, "post",
            lambda url, timeout, data, headers: MockPOSTResponse(201, url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", True)

        def fake_response(self, resource_id=None, params=None, results_type=None):
            """Return fake response data"""
            fake_json = {"0": 1}
            setattr(self.resource, "data", type("data", tuple(), {"value": fake_json})())

        monkeypatch.setattr(ResourceManager, "get", fake_response)

        dev = qp.device("ionq.simulator", wires=1, api_key="test")

        @qp.qnode(dev, shots=shots)
        def circuit():
            """Reference QNode"""
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(requests, "post")
        circuit()
        assert json.loads(spy.call_args[1]["data"])["shots"] == shots

    def test_dry_run_submit_job(self, monkeypatch, mocker):
        """Test that dry_run is correctly specified when submitting a job to the API."""

        monkeypatch.setattr(
            requests, "post", lambda url, timeout, data, headers: (url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", True)

        def fake_response(self, resource_id=None, params=None, results_type=None):
            """Return fake response data"""
            fake_json = {"0": 1}
            setattr(self.resource, "data", type("data", tuple(), {"value": fake_json})())

        monkeypatch.setattr(ResourceManager, "get", fake_response)

        dev = qp.device("ionq.simulator", wires=1, dry_run=True, api_key="test")

        @qp.qnode(dev, shots=1024)
        def circuit():
            """Reference QNode"""
            qp.Identity(wires=0)
            return qp.probs(wires=[0])

        spy = mocker.spy(requests, "post")
        circuit()

        assert json.loads(spy.call_args[1]["data"])["dry_run"] is True

    def test_dry_run_execute(self, requires_api):
        """Send a job with dry_run option set to true to the API."""

        dev = qp.device("ionq.simulator", wires=1, dry_run=True)

        @qp.qnode(dev, shots=1024)
        def circuit():
            qp.Identity(wires=0)
            return qp.probs(wires=[0])

        res = circuit()
        assert res == []

    def test_noise_submit_job(self, monkeypatch, mocker):
        """Test that noise is correctly specified when submitting a job to the API."""

        monkeypatch.setattr(
            requests, "post", lambda url, timeout, data, headers: (url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", True)

        def fake_response(self, resource_id=None, params=None, results_type=None):
            """Return fake response data"""
            fake_json = {"0": 1}
            setattr(self.resource, "data", type("data", tuple(), {"value": fake_json})())

        monkeypatch.setattr(ResourceManager, "get", fake_response)

        dev = qp.device(
            "ionq.simulator",
            wires=1,
            noise_model="ideal",
            noise_seed=7,
            api_key="test",
        )

        @qp.qnode(dev, shots=1024)
        def circuit():
            """Reference QNode"""
            qp.Identity(wires=0)
            return qp.probs(wires=[0])

        spy = mocker.spy(requests, "post")
        circuit()

        assert json.loads(spy.call_args[1]["data"])["noise"] == {
            "model": "ideal",
            "seed": 7,
        }

    def test_metadata_submit_job(self, monkeypatch, mocker):
        """Test that metadata is correctly specified when submitting a job to the API."""

        monkeypatch.setattr(
            requests, "post", lambda url, timeout, data, headers: (url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", True)

        def fake_response(self, resource_id=None, params=None, results_type=None):
            """Return fake response data"""
            fake_json = {"0": 1}
            setattr(self.resource, "data", type("data", tuple(), {"value": fake_json})())

        monkeypatch.setattr(ResourceManager, "get", fake_response)

        dev = qp.device(
            "ionq.simulator",
            wires=1,
            metadata={"key": "value"},
            api_key="test",
        )

        @qp.qnode(dev, shots=1024)
        def circuit():
            """Reference QNode"""
            qp.Identity(wires=0)
            return qp.probs(wires=[0])

        spy = mocker.spy(requests, "post")
        circuit()

        assert json.loads(spy.call_args[1]["data"])["metadata"] == {"key": "value"}

    def test_job_name_submit_job(self, monkeypatch, mocker):
        """Test that name is correctly specified when submitting a job to the API."""

        monkeypatch.setattr(
            requests, "post", lambda url, timeout, data, headers: (url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", True)

        def fake_response(self, resource_id=None, params=None, results_type=None):
            """Return fake response data"""
            fake_json = {"0": 1}
            setattr(self.resource, "data", type("data", tuple(), {"value": fake_json})())

        monkeypatch.setattr(ResourceManager, "get", fake_response)

        dev = qp.device("ionq.simulator", wires=1, job_name="test_name", api_key="test")

        @qp.qnode(dev, shots=1024)
        def circuit():
            """Reference QNode"""
            qp.Identity(wires=0)
            return qp.probs(wires=[0])

        spy = mocker.spy(requests, "post")
        circuit()

        assert json.loads(spy.call_args[1]["data"])["name"] == "test_name"

    @pytest.mark.parametrize("compilation", [None, {"opt": 0, "precision": "1E-3"}])
    def test_compilation(self, compilation, monkeypatch, mocker):
        """Test that compilation settings are properly handled when submitting a job to the API."""

        monkeypatch.setattr(
            requests, "post", lambda url, timeout, data, headers: (url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", True)

        def fake_response(self, resource_id=None, params=None, results_type=None):
            """Return fake response data"""
            fake_json = {"0": 1}
            setattr(self.resource, "data", type("data", tuple(), {"value": fake_json})())

        monkeypatch.setattr(ResourceManager, "get", fake_response)

        dev = qp.device(
            "ionq.qpu",
            wires=1,
            api_key="test",
            compilation=compilation,
        )

        @qp.qnode(dev, shots=5000)
        def circuit():
            """Reference QNode"""
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(requests, "post")
        circuit()
        if compilation is not None:
            assert json.loads(spy.call_args[1]["data"])["settings"]["compilation"] == compilation
        else:
            with pytest.raises(KeyError, match="settings"):
                json.loads(spy.call_args[1]["data"])["settings"]

    @pytest.mark.parametrize("error_mitigation", [None, {"debiasing": True}, {"debiasing": False}])
    def test_error_mitigation(self, error_mitigation, monkeypatch, mocker):
        """Test that error mitigation settings are properly handled when submitting a job to the API."""

        monkeypatch.setattr(
            requests, "post",
            lambda url, timeout, data, headers: MockPOSTResponse(201, url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", True)

        def fake_response(self, resource_id=None, params=None, results_type=None):
            """Return fake response data"""
            fake_json = {"0": 1}
            setattr(self.resource, "data", type("data", tuple(), {"value": fake_json})())

        monkeypatch.setattr(ResourceManager, "get", fake_response)

        dev = qp.device(
            "ionq.qpu",
            wires=1,
            api_key="test",
            error_mitigation=error_mitigation,
        )

        @qp.qnode(dev, shots=5000)
        def circuit():
            """Reference QNode"""
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(requests, "post")
        circuit()
        if error_mitigation is not None:
            assert (
                json.loads(spy.call_args[1]["data"])["settings"]["error_mitigation"]
                == error_mitigation
            )
        else:
            with pytest.raises(KeyError, match="settings"):
                json.loads(spy.call_args[1]["data"])["settings"]

    @pytest.mark.parametrize(
        "noise_model,noise_seed",
        [
            (None, None),
            ("ideal", None),
            ("aria-1", None),
            ("harmony", None),
            ("forte-1", 42),
            ("aria-2", 12345),
        ],
    )
    def test_noise_model(self, noise_model, noise_seed, monkeypatch, mocker):
        """Test that noise model parameters are correctly sent in the job payload."""

        monkeypatch.setattr(
            requests, "post", lambda url, timeout, data, headers: (url, data, headers)
        )
        monkeypatch.setattr(ResourceManager, "handle_response", lambda self, response: None)
        monkeypatch.setattr(Job, "is_complete", True)

        def fake_response(self, resource_id=None, params=None, results_type=None):
            """Return fake response data"""
            fake_json = {"0": 1}
            setattr(self.resource, "data", type("data", tuple(), {"value": fake_json})())

        monkeypatch.setattr(ResourceManager, "get", fake_response)

        dev = qp.device(
            "ionq.simulator",
            wires=1,
            api_key="test",
            noise_model=noise_model,
            noise_seed=noise_seed,
        )

        @qp.set_shots(5000)
        @qp.qnode(dev)
        def circuit():
            """Reference QNode"""
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliZ(0))

        spy = mocker.spy(requests, "post")
        circuit()
        payload = json.loads(spy.call_args[1]["data"])

        if noise_model is not None:
            assert payload["noise"]["model"] == noise_model
            if noise_seed is not None:
                assert payload["noise"]["seed"] == noise_seed
            else:
                assert "seed" not in payload["noise"]
        else:
            assert "noise" not in payload

    def test_noise_model_invalid(self):
        """Test that an invalid noise model raises ValueError."""
        with pytest.raises(ValueError, match="Invalid noise model"):
            qp.device("ionq.simulator", wires=1, api_key="test", noise_model="invalid")

    def test_noise_seed_invalid(self):
        """Test that an invalid noise seed raises ValueError."""
        with pytest.raises(ValueError, match="noise_seed must be an integer"):
            qp.device(
                "ionq.simulator", wires=1, api_key="test", noise_model="aria-1", noise_seed=0
            )
        with pytest.raises(ValueError, match="noise_seed must be an integer"):
            qp.device(
                "ionq.simulator", wires=1, api_key="test", noise_model="aria-1", noise_seed=-1
            )
        with pytest.raises(ValueError, match="noise_seed must be an integer"):
            qp.device(
                "ionq.simulator", wires=1, api_key="test", noise_model="aria-1", noise_seed=2**31
            )
        with pytest.raises(ValueError, match="noise_seed must be an integer"):
            qp.device(
                "ionq.simulator", wires=1, api_key="test", noise_model="aria-1", noise_seed=True
            )

    def test_noise_seed_without_model(self):
        """Test that noise_seed without noise_model raises ValueError."""
        with pytest.raises(ValueError, match="noise_seed requires noise_model"):
            qp.device("ionq.simulator", wires=1, api_key="test", noise_seed=42)

    @pytest.mark.parametrize("shots", [8192])
    def test_one_qubit_circuit(self, shots, requires_api, tol):
        """Test that devices provide correct result for a simple circuit"""
        dev = qp.device("ionq.simulator", wires=1)

        a = 0.543
        b = 0.123
        c = qp.numpy.array(0.987, requires_grad=False)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(x, y, z):
            """Reference QNode"""
            qp.BasisState(np.array([1]), wires=0)
            qp.Hadamard(wires=0)
            qp.Rot(x, y, z, wires=0)
            return qp.expval(qp.PauliZ(0))

        assert np.allclose(circuit(a, b, c), np.cos(a) * np.sin(b), **tol)

    @pytest.mark.parametrize("shots", [8192])
    def test_one_qubit_ordering(self, shots, requires_api, tol):
        """Test that probabilities are returned with the correct qubit ordering"""
        dev = qp.device("ionq.simulator", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            qp.PauliX(wires=1)
            return qp.probs(wires=[0, 1])

        res = circuit()
        assert np.allclose(res, np.array([0.0, 1.0, 0.0, 0.0]), **tol)

    @pytest.mark.parametrize("d", device_names)
    def test_probability_no_results_raises(self, d):
        """Test that computing probabilities raises a clear error if neither a
        histogram nor samples are available."""
        dev = qp.device(d, wires=1)
        with pytest.raises(ValueError, match="No results are available"):
            dev.probability()

    @pytest.mark.parametrize(
        "backend",
        [
            "aria-1",
            "aria-2",
            "forte-1",
            "forte-enterprise-1",
            "forte-enterprise-2",
            None,
        ],
    )
    def test_backend_initialization(self, backend):
        """Test that the device initializes with the correct backend."""
        dev = qp.device(
            "ionq.qpu",
            wires=2,
            backend=backend,
        )
        assert dev.backend == backend

    def test_recording_when_pennylane_tracker_active(self, requires_api):
        """Test recording device execution history via pennnylane tracker class."""
        dev = SimulatorDevice(wires=(0,), gateset="native")
        dev.tracker = qp.Tracker()
        dev.tracker.active = True
        dev.tracker.reset()
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        dev.batch_execute([tape1, tape1])
        assert dev.tracker.history["executions"] == [1, 1]
        assert dev.tracker.history["shots"] == [1024, 1024]
        assert dev.tracker.history["batches"] == [1]
        assert dev.tracker.history["batch_len"] == [2]
        assert len(dev.tracker.history["resources"]) == 2
        assert dev.tracker.history["resources"][0] == qp.resource.resources_from_tape(tape1)
        assert dev.tracker.history["resources"][1] == qp.resource.resources_from_tape(tape1)

    def test_not_recording_when_pennylane_tracker_not_active(self, requires_api):
        """Test recording device not executed when tracker is inactive."""
        dev = SimulatorDevice(wires=(0,), gateset="native")
        dev.tracker = qp.Tracker()
        dev.tracker.active = False
        dev.tracker.reset()
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        dev.batch_execute([tape1])
        assert dev.tracker.history == {}

    def test_warning_on_empty_circuit(self, requires_api):
        """Test warning are shown when circuit is empty."""
        dev = SimulatorDevice(wires=(0,), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with pytest.warns(
            UserWarning,
            match="Circuit is empty. Empty circuits return failures. Submitting anyway.",
        ):
            dev.batch_execute([tape1])

    @pytest.mark.parametrize("postselect_mode", ["hw-like", "fill-shots"])
    def test_batch_execute_postselect_mode_warns(self, monkeypatch, postselect_mode):
        """An explicitly set postselect_mode raises a UserWarning and is ignored."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = SimulatorDevice(wires=(0,), gateset="native", dry_run=True)
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with pytest.warns(UserWarning, match="'postselect_mode' is ignored"):
            dev.batch_execute([tape1], postselect_mode=postselect_mode)

    def test_batch_execute_postselect_mode_default_no_warning(self, monkeypatch):
        """The default postselect_mode=None does not warn."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = SimulatorDevice(wires=(0,), gateset="native", dry_run=True)
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dev.batch_execute([tape1])

    @mock.patch("logging.Logger.isEnabledFor", return_value=True)
    @mock.patch("logging.Logger.debug")
    def test_batch_execute_logging_when_enabled(
        self,
        mock_logging_debug_method,
        mock_logging_is_enabled_for_method,
        requires_api,
    ):
        """Test logging invoked in batch_execute method."""
        dev = SimulatorDevice(wires=(0,), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        dev.batch_execute([tape1])
        assert mock_logging_is_enabled_for_method.called
        assert mock_logging_is_enabled_for_method.call_args[0][0] == logging.DEBUG
        mock_logging_debug_method.assert_called()

    def test_batch_execute_probabilities_raises(self, requires_api):
        """Test invoking probability() method raises exception if circuit index not
        previously set when multiple circuits are submitted in one job.
        """
        dev = SimulatorDevice(wires=(0,), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0.5, wires=[0])
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        dev.batch_execute([tape1, tape1])
        with pytest.raises(
            CircuitIndexNotSetException,
            match="Because multiple circuits have been submitted in this job, the index of the circuit \
you want to access must be first set via the set_current_circuit_index device method.",
        ):
            dev.probability()

    def test_batch_execute_probabilities(self, requires_api):
        """Test batch_execute method when computing circuit probabilities."""
        dev = SimulatorDevice(wires=(0, 1, 2), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0.5, wires=[0])
            GPI2(0, wires=[1])
            MS(0, 0.5, wires=[1, 2])
            qp.probs(wires=[0, 1, 2])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            GPI2(0, wires=[0])
            GPI(0.5, wires=[1])
            MS(0, 0.5, wires=[1, 2])
            qp.probs(wires=[0, 1, 2])
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)
        results = dev.batch_execute([tape1, tape2])
        assert np.array_equal(results[0], [0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25])
        assert np.array_equal(results[1], [0.0, 0.25, 0.25, 0.0, 0.0, 0.25, 0.25, 0.0])
        dev.set_current_circuit_index(0)
        assert np.array_equal(
            dev.probability(),
            [0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25],
        )
        dev.set_current_circuit_index(1)
        assert np.array_equal(
            dev.probability(),
            [0.0, 0.25, 0.25, 0.0, 0.0, 0.25, 0.25, 0.0],
        )

    def test_batch_execute_probabilities_with_shot_vector(self, requires_api):
        """Test batch_execute method with shot vector."""
        dev = SimulatorDevice(wires=(0, 1, 2), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=[(1, 3)])
        results = dev.batch_execute([tape1])
        assert len(results[0]) == 3

    def test_batch_execute_variance(self, requires_api):
        """Test batch_execute method when computing variance of an observable."""
        dev = SimulatorDevice(wires=(0,), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.var(qp.PauliZ(0))
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            GPI2(0, wires=[0])
            qp.var(qp.PauliZ(0))
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)
        results = dev.batch_execute([tape1, tape2])
        assert results[0] == pytest.approx(0, abs=0.01)
        assert results[1] == pytest.approx(1, abs=0.01)

    def test_batch_execute_expectation_value(self, requires_api):
        """Test batch_execute method when computing expectation value of an observable."""
        dev = SimulatorDevice(wires=(0,), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.expval(qp.PauliZ(0))
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            GPI2(0, wires=[0])
            qp.expval(qp.PauliZ(0))
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)
        results = dev.batch_execute([tape1, tape2])
        assert results[0] == pytest.approx(-1, abs=0.1)
        assert results[1] == pytest.approx(0, abs=0.1)

    def test_batch_execute_expectation_value_with_diagonalization_rotations(self, requires_api):
        """Test batch_execute method when computing expectation value of an
        observable that requires rotations for diagonalization."""
        dev = SimulatorDevice(wires=(0,), gateset="qis")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            qp.Hadamard(0)
            qp.expval(qp.PauliX(0))
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            qp.expval(qp.PauliX(0))
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)
        results = dev.batch_execute([tape1, tape2])
        assert results[0] == pytest.approx(1, abs=0.1)
        assert results[1] == pytest.approx(0, abs=0.1)

    def test_batch_execute_invoking_prob_property_raises(self, requires_api):
        """Test invoking prob device property raises exception if circuit index not
        previously set when multiple circuits are submitted in one job.
        """
        dev = SimulatorDevice(wires=(0,), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.probs(wires=[0])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            GPI2(0, wires=[0])
            qp.probs(wires=[0])
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)
        dev.batch_execute([tape1, tape2])
        with pytest.raises(
            CircuitIndexNotSetException,
            match="Because multiple circuits have been submitted in this job, the index of the circuit \
you want to access must be first set via the set_current_circuit_index device method.",
        ):
            dev.prob

    def test_batch_execute_prob_property(self, requires_api):
        """Test batch_execute method with invoking invoking prob device property."""
        dev = SimulatorDevice(wires=(0,), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.sample(qp.PauliZ(0))
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            GPI2(0, wires=[0])
            qp.sample(qp.PauliZ(0))
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)
        dev.batch_execute([tape1, tape2])
        dev.set_current_circuit_index(0)
        prob0 = dev.prob
        dev.set_current_circuit_index(1)
        prob1 = dev.prob
        np.testing.assert_array_almost_equal(prob0, [0.0, 1.0], decimal=1)
        np.testing.assert_array_almost_equal(prob1, [0.5, 0.5], decimal=1)

    def test_batch_execute_counts(self, requires_api):
        """Test batch_execute method when computing counts."""
        dev = SimulatorDevice(wires=(0,), gateset="native")
        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            qp.counts(qp.PauliZ(0))
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            GPI2(0, wires=[0])
            qp.counts(qp.PauliZ(0))
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)
        results = dev.batch_execute([tape1, tape2])
        assert results[0][-1] == 1024
        assert results[1][-1] == pytest.approx(512, abs=100)

    def test_sample_measurements(self, requires_api):
        """Test branch of code activated by using SampleMeasurement."""

        class CountState(SampleMeasurement):
            def __init__(self, state: str):
                self.state = state  # string identifying the state e.g. "0101"
                wires = list(range(len(state)))
                super().__init__(wires=wires)

            def process_samples(self, samples, wire_order, shot_range=None, bin_size=None):
                counts_mp = qp.counts(wires=self._wires)
                counts = counts_mp.process_samples(samples, wire_order, shot_range, bin_size)
                return float(counts.get(self.state, 0))

            def process_counts(self, counts, wire_order):
                return float(counts.get(self.state, 0))

            def __copy__(self):
                return CountState(state=self.state)

        dev = SimulatorDevice(wires=(0,), gateset="native")

        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0, wires=[0])
            CountState(state="1")
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)

        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            GPI2(0, wires=[0])
            CountState(state="1")
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)

        results = dev.batch_execute([tape1, tape2])
        assert results[0] == 1024
        assert results[1] == pytest.approx(512, abs=100)


class TestJobAttribute:
    """Tests job creation with mocked submission."""

    def test_nonparametrized_tape(self, mocker):
        """Tests job attribute after single paulix tape."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0,), target="foo")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.apply(tape.operations, shots=1024)

        assert dev.job["type"] == "ionq.circuit.v1"
        assert dev.job["input"]["gateset"] == "qis"
        assert dev.job["backend"] == "foo"
        assert dev.job["input"]["qubits"] == 1

        assert dev.job["input"]["circuit"][0] == {
            "gate": "x",
            "target": 0,
        }

    def test_nonparametrized_tape_batch_submit_single_circuit(self, mocker):
        """Tests job attribute after single paulix tape, on batch submit."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0,), target="foo")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.reset(circuits_array_length=1)
        dev.batch_apply(tape.operations, circuit_index=0)

        assert dev.job["type"] == "ionq.circuit.v1"
        assert dev.job["input"]["gateset"] == "qis"
        assert dev.job["backend"] == "foo"
        assert dev.job["input"]["qubits"] == 1

        assert dev.job["input"]["circuit"][0] == {
            "gate": "x",
            "target": 0,
        }

    def test_nonparametrized_tape_batch_submit_multiple_circuits(self, mocker):
        """Tests job attribute after single paulix tape, on batch submit."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0,), target="foo")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.reset(circuits_array_length=2)
        dev.batch_apply(tape.operations, circuit_index=0)
        dev.batch_apply(tape.operations, circuit_index=1)

        assert dev.job["type"] == "ionq.multi-circuit.v1"
        assert dev.job["input"]["gateset"] == "qis"
        assert dev.job["backend"] == "foo"
        assert dev.job["input"]["qubits"] == 1
        assert len(dev.job["input"]["circuits"]) == 2

        assert dev.job["input"]["circuits"][0]["circuit"][0] == {
            "gate": "x",
            "target": 0,
        }
        assert dev.job["input"]["circuits"][1]["circuit"][0] == {
            "gate": "x",
            "target": 0,
        }

    def test_toffoli_gate(self, mocker):
        """Tests that a Toffoli gate is submitted as a multi-controlled x gate."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0, 1, 2), target="foo")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Toffoli(wires=[2, 0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.apply(tape.operations, shots=1024)

        assert dev.job["input"]["circuit"] == [{"gate": "x", "controls": [2, 0], "target": 1}]

    def test_toffoli_gate_batch_submit(self, mocker):
        """Tests that a Toffoli gate is submitted as a multi-controlled x gate on batch submit."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0, 1, 2), target="foo")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Toffoli(wires=[0, 1, 2])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.reset(circuits_array_length=2)
        dev.batch_apply(tape.operations, circuit_index=0)
        dev.batch_apply(tape.operations, circuit_index=1)

        expected = [{"gate": "x", "controls": [0, 1], "target": 2}]
        assert dev.job["input"]["circuits"][0]["circuit"] == expected
        assert dev.job["input"]["circuits"][1]["circuit"] == expected

    def test_toffoli_not_decomposed(self):
        """Tests that Toffoli is a supported operation and survives circuit expansion
        with graph-based decomposition."""
        dev = IonQDevice(wires=3, target="foo")

        assert "Toffoli" in dev.capabilities.operations

        ops = [qp.Hadamard(0), qp.Hadamard(1), qp.Toffoli(wires=[0, 1, 2])]
        tape = qp.tape.QuantumScript(ops, [qp.probs(wires=[0, 1, 2])], shots=1024)

        program = dev.preprocess_transforms()
        (expanded,), _ = program((tape,))

        assert [op.name for op in expanded.operations] == ["Hadamard", "Hadamard", "Toffoli"]

    def test_parameterized_op(self, mocker):
        """Tests job attribute several parameterized operations."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0,))

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.RX(1.2345, wires=0)
            qp.RY(qp.numpy.array(2.3456), wires=0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.apply(tape.operations, shots=1024)

        assert dev.job["type"] == "ionq.circuit.v1"
        assert dev.job["input"]["gateset"] == "qis"
        assert dev.job["input"]["qubits"] == 1

        assert len(dev.job["input"]["circuit"]) == 2
        assert dev.job["input"]["circuit"][0] == {
            "gate": "rx",
            "target": 0,
            "rotation": 1.2345,
        }
        assert dev.job["input"]["circuit"][1] == {
            "gate": "ry",
            "target": 0,
            "rotation": 2.3456,
        }

    def test_parameterized_op_batch_submit_job_single_circuit(self, mocker):
        """Tests job attribute several parameterized operations."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0,))

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.RX(1.2345, wires=0)
            qp.RY(qp.numpy.array(2.3456), wires=0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.reset(circuits_array_length=1)
        dev.batch_apply(tape.operations, circuit_index=0)

        assert dev.job["type"] == "ionq.circuit.v1"
        assert dev.job["input"]["gateset"] == "qis"
        assert dev.job["input"]["qubits"] == 1

        assert dev.job["input"]["circuit"][0] == {
            "gate": "rx",
            "target": 0,
            "rotation": 1.2345,
        }
        assert dev.job["input"]["circuit"][1] == {
            "gate": "ry",
            "target": 0,
            "rotation": 2.3456,
        }

    def test_parameterized_op_batch_submit_job_multi_circuit(self, mocker):
        """Tests job attribute several parameterized operations."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0,))

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.RX(1.2345, wires=0)
            qp.RY(qp.numpy.array(2.3456), wires=0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.reset(circuits_array_length=2)
        dev.batch_apply(tape.operations, circuit_index=0)
        dev.batch_apply(tape.operations, circuit_index=1)

        assert dev.job["type"] == "ionq.multi-circuit.v1"
        assert dev.job["input"]["gateset"] == "qis"
        assert dev.job["input"]["qubits"] == 1
        assert len(dev.job["input"]["circuits"][0]["circuit"]) == 2

        assert dev.job["input"]["circuits"][0]["circuit"][0] == {
            "gate": "rx",
            "target": 0,
            "rotation": 1.2345,
        }
        assert dev.job["input"]["circuits"][0]["circuit"][1] == {
            "gate": "ry",
            "target": 0,
            "rotation": 2.3456,
        }

        assert dev.job["input"]["circuits"][1]["circuit"][0] == {
            "gate": "rx",
            "target": 0,
            "rotation": 1.2345,
        }
        assert dev.job["input"]["circuits"][1]["circuit"][1] == {
            "gate": "ry",
            "target": 0,
            "rotation": 2.3456,
        }

    def test_parameterized_native_op(self, mocker):
        """Tests job attribute several parameterized native operations."""

        def mock_submit_job(*args):
            pass

        mocker.patch("pennylane_ionq.device.IonQDevice._submit_job", mock_submit_job)
        dev = IonQDevice(wires=(0, 1, 2), gateset="native")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            GPI(0.1, wires=[0])
            GPI2(0.2, wires=[1])
            MS(0.2, 0.3, wires=[1, 2])
            MS(0.4, 0.5, 0.1, wires=[1, 2])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.apply(tape.operations, shots=1024)

        assert dev.job["type"] == "ionq.circuit.v1"
        assert dev.job["input"]["gateset"] == "native"
        assert dev.job["input"]["qubits"] == 3

        assert len(dev.job["input"]["circuit"]) == 4
        assert dev.job["input"]["circuit"][0] == {
            "gate": "gpi",
            "target": 0,
            "phase": 0.1,
        }
        assert dev.job["input"]["circuit"][1] == {
            "gate": "gpi2",
            "target": 1,
            "phase": 0.2,
        }
        assert dev.job["input"]["circuit"][2] == {
            "gate": "ms",
            "targets": [1, 2],
            "phases": [0.2, 0.3],
            "angle": 0.25,
        }
        assert dev.job["input"]["circuit"][3] == {
            "gate": "ms",
            "targets": [1, 2],
            "phases": [0.4, 0.5],
            "angle": 0.1,
        }

    def test_parameterized_native_op_batch_submit_job_single_circuit(self, mocker):
        """Tests job attribute for several parameterized native operations with batch_execute."""

        class StopExecute(Exception):
            pass

        def mock_submit_job(*args):
            raise StopExecute()

        mocker.patch("pennylane_ionq.device.SimulatorDevice._submit_job", mock_submit_job)
        dev = SimulatorDevice(wires=(0,), gateset="native")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            GPI(0.7, wires=[0])
            GPI2(0.8, wires=[0])
            qp.expval(qp.PauliZ(0))
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=1024)

        try:
            dev.batch_execute([tape])
        except StopExecute:
            pass

        assert dev.job["type"] == "ionq.circuit.v1"
        assert dev.job["input"]["gateset"] == "native"
        assert dev.job["backend"] == "simulator"
        assert dev.job["input"]["qubits"] == 1

        assert dev.job["input"]["circuit"][0] == {
            "gate": "gpi",
            "target": 0,
            "phase": 0.7,
        }
        assert dev.job["input"]["circuit"][1] == {
            "gate": "gpi2",
            "target": 0,
            "phase": 0.8,
        }

    def test_parameterized_native_op_batch_submit_job_multi_circuit(self, mocker):
        """Tests job attribute for several parameterized native operations with batch_execute."""

        class StopExecute(Exception):
            pass

        def mock_submit_job(*args):
            raise StopExecute()

        mocker.patch("pennylane_ionq.device.SimulatorDevice._submit_job", mock_submit_job)
        dev = SimulatorDevice(wires=(0,), gateset="native")

        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            GPI(0.7, wires=[0])
            GPI2(0.8, wires=[0])
            qp.expval(qp.PauliZ(0))
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=1024)
        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            GPI2(0.9, wires=[0])
            qp.expval(qp.PauliZ(0))
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=1024)

        try:
            dev.batch_execute([tape1, tape2])
        except StopExecute:
            pass

        assert dev.job["type"] == "ionq.multi-circuit.v1"
        assert dev.job["input"]["gateset"] == "native"
        assert dev.job["backend"] == "simulator"
        assert dev.job["input"]["qubits"] == 1
        assert len(dev.job["input"]["circuits"]) == 2
        assert dev.job["input"]["circuits"][0]["circuit"][0] == {
            "gate": "gpi",
            "target": 0,
            "phase": 0.7,
        }
        assert dev.job["input"]["circuits"][0]["circuit"][1] == {
            "gate": "gpi2",
            "target": 0,
            "phase": 0.8,
        }
        assert dev.job["input"]["circuits"][1]["circuit"][0] == {
            "gate": "gpi2",
            "target": 0,
            "phase": 0.9,
        }

    @pytest.mark.parametrize(
        "phi0, phi1, theta",
        [
            (0.1, 0.2, 0.25),  # Default fully entangling case
            (0, 0.3, 0.1),  # Partially entangling case
            (1.5, 2.7, 0),  # No entanglement case
        ],
    )
    def test_ms_gate_theta_variation(self, phi0, phi1, theta, tol=1e-6):
        """Test MS gate with different theta values to ensure correct entanglement behavior."""
        ms_gate = MS(phi0, phi1, theta, wires=[0, 1])

        # Compute the matrix representation of the gate
        computed_matrix = ms_gate.compute_matrix(*ms_gate.data)

        # Expected matrix
        cos = np.cos(theta / 2)
        exp = np.exp
        pi = np.pi
        i = 1j
        expected_matrix = (
            1
            / np.sqrt(2)
            * np.array(
                [
                    [cos, 0, 0, -i * exp(-2 * pi * i * (phi0 + phi1))],
                    [0, cos, -i * exp(-2 * pi * i * (phi0 - phi1)), 0],
                    [0, -i * exp(2 * pi * i * (phi0 - phi1)), cos, 0],
                    [-i * exp(2 * pi * i * (phi0 + phi1)), 0, 0, cos],
                ]
            )
        )

        assert list(ms_gate.data) == [phi0, phi1, theta]
        assert np.allclose(
            computed_matrix, expected_matrix, atol=tol
        ), "Computed matrix does not match the expected matrix"

    def test_simple_operations_SWAP_gate(self, requires_api):
        """Test SWAP gate operation is correctly processed and sent to IonQ."""
        dev = qp.device("ionq.simulator", wires=2, gateset="qis")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(wires=0)
            qp.SWAP(wires=[0, 1])
            qp.probs(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=1024)

        result_ionq = dev.execute([tape])

        simulator = qp.device("default.qubit", wires=2)
        result_simulator = qp.execute([tape.copy(shots=None)], simulator)

        assert np.allclose(
            result_ionq, result_simulator, atol=1e-5
        ), "The IonQ and simulator results do not agree."

    def test_simple_operations_controlled_gate(self, requires_api):
        """Test a controlled gate operation is correctly processed and sent to IonQ."""
        dev = qp.device("ionq.simulator", wires=2, gateset="qis")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.probs(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=1024)

        result_ionq = dev.execute([tape])

        simulator = qp.device("default.qubit", wires=2)
        result_simulator = qp.execute([tape.copy(shots=None)], simulator)

        assert np.allclose(
            result_ionq, result_simulator, atol=1e-5
        ), "The IonQ and simulator results do not agree."

    @pytest.mark.parametrize(
        "gate_class, expected_ionq_gate",
        [
            (qp.IsingXX, "xx"),
            (qp.IsingYY, "yy"),
            (qp.IsingZZ, "zz"),
            (XX, "xx"),
            (YY, "yy"),
            (ZZ, "zz"),
        ],
    )
    def test_ising_gate_circuit_generation(self, gate_class, expected_ionq_gate):
        """Test that Ising gates generate correct circuit structure."""
        dev = SimulatorDevice(wires=2)
        dev.reset()

        rotation = 1.23
        op = gate_class(rotation, wires=[0, 1])
        dev._apply_operation(op, circuit_index=0)

        gate = dev.input["circuit"][0]
        assert gate["gate"] == expected_ionq_gate
        assert gate["targets"] == [0, 1]
        assert "control" not in gate
        assert "target" not in gate
        assert gate["rotation"] == rotation


TEST_HOSTNAME = "api.example.com/v0.4"
API_URL = f"https://{TEST_HOSTNAME}"


class MockJSONResponse:
    """Mock requests response returning a JSON payload."""

    def __init__(self, json_data, status_code=200):
        self.status_code = status_code
        self._json = json_data
        self.text = json.dumps(json_data)

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error")


class TestMemoryResults:
    """Tests for retrieving shotwise results with the memory device kwarg."""

    def test_memory_single_circuit(self, monkeypatch):
        """Shotwise results of a single-circuit job are returned as samples,
        in order and with little-endian API states mapped to PennyLane wires."""
        monkeypatch.setenv("IONQ_API_HOSTNAME", TEST_HOSTNAME)

        shots_payload = ["1", "0", "3", "1"]

        results = {
            "probabilities": {"url": "/v0.4/jobs/job-1/results/probabilities"},
            "shots": {"url": "/v0.4/jobs/job-1/results/shots"}
                   }
        job_json = {"id": "job-1", "status": "completed", "results": results}
        payloads = {
            f"{API_URL}/jobs/job-1": job_json,
            f"{API_URL}/jobs/job-1/results/probabilities": {"0": 0.5, "1": 0.5},
            f"{API_URL}/jobs/job-1/results/shots": shots_payload,
        }

        def fake_post(url, data=None, timeout=None, headers=None):
            return MockJSONResponse(job_json, 201)

        def fake_get(url, params=None, timeout=None, headers=None):
            return MockJSONResponse(payloads[url])

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(requests, "get", fake_get)

        dev = SimulatorDevice(
            wires=2, api_key=FAKE_API_KEY, noise_model="aria-1", memory=True
        )
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
            qp.sample(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=4)
        results = dev.batch_execute([tape])

        assert np.array_equal(results[0], [[1, 0], [0, 0], [1, 1], [1, 0]])

    def test_memory_multi_circuit(self, monkeypatch):
        """Shotwise results of a multi-circuit job are fetched from each child job."""
        job_json = {
            "id": "parent",
            "status": "completed",
            "results": {"probabilities": {"url": "/v0.4/jobs/parent/results/probabilities"}},
        }
        payloads = {
            f"{API_URL}/jobs/parent": job_json,
            f"{API_URL}/jobs/parent/results/probabilities": {
                "child-a": {"1": 1.0},
                "child-b": {"2": 1.0},
            },
            f"{API_URL}/jobs/child-a": {
                "id": "child-a",
                "status": "completed",
                "results": {"shots": {"url": "/v0.4/jobs/child-a/results/shots"}},
            },
            f"{API_URL}/jobs/child-b": {
                "id": "child-b",
                "status": "completed",
                "results": {"shots": {"url": "/v0.4/jobs/child-b/results/shots"}},
            },
            f"{API_URL}/jobs/child-a/results/shots": ["1", "1", "1", "1"],
            f"{API_URL}/jobs/child-b/results/shots": ["2", "2", "2", "2"],
        }
        monkeypatch.setenv("IONQ_API_HOSTNAME", TEST_HOSTNAME)

        def fake_post(url, data=None, timeout=None, headers=None):
            return MockJSONResponse(job_json, 201)

        def fake_get(url, params=None, timeout=None, headers=None):
            return MockJSONResponse(payloads[url])

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(requests, "get", fake_get)

        dev = SimulatorDevice(
            wires=2, api_key=FAKE_API_KEY, noise_model="aria-1", memory=True
        )
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
            qp.sample(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=4)

        results = dev.batch_execute([tape, tape])

        assert np.array_equal(results[0], [[1, 0]] * 4)
        assert np.array_equal(results[1], [[0, 1]] * 4)

    def test_memory_probs_single_circuit(self, monkeypatch):
        """Probabilities requested with memory are estimated from the shotwise
        results instead of the (unavailable) histogram."""
        monkeypatch.setenv("IONQ_API_HOSTNAME", TEST_HOSTNAME)

        # little-endian API states: "1" -> |10>, "3" -> |11>
        shots_payload = ["1", "1", "3", "1"]

        results = {
            "probabilities": {"url": "/v0.4/jobs/job-1/results/probabilities"},
            "shots": {"url": "/v0.4/jobs/job-1/results/shots"},
        }
        job_json = {"id": "job-1", "status": "completed", "results": results}
        payloads = {
            f"{API_URL}/jobs/job-1": job_json,
            f"{API_URL}/jobs/job-1/results/probabilities": {"1": 0.75, "3": 0.25},
            f"{API_URL}/jobs/job-1/results/shots": shots_payload,
        }

        def fake_post(url, data=None, timeout=None, headers=None):
            return MockJSONResponse(job_json, 201)

        def fake_get(url, params=None, timeout=None, headers=None):
            return MockJSONResponse(payloads[url])

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(requests, "get", fake_get)

        dev = SimulatorDevice(wires=2, api_key=FAKE_API_KEY, noise_model="aria-1", memory=True)

        @qp.set_shots(4)
        @qp.qnode(dev)
        def circuit():
            qp.PauliX(0)
            return qp.probs(wires=[0, 1]), qp.probs(wires=[1])

        probs, marginal = circuit()

        assert dev.histograms == []
        assert np.allclose(probs, [0.0, 0.0, 0.75, 0.25])
        assert np.allclose(marginal, [0.75, 0.25])

    def test_memory_probs_multi_circuit(self, monkeypatch):
        """Probabilities of a multi-circuit job with memory are estimated from the
        shotwise results of the matching child job."""
        job_json = {
            "id": "parent",
            "status": "completed",
            "results": {"probabilities": {"url": "/v0.4/jobs/parent/results/probabilities"}},
        }
        payloads = {
            f"{API_URL}/jobs/parent": job_json,
            f"{API_URL}/jobs/parent/results/probabilities": {
                "child-a": {"1": 1.0},
                "child-b": {"2": 1.0},
            },
            f"{API_URL}/jobs/child-a": {
                "id": "child-a",
                "status": "completed",
                "results": {"shots": {"url": "/v0.4/jobs/child-a/results/shots"}},
            },
            f"{API_URL}/jobs/child-b": {
                "id": "child-b",
                "status": "completed",
                "results": {"shots": {"url": "/v0.4/jobs/child-b/results/shots"}},
            },
            f"{API_URL}/jobs/child-a/results/shots": ["1", "1", "1", "1"],
            f"{API_URL}/jobs/child-b/results/shots": ["2", "2", "2", "2"],
        }
        monkeypatch.setenv("IONQ_API_HOSTNAME", TEST_HOSTNAME)

        def fake_post(url, data=None, timeout=None, headers=None):
            return MockJSONResponse(job_json, 201)

        def fake_get(url, params=None, timeout=None, headers=None):
            return MockJSONResponse(payloads[url])

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(requests, "get", fake_get)

        dev = SimulatorDevice(
            wires=2, api_key=FAKE_API_KEY, noise_model="aria-1", memory=True
        )
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
            qp.probs(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=4)

        results = dev.batch_execute([tape, tape])

        assert np.allclose(results[0], [0.0, 0.0, 1.0, 0.0])
        assert np.allclose(results[1], [0.0, 1.0, 0.0, 0.0])

    def test_memory_false_skips_fetch(self, monkeypatch):
        """No shotwise results are fetched when memory is False."""
        shots_payload = ["1", "0", "3", "1"]

        results = {
            "probabilities": {"url": "/v0.4/jobs/job-1/results/probabilities"},
            "shots": {"url": "/v0.4/jobs/job-1/results/shots"}
                   }
        job_json = {"id": "job-1", "status": "completed", "results": results}
        payloads = {
            f"{API_URL}/jobs/job-1": job_json,
            f"{API_URL}/jobs/job-1/results/probabilities": {"0": 0.5, "1": 0.5},
            f"{API_URL}/jobs/job-1/results/shots": shots_payload,
        }
        requested = []

        monkeypatch.setenv("IONQ_API_HOSTNAME", TEST_HOSTNAME)

        def fake_post(url, data=None, timeout=None, headers=None):
            return MockJSONResponse(job_json, 201)

        def fake_get(url, params=None, timeout=None, headers=None):
            if requested is not None:
                requested.append(url)
            return MockJSONResponse(payloads[url])

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(requests, "get", fake_get)

        dev = SimulatorDevice(wires=2, api_key=FAKE_API_KEY, noise_model="aria-1")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
            qp.sample(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=4)

        dev.batch_execute([tape])

        assert dev.memory_results is None
        assert f"{API_URL}/jobs/job-1/results/shots" not in requested

    def test_multi_circuit_histograms_without_memory(self, monkeypatch):
        """Without memory, a multi-circuit job stores one histogram per child job
        and no shotwise results are fetched."""
        job_json = {
            "id": "parent",
            "status": "completed",
            "results": {"probabilities": {"url": "/v0.4/jobs/parent/results/probabilities"}},
        }
        payloads = {
            f"{API_URL}/jobs/parent": job_json,
            f"{API_URL}/jobs/parent/results/probabilities": {
                "child-a": {"1": 1.0},
                "child-b": {"2": 1.0},
            },
        }
        requested = []

        monkeypatch.setenv("IONQ_API_HOSTNAME", TEST_HOSTNAME)

        def fake_post(url, data=None, timeout=None, headers=None):
            return MockJSONResponse(job_json, 201)

        def fake_get(url, params=None, timeout=None, headers=None):
            requested.append(url)
            return MockJSONResponse(payloads[url])

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(requests, "get", fake_get)

        dev = SimulatorDevice(wires=2, api_key=FAKE_API_KEY, noise_model="aria-1")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
            qp.sample(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=4)

        results = dev.batch_execute([tape, tape])

        assert dev.memory_results is None
        assert dev.histograms == [{"1": 1.0}, {"2": 1.0}]
        assert not any(url.endswith("/results/shots") for url in requested)
        assert np.array_equal(results[0], [[1, 0]] * 4)
        assert np.array_equal(results[1], [[0, 1]] * 4)

    @pytest.mark.parametrize("noise_model", [None, "ideal"])
    def test_memory_ideal_simulator(self, noise_model, monkeypatch):
        """Requesting memory on the ideal simulator warns and skips the fetch."""
        shots_payload = None

        results = {
            "probabilities": {"url": "/v0.4/jobs/job-1/results/probabilities"},
            "shots": {"url": "/v0.4/jobs/job-1/results/shots"}
                   }
        job_json = {"id": "job-1", "status": "completed", "results": results}
        payloads = {
            f"{API_URL}/jobs/job-1": job_json,
            f"{API_URL}/jobs/job-1/results/probabilities": {"0": 0.5, "1": 0.5},
            f"{API_URL}/jobs/job-1/results/shots": shots_payload,
        }
        requested = []
        monkeypatch.setenv("IONQ_API_HOSTNAME", TEST_HOSTNAME)

        def fake_post(url, data=None, timeout=None, headers=None):
            return MockJSONResponse(job_json, 201)

        def fake_get(url, params=None, timeout=None, headers=None):
            if requested is not None:
                requested.append(url)
            return MockJSONResponse(payloads[url])

        monkeypatch.setattr(requests, "post", fake_post)
        monkeypatch.setattr(requests, "get", fake_get)

        with pytest.warns(UserWarning, match="not available for ideal simulation"):
            dev = SimulatorDevice(
                wires=2, api_key=FAKE_API_KEY, noise_model=noise_model, memory=True
            )

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
            qp.sample(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=4)

        dev.batch_execute([tape])

        assert dev.memory_results is None

    @pytest.mark.parametrize(
        "device_class, kwargs",
        [(SimulatorDevice, {"noise_model": "aria-1"}), (QPUDevice, {})],
    )
    def test_generate_samples_from_memory(self, device_class, kwargs):
        """generate_samples returns the fetched shotwise results in order."""
        dev = device_class(2, api_key=FAKE_API_KEY, memory=True, **kwargs)
        dev.histograms = [{"0": 0.25, "2": 0.75}]
        dev.memory_results = [np.array([[1, 0], [0, 0], [1, 0], [1, 0]])]

        samples = dev.generate_samples(4)

        assert np.array_equal(samples, [[1, 0], [0, 0], [1, 0], [1, 0]])

    @pytest.mark.parametrize(
        "device_class, kwargs",
        [(SimulatorDevice, {"noise_model": "aria-1"}), (QPUDevice, {})],
    )
    def test_memory_samples_require_circuit_index(self, device_class, kwargs):
        """Sampling multi-circuit shotwise results without a circuit index raises."""
        dev = device_class(2, api_key=FAKE_API_KEY, memory=True, **kwargs)
        dev.memory_results = [np.array([[0, 0]]), np.array([[0, 1]])]

        with pytest.raises(CircuitIndexNotSetException):
            dev.generate_samples(4)

    @pytest.mark.parametrize(
        "device_class, kwargs",
        [(SimulatorDevice, {"noise_model": "aria-1"}), (QPUDevice, {})],
    )
    def test_memory_no_results_raises(self, device_class, kwargs):
        """Sampling or computing probabilities with memory before any job has run
        raises a clear error."""
        dev = device_class(2, api_key=FAKE_API_KEY, memory=True, **kwargs)

        with pytest.raises(ValueError, match="No results are available"):
            dev.generate_samples(4)

        with pytest.raises(ValueError, match="No results are available"):
            dev.probability()

    def test_memory_none_entry_falls_back(self):
        """A missing shotwise results entry falls back to probability sampling."""
        with pytest.warns(UserWarning, match=r"Shotwise results are not available"):
            dev = SimulatorDevice(2, api_key=FAKE_API_KEY, memory=True)

        dev.histograms = [{"0": 1.0}]

        samples = dev.generate_samples(4)

        assert np.array_equal(samples, np.zeros((4, 2)))

    def test_memory_single_circuit_api(self, requires_api):
        """Shotwise results are used as samples on a noisy-simulator job."""
        dev = qp.device("ionq.simulator", wires=3, noise_model="aria-1", memory=True)

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(1)
            qp.sample(wires=[0, 1, 2])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=100)

        results = dev.batch_execute([tape])

        assert len(dev.memory_results) == 1
        assert dev.memory_results[0] is not None
        unique, counts = np.unique(results[0], axis=0, return_counts=True)
        assert np.array_equal(unique[np.argmax(counts)], [0, 1, 0])

    def test_memory_two_circuits_api(self, requires_api):
        """Shotwise results are matched to the right circuit and wire ordering
        on a multi-circuit job."""
        dev = qp.device("ionq.simulator", wires=3, noise_model="aria-1", memory=True)

        with qp.queuing.AnnotatedQueue() as _tape1_queue:
            qp.PauliX(0)
            qp.sample(wires=[0, 1, 2])
        tape1 = qp.tape.QuantumScript.from_queue(_tape1_queue, shots=100)

        with qp.queuing.AnnotatedQueue() as _tape2_queue:
            qp.PauliX(2)
            qp.sample(wires=[0, 1, 2])
        tape2 = qp.tape.QuantumScript.from_queue(_tape2_queue, shots=100)

        results = dev.batch_execute([tape1, tape2])

        for result, expected in zip(results, ([1, 0, 0], [0, 0, 1])):
            unique, counts = np.unique(result, axis=0, return_counts=True)
            assert np.array_equal(unique[np.argmax(counts)], expected)


def _mcm_tape():
    """1-qubit mid-circuit-measurement tape with a qubit reset (the API
    schema example)."""
    with qp.queuing.AnnotatedQueue() as _tape_queue:
        qp.Hadamard(0)
        qp.measure(0)
        qp.PauliX(0)
        qp.measure(0, reset=True)
        qp.PauliX(0)
        qp.measure(0)
        qp.probs(wires=0)
    tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=1024)
    return tape


class TestMidCircuitMeasurement:
    """Tests for routing mid-circuit measurement and reset through the
    ionq.qasm3.v1 submission path. Classically controlled operations
    (qp.cond) and postselection are rejected with a clear error."""

    def test_requires_qasm3_mcm(self):
        """Reusing a qubit after a mid-circuit measurement requires the qasm3 path."""
        assert circuit_requires_qasm3(_mcm_tape()) is True

    def test_requires_qasm3_reset(self):
        """A mid-circuit measurement with reset requires the qasm3 path."""
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Hadamard(0)
            qp.measure(0, reset=True)
            qp.PauliX(0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)
        assert circuit_requires_qasm3(tape) is True

    def test_cond_raises(self):
        """Classically controlled operations (qp.cond) are not supported."""
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.cond(m, qp.PauliX)(0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)
        with pytest.raises(ValueError, match="qp.cond.*not supported"):
            circuit_requires_qasm3(tape)

    @pytest.mark.parametrize(
        "measurement",
        [
            pytest.param(lambda: qp.expval(qp.PauliZ(0)), id="expval"),
            pytest.param(lambda: qp.var(qp.PauliZ(0)), id="var"),
            pytest.param(lambda: qp.probs(wires=[0, 1]), id="probs"),
            pytest.param(lambda: qp.sample(qp.PauliZ(0)), id="sample"),
            pytest.param(lambda: qp.counts(), id="counts"),
        ],
    )
    def test_requires_qasm3_plain(self, measurement):
        """A plain terminal-measurement tape stays on the v1 path."""
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Hadamard(0)
            qp.CNOT(wires=[0, 1])
            measurement()
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)
        assert circuit_requires_qasm3(tape) is False

    def test_postselect_raises(self, monkeypatch):
        """A mid-circuit measurement with postselection is rejected."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = IonQDevice(wires=(0,))
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Hadamard(0)
            qp.measure(0, postselect=0)
            qp.PauliX(0)
            qp.probs(wires=0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=1024)
        with pytest.raises(NotImplementedError, match="postselection"):
            dev.apply(tape.operations, shots=1024)

    def test_cond_else_raises(self):
        """A conditional with both true and false branches is not supported."""
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Hadamard(0)
            m = qp.measure(0)
            qp.cond(m, qp.PauliX, qp.PauliZ)(0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)
        with pytest.raises(ValueError, match="qp.cond.*not supported"):
            circuit_requires_qasm3(tape)

    def test_requires_qasm3_reuse(self):
        """A gate after a mid-circuit measurement (qubit reuse) requires the qasm3 path."""
        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Hadamard(0)
            qp.measure(0)
            qp.PauliX(0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)
        assert circuit_requires_qasm3(tape) is True

    def test_qasm3_payload_shape(self, monkeypatch):
        """MCM tapes serialize to an ionq.qasm3.v1 payload with QASM 3 input."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = IonQDevice(wires=(0,))

        dev.apply(_mcm_tape().operations, shots=1024)

        assert dev.job["type"] == "ionq.qasm3.v1"
        assert dev.job["input"]["qubits"] == 1
        assert dev.job["shots"] == 1024
        data = dev.job["input"]["data"]
        assert data.startswith("OPENQASM 3.0;")
        # Exactly the operations we built (1 H, 2 X, 3 measure, 1 reset) and nothing injected.
        assert data.count("measure") == 3
        assert data.count("h q") == 1
        assert data.count("x q") == 2
        assert data.count("reset q") == 1

    def test_qasm3_settings_passthrough(self, monkeypatch):
        """compilation and error_mitigation settings flow through on the qasm3 path."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = IonQDevice(
            wires=(0,),
            compilation={"opt": 0},
            error_mitigation={"debiasing": False},
        )

        # Before apply, the job is a plain v1 payload with the settings
        # verbatim.
        assert dev.job["type"] == "ionq.circuit.v1"
        assert dev.job["settings"]["compilation"] == {"opt": 0}
        assert dev.job["settings"]["error_mitigation"] == {"debiasing": False}

        dev.apply(_mcm_tape().operations, shots=1024)

        assert dev.job["type"] == "ionq.qasm3.v1"
        assert dev.job["settings"]["compilation"] == {"opt": 0}
        assert dev.job["settings"]["error_mitigation"] == {"debiasing": False}

    def test_qasm3_native_gateset(self, monkeypatch):
        """MCM circuits in the native gateset serialize with native gate
        spellings and without stdgates.inc."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = IonQDevice(wires=2, gateset="native")

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            GPI(0.5, wires=[0])
            qp.measure(0, reset=True)
            MS(0, 0.5, wires=[0, 1])
            qp.probs(wires=[0, 1])
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.apply(tape.operations, shots=1024)

        assert dev.job["type"] == "ionq.qasm3.v1"
        data = dev.job["input"]["data"]
        assert "stdgates.inc" not in data
        assert "gpi(0.5) q[0];" in data
        assert "reset q[0];" in data
        assert "ms(0,0.5,0.25) q[0], q[1];" in data

    def test_multi_circuit_mcm_uses_separate_jobs(self, monkeypatch):
        """MCM circuits use separate QASM 3 jobs within a batch."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = IonQDevice(wires=(0,), dry_run=True)

        assert dev.batch_execute([_mcm_tape(), _mcm_tape()]) == [[], []]
        assert dev.job["type"] == "ionq.qasm3.v1"

    def test_qasm3_simulator_noise(self, monkeypatch):
        """MCM on the simulator carries the noise block, like the v1 path."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = SimulatorDevice(wires=(0,), noise_model="ideal")

        dev.apply(_mcm_tape().operations, shots=1024)

        assert dev.job["type"] == "ionq.qasm3.v1"
        assert dev.job["backend"] == "simulator"
        assert dev.job["noise"]["model"] == "ideal"

    def test_qasm3_reset_payload(self, monkeypatch):
        """A mid-circuit reset routes to qasm3 and the reset survives export."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = IonQDevice(wires=(0,))

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.Hadamard(0)
            qp.measure(0, reset=True)
            qp.PauliX(0)
            qp.probs(wires=0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)

        dev.apply(tape.operations, shots=1024)

        assert dev.job["type"] == "ionq.qasm3.v1"
        assert "reset" in dev.job["input"]["data"]

    def test_batch_execute_single_mcm_circuit(self, monkeypatch):
        """A single MCM circuit submitted via batch_execute routes to qasm3,
        with the diagonalizing rotations of its observables appended."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = IonQDevice(wires=(0,), dry_run=True)

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            qp.PauliX(0)
            qp.measure(0, reset=True)
            qp.expval(qp.PauliX(0))
        tape = qp.tape.QuantumScript.from_queue(_tape_queue, shots=1024)

        results = dev.batch_execute([tape])

        assert results == [[]]
        assert dev.job["type"] == "ionq.qasm3.v1"
        assert dev.job["input"]["qubits"] == 1
        assert dev.job["shots"] == 1024
        data = dev.job["input"]["data"]
        assert data.count("x q") == 1
        assert data.count("reset q") == 1
        # expval(PauliX) is diagonalized by a Hadamard after the circuit body
        assert data.count("h q") == 1
        assert data.rfind("h q") > data.rfind("reset q")

    def test_capabilities_support_mid_circuit_measurements(self):
        """Capabilities accept mid-circuit measurements and reject conditionals."""
        dev = IonQDevice(wires=(0,))

        with qp.queuing.AnnotatedQueue() as _tape_queue:
            m = qp.measure(0)
            qp.cond(m, qp.PauliX)(0)
            qp.cond(m, qp.QubitUnitary)(np.eye(2), wires=0)
        tape = qp.tape.QuantumScript.from_queue(_tape_queue)
        mcm, cond_supported, cond_unsupported = tape.operations

        assert dev.capabilities.supports_operation(mcm) is True
        assert dev.capabilities.supports_operation(cond_supported) is False
        assert dev.capabilities.supports_operation(cond_unsupported) is False
        assert dev.capabilities.supports_operation(qp.PauliX(0)) is True
        assert dev.capabilities.supports_operation(qp.QubitUnitary(np.eye(2), wires=0)) is False

    def test_apply_plain_with_rotations_stays_v1(self, monkeypatch):
        """A tape without mid-circuit measurements stays on the v1 gate-list
        path, with diagonalizing rotations appended after the operations."""
        monkeypatch.setattr(IonQDevice, "_submit_job", lambda self: None)
        dev = IonQDevice(wires=(0,))

        dev.apply([qp.PauliX(0)], rotations=[qp.Hadamard(0)], shots=1024)

        assert dev.job["type"] == "ionq.circuit.v1"
        assert [gate["gate"] for gate in dev.job["input"]["circuit"]] == ["x", "h"]
