# Release 0.46.0-dev

### New features since last release

* Added a ``memory`` device keyword argument. When set to ``True``, the shotwise
  measurement outcomes returned by the API are used as the device samples, instead
  of generating samples locally from the returned probabilities. Available for QPU
  and noisy-simulator jobs. Probabilities requested with ``qml.probs`` are then
  estimated from the shotwise results.
  [(#195)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/195)

* The IonQ API hostname can now be overridden with the ``IONQ_API_HOSTNAME``
  environment variable, making it possible to target a different API host.
  [(#195)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/195)

* Added support for mid-circuit measurements and qubit reset via `qp.measure`.
  Such circuits are converted to OpenQASM 3.0 and submitted as `ionq.qasm3.v1` jobs.
  [(#193)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/193)

### Improvements 🛠

* ``Toffoli`` is now a natively supported operation of the ``qis`` gate set. It is
  submitted as an ``x`` gate with two ``controls``, matching the IonQ API, instead of
  being decomposed into single- and two-qubit gates before submission.
  [(#200)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/200)

* Updated tests to stop using deprecated shots kwarg on the device.
  [(#184)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/184)

* Added the ``ResultsTypes`` enum to ``api_client``, used to select whether
  probabilities or shotwise results are fetched for a job.
  [(#195)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/195)

### Internal changes ⚙️

* Device stopping conditions now use an ordinary callable instead of `pennylane.BooleanFn`,
  which is being removed from PennyLane.
  [(#203)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/203)

* Upgraded Sphinx to version 9.0.
  [(#188)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/188)

* Updated the tracker tests to use `SpecsResources.num_wires`, which replaces the
  removed `num_allocs` attribute in PennyLane.
  [(#191)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/191)

### Breaking changes 💔

* The plugin now targets PennyLane2 and inherits from `pennylane2.devices.Device`.
  Import PennyLane as `pennylane2`; device registration uses `pennylane2.plugins`.
  Use `execute` for both single circuits and batches, with `single_tape_support`
  handling single scripts. Tracking uses
  `simulator_tracking`, with `batches` counting calls to `execute`.
  Execution uses circuit shots and supports preprocessing, broadcasting, shot vectors,
  and separate jobs for circuits with different shot counts or mid-circuit measurements.
  Device constructors no longer accept `shots`; configure shots on QNodes or scripts.
  Default preprocessing is generated from `ionq.toml`, with capabilities selected
  for each device instance’s gate set. Legacy `apply`, `batch_apply`, and `reset`
  methods are replaced by serialization helpers that build job payloads from scripts.
  Execution results remain local; legacy result properties and circuit-index methods
  have been removed. Validation and measurement diagonalization are handled by
  preprocessing; direct calls to `execute` require preprocessed scripts.

* Support for Python 3.11 has been removed.
  [(#189)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/189)

### Deprecations 👋

### Documentation 📝

### Bug fixes 🐛

* Device tracking now uses `qp.resource.resources_from_tape`, since `QuantumScript.specs`
  has been removed from PennyLane.
  [(#202)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/202)

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Yushao Chen,
Marcus Edwards,
Antal Száva

---
# Release 0.45.0

### New features since last release

* Added configurable timeout, retry logic with exponential backoff, and retriable
  HTTP status codes for IonQ API requests. Devices now accept `timeout`, `max_retries`,
  and `retry_delay` keyword arguments.
  [(#103)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/103)

### Improvements 🛠

* Support for PennyLane's `IsingXX`, `IsingYY` and `IsingZZ` gates has been added.
  [(#163)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/163)

### Breaking changes 💔

* Update to [v0.4 IonQ API](https://docs.ionq.com/api-reference/v0.4/introduction). The job payload
  now uses `backend` instead of `target`, `type` instead of `format`, and
  `error_mitigation`/`compilation` are nested under `settings`.
  [(#140)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/140)

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Andrija Paurevic,
David Yonge-Mallo,
Radu Marginean,
Spencer Churchill.

---
# Release 0.44.0

### Internal changes ⚙️

* Upgraded Sphinx to version 8.1.
  [(#157)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/157)

* Updated requirements files to include all dependencies explicitly.
  [(#158)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/158)

* Fixed resource specification in `IonQDevice` by aligning with the new resource definition from Pennylane.
  [(#159)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/159)

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Runor Agbaire,
Yushao Chen,
Andrija Paurevic.

---
# Release 0.43.0

### Improvements 🛠

* The Pennylane Evolution gate is now decomposed to IonQ pauliexp gates before being sent to IonQ API.
  [(#134)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/134)
  [(#155)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/155)

### Breaking changes 💔

* Minimum supported version of PennyLane is now v0.43.0.
  [(#154)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/154)

* Changed the default `shots` to `None` from `1024` for all devices. Additionally, shots validation now
  happens at execution.
  [(#149)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/149)

* Remove support for Python 3.10 and add support for Python 3.13.
  [(#144)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/144)

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Andrija Paurevic,
Radu Marginean,
Yushao Chen.

---
# Release 0.42.0
 
 ### New features since last release
 
 ### Improvements 🛠
 
 ### Breaking changes 💔

* Upgrade minimum supported version of PennyLane to 0.42.0.
  [(#143)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/143)
 
 ### Deprecations 👋

 ### Internal changes ⚙️

* Add new IonQ forte-enterprise backend names to tests.
  [(#132)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/132)

* The `readthedocs.yml` action has been updated to work with Ubuntu-24.04
  [(#138)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/138)
 
 ### Documentation 📝
 
 ### Bug fixes 🐛
 
 ### Contributors ✍️
 
 This release contains contributions from (in alphabetical order):
 
 Runor Agbaire,
 Radu Marginean,
 Mudit Pandey

 ---
# Release 0.41.0

### Internal changes ⚙️

* Pinning `setuptools` in the CI to update how the plugin is installed.
  [(#133)](https://github.com/PennyLaneAI/pennylane-cirq/pull/133)

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Pietropaolo Frisoni

---
# Release 0.39.0

### Breaking changes 💔

* Support for Python 3.9 has been removed, and support for 3.12 has been added.
  [(#127)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/127)

* Upgrade minimum supported version of PennyLane to 0.38.0.
  [(#128)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/128)

### Improvements 🛠

* Enable multi-circuit submission.
  [(#121)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/121)

### Bug fixes 🐛

* Fix deprecated import path for `QubitDevice`.
  [(#122)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/122)

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Astral Cai
Pietropaolo Frisoni
Radu Marginean
Mudit Pandey

---
# Release 0.36.0

### New features since last release

* Added an optional `theta` parameter to the MS gate to enable partially entangling gates, providing more control over qubit entanglement. This feature allows for finer adjustments in quantum algorithms without affecting existing implementations. [#101](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/101)

### Documentation 📝

* Updated the docstring for the MS operation to include the new `theta` parameter, explaining its use and effects on the gate operation.

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Spencer Churchill

---
# Release 0.34.0

### New features since last release

* Application of debiasing and sharpening for error mitigation is made available, with parameters set on device initialization. Error mitigation strategies that 
  need to be set at runtime are defined in the `error_mitigation` dictionary (currently a single strategy, `debias`, is available). Whether or not to
  apply sharpening to the returned results is set via the parameter `sharpen`. A device using debiasing and sharpening to mitigate errors can be initialized as:
  
  ```python
  import pennylane as qml

  dev = qml.device("ionq.qpu", wires=2, error_mitigation={"debias": True}, sharpen=True)
  ```

  For more details, see the [IonQ Guide on sharpening and debiasing](https://ionq.com/resources/debiasing-and-sharpening), or refer to the publication <https://arxiv.org/pdf/2301.07233.pdf>
  [(#75)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/75)
  [(#96)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/96)

### Improvements 🛠

* The IonQ API version accessed via the plugin is updated from 0.1 to 0.3
  [(#75)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/75)
  [(#96)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/96)
  
* Use new `backend` field to specify `qpu`.
  [(#81)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/81)

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Spencer Churchill
Lillian Frederiksen

---
# Release 0.32.0

### Breaking changes 💔

* Support for Python 3.8 has been removed, and support for 3.11 has been added.
  [(#78)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/78)

### Improvements 🛠

* Added support for `qml.StatePrep` as a state preparation operation.
  [(#77)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/77)

### Contributors ✍️

This release contains contributions from (in alphabetical order):

Mudit Pandey,
Jay Soni

---
# Release 0.28.0

### New features since last release

* Add support for various IonQ native gates.
  [(#55)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/55)

### Contributors

This release contains contributions from (in alphabetical order):

Jon Donovan

---
# Release 0.23.0

### Improvements

* Added high level access to the `target` kwarg in the 
  `SimulatorDevice` class for general IonQ devices.
  [(#50)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/50)

### Bug Fixes

* Since the histogram of probabilities returned from the remote simulator does not always sum exactly to one,
  the PennyLane device normalizes them to higher precision.
  [(#53)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/53)

### Contributors

This release contains contributions from (in alphabetical order):

Jon Donovan, Christina Lee, Antal Száva

---

# Release 0.20.0

### Improvements

* Added support for Python 3.10.
  [(#46)](https://github.com/PennyLaneAI/pennylane-forest/pull/46)

### Bug fixes

* Parameters are converted to floats, unwrapping interface data types.
  [(#41)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/41)

* If response returns as failure, an error is raised. If the user
  submits an empty circuit, a warning is raised.
  [(#43)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/43)

### Contributors

This release contains contributions from (in alphabetical order):

Christina Lee, Jay Soni, Antal Száva

---

# Release 0.16.0

### Improvements

* Return samples from the `QPUDevice` directly instead of resample from the returned results.
  [(#32)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/32)

### Contributors

This release contains contributions from (in alphabetical order):

Dave Bacon, Nathan Killoran

---

# Release 0.15.3

### Bug fixes

* Fixes a bug where the shot number was not correctly being submitted
  to the API.
  [(#29)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/27)

### Contributors

This release contains contributions from (in alphabetical order):

Dave Bacon, Josh Izaac.

---

# Release 0.15.2

### Improvements

* Adds a default timeout to requests of ten minutes. This is a timeout both on connect and request.
  [(#27)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/27)

### Contributors

This release contains contributions from (in alphabetical order):

Dave Bacon

---

# Release 0.15.1

### Improvements

* The IonQ plugin now uses the v0.1 endpoint for the IonQ API.
  [(#24)](https://github.com/PennyLaneAI/PennyLane-IonQ/pull/24)

### Contributors

This release contains contributions from (in alphabetical order):

Nathan Killoran

---

# Release 0.15.0

Initial release.

This release contains contributions from (in alphabetical order):

Josh Izaac, Nathan Killoran.
