"""
This file contains the definition of several custom exceptions raised in this module.
"""


class NotSupportedEvolutionInstance(Exception):
    """Raised when Evolution operation generator is not yet supported and is not converted to
    pauliexp IonQ gate.
    """

    def __init__(self):
        self.message = "The current instance of the Evolution gate is not supported."
        super().__init__(self.message)


class OperatorNotSupportedInEvolutionGateGenerator(Exception):
    """Raised when an Evolution gate is generated from a generator constructed with
    an operator that is not supported.
    """

    def __init__(self, message):
        self.message = message
        super().__init__(self.message)


class ComplexEvolutionCoefficientsNotSupported(Exception):
    """Raised when a coefficient in Evolution gate is complex."""

    def __init__(self):
        self.message = "Complex coefficients in Evolution gates are not supported."
        super().__init__(self.message)
