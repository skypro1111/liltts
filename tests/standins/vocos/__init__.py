"""A stand-in for the third-party ``vocos`` package, for tests on machines without it.

It offers what the scripts under scripts/ use, with the same names, arguments and return
values: the mel features and the losses as that package defines them, small critics in the
place of its discriminators, and a small untrained model in the place of the pretrained one.
"""

from .pretrained import Vocos

__all__ = ["Vocos"]
