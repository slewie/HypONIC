"""
This module contains the Space class, which is used to define the search space.
"""

from copy import deepcopy

import numpy as np

from typing import Callable, Any


class Space:
    """
    A class that represents the search space of a hyperparameter optimization problem.
    """

    def __init__(self, in_dict: dict[str, Any]):
        if not isinstance(in_dict, dict) or not in_dict:
            raise ValueError("Search space must be a nonempty dictionary")
        self.dimensions = {}
        self.dimensions_names = []

        for k, v in in_dict.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("Parameter names must be nonempty strings")
            if isinstance(v, range):
                v = list(v)

            if isinstance(v, Discrete):
                self.dimensions[k] = v
            elif isinstance(v, Continuous):
                self.dimensions[k] = v
            elif isinstance(v, tuple):
                if len(v) != 2:
                    raise ValueError(f"Value for key {k} is not valid")

                self.dimensions[k] = Continuous(*v, name=k)
            elif isinstance(v, list):
                self.dimensions[k] = Discrete(v, name=k)
            else:
                raise ValueError(f"Value for key {k} is not valid")

            self.dimensions_names.append(k)

    def get_continuous_mappings(
        self, scales: dict | int | float = None, origins: dict | int | float = None
    ) -> dict[str, (Callable, (float, float))]:
        """
        Returns a function that maps a discrete value to a continuous value.
        """

        if scales is None:
            scales = {}
        elif isinstance(scales, (int, float)):
            scales = {key: scales for key in self.dimensions}

        if origins is None:
            origins = {}
        elif isinstance(origins, (int, float)):
            origins = {key: origins for key in self.dimensions}

        for options in (scales, origins):
            unknown = options.keys() - self.dimensions.keys()
            if unknown:
                raise ValueError(f"Unknown dimensions: {unknown}")
        mappings = {}
        for key in self.dimensions:
            mappings[key] = self.dimensions[key].get_continuous_mapping(
                scales.get(key, 1), origins.get(key, None)
            )

        return mappings

    def map_to_original_space(self, values: list[float]) -> dict[str, Any]:
        """
        Maps a list of values from the continuous space to the original space.
        """
        if len(values) != len(self.dimensions):
            raise ValueError("Expected one coordinate per dimension")
        return {
            name: dim.get_value(value)
            for (name, dim), value in zip(self.dimensions.items(), values)
        }

    @property
    def bounds(self):
        return tuple(zip(*(dim.bounds for dim in self.dimensions.values())))

    def __str__(self):
        if len(self.dimensions) == 0:
            return "Hyperparameter Search Space is empty."

        # Pretty table of dimensions
        dim_names = list(self.dimensions.keys())
        offset = max([len(k) for k in dim_names])

        out_strs = [f"Hyperparameter Search Space with {len(dim_names)} dimensions:"]
        out_strs += [
            f"\t{k}: {'-' * (offset - len(k))} {self.dimensions[k]}" for k in dim_names
        ]

        return "\n".join(out_strs)


class Dimension:
    def __init__(self, lbound, ubound, name=None):
        self.name = name

        self._lbound = lbound
        self._ubound = ubound

    @property
    def bounds(self):
        return self._lbound, self._ubound

    def get_continuous_mapping(
        self, scale=1, origin=None
    ) -> (Callable, (float, float)):
        """
        Returns a function that maps set of values to a continuous value
        """
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scale must be finite and positive")

        if origin is None:
            origin = self._lbound

        low = origin
        high = origin + (self._ubound - self._lbound) * scale

        if not np.isfinite(low) or not np.isfinite(high):
            raise ValueError("Mapped bounds must be finite")

        def mapping_func(x):
            x = np.clip(x, low, high)
            x = self._lbound + (x - origin) / scale
            return self.get_value(x)

        return mapping_func, (low, high)

    def get_value(self, x):
        raise NotImplementedError

    def __str__(self):
        return self.__class__.__name__

    def __repr__(self):
        return self.__str__()


class Continuous(Dimension):
    def __init__(self, low, high, name=None):
        low, high = float(low), float(high)
        if not np.isfinite(high - low) or low > high:
            raise ValueError("Continuous bounds must be finite and ordered")
        super().__init__(low, high, name)

    def get_value(self, x):
        if not np.isfinite(x):
            raise ValueError("Coordinates must be finite")
        return min(self._ubound, max(self._lbound, float(x)))

    def __str__(self):
        return super().__str__() + f"({self._lbound}, {self._ubound})"

    def __repr__(self):
        return self.__str__()


def _copy_choice(value):
    # Numeric and string choices dominate the decoding path.
    if value is None or type(value) in (str, bytes, int, float, bool):
        return value
    return deepcopy(value)


class Discrete(Dimension):
    def __init__(self, values, name=None):
        self.values = tuple(_copy_choice(value) for value in values)
        if not self.values:
            raise ValueError("Discrete dimensions need at least one choice")
        super().__init__(0, len(self.values), name)

    def get_value(self, x):
        if not np.isfinite(x):
            raise ValueError("Coordinates must be finite")
        index = min(len(self.values) - 1, max(0, int(x)))
        return _copy_choice(self.values[index])

    def __str__(self):
        return super().__str__() + f"{self.values}"

    def __repr__(self):
        return self.__str__()
