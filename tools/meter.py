import math
from collections import deque
from statistics import median


class ContactWeightSensor:
    """Convert vertical support force in N to a filtered reading in grams, using simulation time."""

    def __init__(self, dt, gravity, max_weight_g=5000, resolution_g=1):
        if dt <= 0 or gravity <= 0 or not 0 < resolution_g <= max_weight_g <= 9999:
            raise ValueError(
                "Expected positive dt, gravity and resolution, and a capacity of at most 9999 g"
            )
        self.gravity = gravity
        self.max_weight_g = max_weight_g
        self.resolution_g = resolution_g
        self._samples = deque(maxlen=5)
        self._filtered = deque(maxlen=max(1, round(0.3 / dt)))
        self._history = deque(maxlen=max(1, round(0.5 / dt)))
        self.reset()

    def reset(self):
        self._samples.clear()
        self._filtered.clear()
        self._history.clear()
        self.raw_force_n = self.gross_weight_g = self._tare_g = 0.0

    def sample(self, force_n):
        if not math.isfinite(force_n):
            raise ValueError("Invalid contact force")
        self.raw_force_n = force_n
        self._samples.append(force_n * 1000 / self.gravity)
        # Replace isolated impacts only. Taking the median unconditionally biases
        # the time integral of the alternating support forces under a rocking bowl.
        middle = self._samples[len(self._samples) // 2]
        typical = median(self._samples)
        self._filtered.append(
            typical if abs(middle - typical) > max(10, abs(typical) * 0.2) else middle
        )
        self.gross_weight_g = max(0.0, sum(self._filtered) / len(self._filtered))
        self._history.append(self.gross_weight_g)

    @property
    def weight_g(self):
        net = self._reading_g - self._tare_g
        return (
            0 if abs(net) <= 2 else round(net / self.resolution_g) * self.resolution_g
        )

    @property
    def _reading_g(self):
        return (
            sum(self._history) / len(self._history)
            if self.is_stable
            else self.gross_weight_g
        )

    @property
    def is_overloaded(self):
        # A tare never increases physical capacity. Allow half a division for floating-point noise.
        return self.gross_weight_g > self.max_weight_g + self.resolution_g / 2

    @property
    def is_stable(self):
        return (
            len(self._history) == self._history.maxlen
            and max(self._history) - min(self._history) <= 3
            and not self.is_overloaded
        )

    def tare(self):
        if not self.is_stable:
            raise RuntimeError("Wait for a stable, in-range measurement before taring")
        self._tare_g = self._reading_g
