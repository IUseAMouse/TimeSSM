"""TimeSSM: a linear time-invariant state space forecaster with a rate knob.

Inference needs only torch: `from_pretrained`, then `forecast` for TimeSSM-2 (the
settings of its published scores) or `SSMForecaster.forecast` for TimeSSM-10M and
2.5M. Training and the GIFT-Eval harness use the `timejepa` package (the `train` extra).
"""

from .ssm import S4DLayer
from .block import GatedSSMBlock
from .model import SSMForecaster, build_from_config
from .loading import load_checkpoint
from .hub import from_pretrained
from .frequency import BASE_SEASON, delta_scale, season_length
from .inference import forecast

__all__ = ["S4DLayer", "GatedSSMBlock", "SSMForecaster", "build_from_config",
           "load_checkpoint", "from_pretrained", "BASE_SEASON", "delta_scale", "season_length", "forecast"]
