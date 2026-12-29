"""Reproduzierbares NK-Zinsmodell; keine Netzwerkzugriffe beim Import."""

from .v4 import (IndicatorSpec, RealtimePanel, build_realtime_panel,
                 fit_structural_v4, forecast_v4)

__all__ = ["IndicatorSpec", "RealtimePanel", "build_realtime_panel",
           "fit_structural_v4", "forecast_v4"]
__version__ = "0.4.0"
