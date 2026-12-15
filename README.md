# WindStormLossCH: a simple winter windstorm loss model for Switzerland

End-to-end catastrophe model built with [CLIMADA](https://github.com/CLIMADA-project/climada_python):
ERA5 storm footprints from Copernicus C3S (1979–2025), LitPop exposure, Welker damage function.

**Status (December 2026):** hazard, exposure and vulnerability are done (notebook sections 1–3),
including the correction of missing and double-counted storms and a gust-bias sensitivity analysis.
In progress: calibration against cantonal building insurers' losses, exceedance curves,
200-year loss and reinsurance layer pricing (notebook sections 4 and 5).
