# Numerical figure inputs

The CSV files here are unchanged copies of the audited final figure data. Original and packaged SHA256 values are recorded in `../../figures/provenance.json`.

`anchor_candidates/validation_public.json` is an explicitly reduced numerical validation record containing only counts, thresholds, scope, readiness and the source CSV hash. It excludes machine paths and connection records.

No model inference or frame selection is performed by the lightweight renderers. `trajectories/selected_tracks.csv` contains UTM coordinates for the three explicitly selected favorable examples; the map is an external dependency. `robustness/plot_points.csv` contains 33 ME/MedE/P95 points for the persistent-bias and outage panels, with full-precision values and their verified rounded display labels.

Do not treat these figure tables as a replacement for raw per-frame predictions when recomputing the paper's statistics. The statistics reproduction workflow is separate.
