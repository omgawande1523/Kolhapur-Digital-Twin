"""Layer 2 -- Ingestion & preprocessing (Report Section 4).

THIS PACKAGE IS INTENTIONALLY EMPTY. Read this before looking for the code.

The report's Layer 2 has four boxes. Here is where each one actually ended up,
and why:

  * Scheduled connectors -> ``layer1_sources/`` (cdse.py, mpc.py, srtm_dem.py,
    imd_rainfall.py). Each source module both discovers and retrieves its own
    data; splitting "connect" from "fetch" across two packages would have added
    an indirection layer with nothing in it.

  * Radiometric & atmospheric correction -> NOT implemented here, because it is
    already done upstream. Sentinel-1 is consumed as RTC gamma0, which is
    calibrated, speckle-reduced and terrain-corrected by a documented ESA/ASF
    processor; Sentinel-2 is consumed as L2A, atmospherically corrected by
    Sen2Cor. Re-implementing either would mean replacing a validated processor
    with an unvalidated one. See the mpc.py module docstring for the full
    argument and its caveats.

  * Speckle filtering -> ``mpc.read_window_to_grid``, via Resampling.average
    when resampling 10 m gamma0 onto the 30 m analysis grid. Averaging ~9 input
    pixels per output cell is a genuine multi-look operation, not a cosmetic
    smoothing filter.

  * Common-grid resampling -> ``common/grid.py`` (resample_to_grid /
    read_window_to_grid). This is the single choke point every raster in the
    project passes through, which is what guarantees all layers are stackable
    as aligned numpy arrays.

  * Raw + processed data lake -> the data/raw -> data/interim -> data/processed
    directory split, with data/raw never written to by anything except the
    Layer-1 fetchers.

The package is kept in the tree so the code structure still maps one-to-one onto
the report's architecture diagram, and so that a future Phase-2 change -- for
example processing Level-1 GRD locally through ESA SNAP instead of relying on
pre-processed RTC -- has an obvious and correct home.
"""
