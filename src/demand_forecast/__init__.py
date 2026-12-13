"""Demand forecasting pipeline package.

Modules:
- data_io:      Supabase/Postgres connection + bulk COPY helper
- kaggle_data:  shared load/normalize rules for the Kaggle source dataset
- simulate:     causal supply-attribute simulation (backlog, channel inventory, high season)
- ingest:       CLI entry point - Kaggle download -> raw_kaggle
- train:        model training core + forecast publication
- variant:      tournament trainer for one experiment relation
- evaluate:     shared metric + feature-transform helpers (WMAPE, feature matrix)
"""

__version__ = "0.1.0"
