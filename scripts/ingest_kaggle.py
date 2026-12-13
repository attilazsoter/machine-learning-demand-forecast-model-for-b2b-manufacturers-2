"""CLI shim - logic lives in demand_forecast.ingest (runnable as
`python -m demand_forecast.ingest`)."""

from demand_forecast.ingest import main

if __name__ == "__main__":
    raise SystemExit(main())
