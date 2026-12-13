"""CLI shim - logic lives in demand_forecast.train (runnable as
`python -m demand_forecast.train`)."""

from demand_forecast.train import main

if __name__ == "__main__":
    raise SystemExit(main())
