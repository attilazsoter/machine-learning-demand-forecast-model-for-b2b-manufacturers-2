"""CLI shim - logic lives in demand_forecast.simulate (runnable as
`python -m demand_forecast.simulate`)."""

from demand_forecast.simulate import main

if __name__ == "__main__":
    raise SystemExit(main())
