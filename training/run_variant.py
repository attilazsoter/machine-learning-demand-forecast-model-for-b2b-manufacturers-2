"""CLI shim - logic lives in demand_forecast.variant (runnable as
`python -m demand_forecast.variant`)."""

from demand_forecast.variant import main

if __name__ == "__main__":
    raise SystemExit(main())
