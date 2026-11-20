"""Compatibility wrapper: delegates to app.verify."""
from app.verify import main

if __name__ == "__main__":
    raise SystemExit(main())
