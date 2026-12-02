"""Print environment/version info as JSON.
Usage: python scripts/record_env.py > results/env_YYYYMMDD.json"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common.envinfo import collect  # noqa: E402

print(json.dumps(collect(), indent=2))
