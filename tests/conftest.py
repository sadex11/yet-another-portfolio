import os
from pathlib import Path

#: The suite never reads the real config file, and runs against stand-in
#: providers beside the two connectors the repository ships.
os.environ["YAP_CONFIG"] = str(Path(__file__).parent / "no-such-config.toml")
os.environ["YAP_CONNECTORS"] = str(Path(__file__).parent / "connectors")
os.environ.pop("YAP_DB", None)
os.environ.pop("YAP_AGENT", None)

from collections.abc import Callable  # noqa: E402

import pytest  # noqa: E402

from yap.core import connectors  # noqa: E402

# Makes ``yap_ext.<name>`` importable in test modules.
for _connector in connectors.load().values():
    connectors.package(_connector)


@pytest.fixture
def fake_fx() -> Callable[[float, str, str], float]:
    rates = {
        ("EUR", "EUR"): 1.0,
        ("EUR", "CZK"): 25.0,
        ("EUR", "USD"): 1.1,
        ("CZK", "CZK"): 1.0,
        ("USD", "USD"): 1.0,
    }

    def convert(amount: float, from_ccy: str, to_ccy: str) -> float:
        return amount * rates[(from_ccy, to_ccy)]

    return convert
