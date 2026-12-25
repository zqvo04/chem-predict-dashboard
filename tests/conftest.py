"""The suite is offline, and this is what enforces it rather than hoping.

Four call sites in `src/` reach the network, each behind a seam its tests replace:
`external._download` (the one module that fetches the external benchmarks),
`chembl_client` and `pubchem_client`, and `models/property_models`. Replacing the seam
is a convention, and a convention is kept only until someone calls `fetch_proteins` or
`chembl_client` directly from a test: the suite then quietly starts depending on a
network, and nobody finds out until it is run somewhere without one — or until a test
asserts against whatever a live service returned that day.

All four call `requests.get` through the module attribute, which is why patching that
one name covers every one of them.

So `requests.get` is replaced for every test with a function that fails the test,
naming the URL it was called with. A test that means to reach a real service says so
with `@pytest.mark.live_network` — grep that marker for the current list rather than
trusting a count written here; today it is the deliberate live integration tests of the
ChEMBL client, the model trainer, the screening pipeline and the PubChem name lookup,
each of which skips itself when its own service is unreachable.

A test that needs a *fake* response still monkeypatches its own seam as before — its
`setattr` runs after this fixture's and wins. This guard is the floor, not a mock.
"""
from __future__ import annotations

import pytest
import requests


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "live_network: deliberately reaches a real service; exempt from the "
        "offline guard in tests/conftest.py",
    )


@pytest.fixture(autouse=True)
def _offline(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that reaches the real `requests.get`."""
    if "live_network" in request.keywords:
        return

    def _refuse(url: object = None, *args: object, **kwargs: object) -> None:
        raise AssertionError(
            f"this test reached the network: requests.get({url!r}). Replace the "
            "module's seam (external._download, pubchem_client._get, ...) with a "
            "stub, or mark the test @pytest.mark.live_network if it is meant to "
            "reach a real service."
        )

    monkeypatch.setattr(requests, "get", _refuse)
