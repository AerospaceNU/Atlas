from __future__ import annotations

import re
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from atlas.archive import PRODUCTS, UNMAPPED_SOURCES, SceneCard, product_for
from atlas.data.base import BBox, Scene
from atlas.data.registry import SOURCES

NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def scene(source: str, collection: str) -> Scene:
    return Scene(
        id="X",
        source=source,
        collection=collection,
        platform="p",
        datetime=datetime(2026, 1, 1, tzinfo=UTC),
        bbox=BBox(west=0, south=0, east=1, north=1),
    )


def test_every_registered_source_is_mapped_or_known_unmapped() -> None:
    unknown = set(SOURCES) - set(PRODUCTS) - UNMAPPED_SOURCES
    assert not unknown, (
        f"map these sources in archive/product.py, or list them as unmapped: {unknown}"
    )


def test_the_tables_name_only_registered_sources_and_never_overlap() -> None:
    assert set(PRODUCTS) <= set(SOURCES)
    assert set(SOURCES) >= UNMAPPED_SOURCES
    assert not set(PRODUCTS) & UNMAPPED_SOURCES


def test_a_mapped_client_default_collection_has_a_product() -> None:
    for source, collections in PRODUCTS.items():
        default = getattr(SOURCES[source], "default_collection", None)
        if isinstance(default, str):
            assert default in collections, f"{source} returns {default!r}, which is unmapped"


def test_product_names_follow_the_naming_rules() -> None:
    names = {name for collections in PRODUCTS.values() for name in collections.values()}
    assert all(NAME.fullmatch(name) for name in names)


def test_one_product_across_catalogs_has_one_name() -> None:
    assert product_for("sentinel2", "sentinel-2-l2a") == product_for(
        "earthsearch_sentinel2_l2a", "sentinel-2-l2a"
    )
    assert product_for("landsat8", "landsat-c2-l2") == product_for("landsat9", "landsat-c2-l2")


def test_grd_and_rtc_are_different_products() -> None:
    assert product_for("earthsearch_sentinel1_grd", "sentinel-1-grd") == "grd"
    assert product_for("sentinel1", "sentinel-1-rtc") == "rtc"


def test_unmapped_source_or_collection_has_no_product() -> None:
    assert product_for("naip", "naip") is None
    assert product_for("sentinel2", "some-other-collection") is None


def test_card_carries_the_product_and_a_key_with_its_satellite() -> None:
    card = SceneCard.from_scene(scene("sentinel2", "sentinel-2-l2a"))
    assert card.product == "l2a"
    assert card.product_key == ("sentinel2", "l2a")


def test_gedi_and_sentinel2_l2a_do_not_share_a_key() -> None:
    gedi = SceneCard.from_scene(scene("gedi", "GEDI02_A_002"))
    s2 = SceneCard.from_scene(scene("sentinel2", "sentinel-2-l2a"))
    assert gedi.product == s2.product == "l2a"
    assert gedi.product_key != s2.product_key


def test_an_unmapped_product_still_builds_a_card() -> None:
    card = SceneCard.from_scene(scene("naip", "naip"))
    assert card.product is None and card.product_key is None


@pytest.mark.parametrize("bad", ["L2A", "c2_l2", "-l2a", "l2a-", "c2 l2", ""])
def test_card_rejects_a_malformed_product(bad: str) -> None:
    good = SceneCard.from_scene(scene("sentinel2", "sentinel-2-l2a"))
    with pytest.raises(ValidationError):
        SceneCard.model_validate({**good.model_dump(), "product": bad})
