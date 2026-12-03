"""Normalized product names, so conversion code does not depend on the catalog.

A product is what a scene's data *is*, as converters and defaults need it:
``l2a``, ``rtc``, ``c2-l2``. The same product served by two catalogs has one
name. A product name is never meaningful on its own: GEDI and Sentinel-2 both
have an ``l2a``. Key anything that depends on it (defaults, role overrides,
converters) on ``(satellite, product)``, as :attr:`SceneCard.product_key` does.

Naming rules:

* Lowercase, hyphen-separated.
* Use the provider's own product code when there is one (MODIS short names,
  ICESat-2 ATL numbers).
* Split two collections into different products only if they convert
  differently. GRD and RTC are different; two catalogs serving Sentinel-2 L2A
  are the same.
* Versions (processing baseline, collection number) belong in
  ``processing_version``, never in the name.

A source with no entry has no product. Its cards still build, and search still
works; only conversion has nothing to key on.
"""

from __future__ import annotations

# Registry source key -> {catalog collection -> product}.
PRODUCTS: dict[str, dict[str, str]] = {
    # Sentinel-2
    "sentinel2": {"sentinel-2-l2a": "l2a"},
    "earthsearch_sentinel2_l2a": {"sentinel-2-l2a": "l2a"},
    "deafrica_s2": {"s2_l2a": "l2a"},
    # Landsat
    "landsat8": {"landsat-c2-l2": "c2-l2"},
    "landsat9": {"landsat-c2-l2": "c2-l2"},
    "landsat_c2_l1": {"landsat-c2-l1": "c2-l1"},
    # Sentinel-1
    "earthsearch_sentinel1_grd": {"sentinel-1-grd": "grd"},
    "sentinel1": {"sentinel-1-rtc": "rtc"},
    # MODIS and VIIRS: provider short names
    "pc_modis_09a1": {"modis-09A1-061": "mod09a1"},
    "pc_modis_13q1": {"modis-13Q1-061": "mod13q1"},
    "pc_modis_14a1": {"modis-14A1-061": "mod14a1"},
    "viirs_vnp09ga": {"VNP09GA.v002": "vnp09ga"},
    # Lidar and altimetry
    "gedi": {"GEDI02_A_002": "l2a"},
    "icesat2_atl03": {"ATL03_007": "atl03"},
    # Sentinel-3 and Sentinel-5P
    "cdse_sentinel3_olci": {"sentinel-3-olci-1-efr-ntc": "olci-l1"},
    "cdse_sentinel3_slstr_lst": {"sentinel-3-sl-2-lst-ntc": "slstr-l2-lst"},
    "cdse_sentinel3_sral": {"sentinel-3-sr-2-wat-ntc": "sral-l2"},
    "cdse_sentinel5p_no2": {"sentinel-5p-l2-no2-offl": "l2-no2"},
    "cdse_sentinel5p_ch4": {"sentinel-5p-l2-ch4-offl": "l2-ch4"},
    "cdse_sentinel5p_co": {"sentinel-5p-l2-co-offl": "l2-co"},
}

# Sources deliberately without a product yet, each to be named as its client
# is mapped. A test fails on any registered source in neither this set nor
# ``PRODUCTS``, so a new client cannot slip in unmapped by accident.
UNMAPPED_SOURCES: frozenset[str] = frozenset(
    {
        "alos_fnf",
        "alos_palsar",
        "amazonia1_wfi",
        "aster",
        "cbers4_mux",
        "cdse_clms_burnt_area",
        "cdse_sentinel3_slstr_frp",
        "cop_dem",
        "cop_dem_90",
        "dea_s2_ard",
        "dea_s2b_ard",
        "esa_worldcover",
        "firms_landsat",
        "firms_modis",
        "firms_viirs",
        "firms_viirs_noaa20",
        "firms_viirs_noaa21",
        "fldas",
        "gibs_aqua_truecolor",
        "gibs_black_marble",
        "gibs_flood_3day",
        "gibs_modis_truecolor",
        "gibs_night_lights",
        "gibs_snow",
        "gibs_thermal",
        "gibs_viirs_truecolor",
        "goes",
        "goes_cmi",
        "himawari",
        "hls_landsat",
        "hls_sentinel",
        "io_lulc_annual",
        "maxar_opendata",
        "modis_active_fire",
        "modis_land_cover",
        "modis_surface",
        "modis_vegetation",
        "mrms_qpe_24h",
        "naip",
        "nasadem",
        "smap_l3",
    }
)


def product_for(source: str, collection: str) -> str | None:
    """Return the normalized product of a catalog entry, or None when unmapped."""
    return PRODUCTS.get(source, {}).get(collection)
