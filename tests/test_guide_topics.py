from __future__ import annotations

import typing

from atlas.agent.tools import satellite_guide
from atlas.geo import __main__ as geo_main


def test_guide_topics_consistent() -> None:
    packaged = list(geo_main._bodies())
    literal = typing.get_args(satellite_guide.SatelliteGuideInput.model_fields["topic"].annotation)
    assert tuple(packaged) == geo_main.TOPICS == satellite_guide._TOPICS == literal
    for topic in geo_main.TOPICS:
        assert geo_main.guide_text(topic).strip()
