from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from atlas.archive.card import SceneCard, make_index_id
from atlas.archive.store import CardStore

if TYPE_CHECKING:
    from atlas.compile.product import SceneCatalog, SourceScenes
    from atlas.data.base import Scene


@dataclass(frozen=True)
class SkippedScene:
    """A scene that could not become a card, and why.

    Attributes:
        source: Registry key of the source that returned the scene.
        scene_id: Provider scene id.
        reason: First line of the validation error. Never a URL or a query.
    """

    source: str
    scene_id: str
    reason: str


@dataclass(frozen=True)
class CardBatch:
    """Cards built from one search, and the scenes that were left out.

    Attributes:
        cards: One card per distinct index id, in the order first seen. When a
            search returns the same scene twice, the later copy wins.
        skipped: Scenes that could not become a card. A failed source has no
            scenes and so adds nothing here.
    """

    cards: list[SceneCard] = field(default_factory=list)
    skipped: list[SkippedScene] = field(default_factory=list)


def cards_from_catalog(catalog: SceneCatalog) -> CardBatch:
    """Build a card for every scene in a search result.

    A scene with no ``source`` or ``collection`` takes them from the source
    that returned it, because some clients leave them empty. A scene that still
    cannot form a card is reported in ``skipped`` and does not stop the others.
    """
    built: dict[str, SceneCard] = {}
    skipped: list[SkippedScene] = []
    for src in catalog.sources:
        if src.error is not None:
            continue
        for scene in src.scenes:
            filled = with_source_defaults(scene, src)
            try:
                card = SceneCard.from_scene(filled)
            except ValueError as exc:
                reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                skipped.append(SkippedScene(src.source, scene.id, reason))
                continue
            built.pop(card.index_id, None)
            built[card.index_id] = card
    return CardBatch(cards=list(built.values()), skipped=skipped)


def with_source_defaults(scene: Scene, src: SourceScenes) -> Scene:
    """``scene`` with an empty ``source`` or ``collection`` taken from ``src``.

    Some clients leave them empty; the source that returned the scene knows them.
    """
    updates: dict[str, str] = {}
    if not scene.source and src.source:
        updates["source"] = src.source
    if not scene.collection and src.collection:
        updates["collection"] = src.collection
    return scene.model_copy(update=updates) if updates else scene


def record_catalog(store: CardStore, catalog: SceneCatalog) -> CardBatch:
    """Build cards from a search result and put them in ``store``."""
    batch = cards_from_catalog(catalog)
    store.put_many(batch.cards)
    return batch


def record_clear_fraction(store: CardStore, scene: Scene, fraction: float) -> bool:
    """Set ``clear_fraction`` on the stored card for ``scene``.

    Returns:
        False when the store holds no live card for the scene, for example when
        the search that built it ran without a store or the card expired.
    """
    found = store.lookup(make_index_id(scene.source, scene.collection, scene.id)).card
    if found is None:
        return False
    store.put(found.model_copy(update={"clear_fraction": fraction}))
    return True
