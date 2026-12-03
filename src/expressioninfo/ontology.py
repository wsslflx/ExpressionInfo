"""
Ontology helpers (Cell Ontology, UBERON) for mapping one atlas' labels onto another's.

A term from atlas X (e.g. a Census cell's CL term) is assigned to the MOST SPECIFIC target term (e.g. an HPA cell
type's CL term) that is the term itself or one of its ancestors. "Most specific" = no other matching target is a
descendant of it. When two matching targets are unrelated (neither is an ancestor of the other) the term is
ambiguous and stays unassigned, so a cell is never counted for two samples.
"""
from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import networkx as nx
import obonet

from .data import DATA_RAW

OBO_URLS = {"cl": "http://purl.obolibrary.org/obo/cl/cl-basic.obo",
            "uberon": "http://purl.obolibrary.org/obo/uberon/uberon-basic.obo"}


def load_obo(name: str, path: str | Path | None = None) -> nx.MultiDiGraph:
    """Read an OBO file (downloaded to data/raw/ on first use). obonet edges point child -> parent."""
    path = Path(path) if path else DATA_RAW / f"{name}-basic.obo"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(OBO_URLS[name], path)
    return obonet.read_obo(path)


def ancestors(graph: nx.MultiDiGraph, term: str, relations: tuple[str, ...] = ("is_a",)) -> set[str]:
    """The term itself and every term reachable child -> parent through the given relations."""
    if term not in graph:
        return {term}
    seen, stack = {term}, [term]
    while stack:
        t = stack.pop()
        for _, parent, rel in graph.out_edges(t, keys=True):
            if rel in relations and parent not in seen:
                seen.add(parent)
                stack.append(parent)
    return seen


def map_to_targets(graph: nx.MultiDiGraph, terms, targets, relations: tuple[str, ...] = ("is_a",)) -> dict[str, dict]:
    """For each term: {"target": most specific matching target or None, "candidates": all matching targets,
    "status": "mapped" | "ambiguous" | "unmapped"}."""
    targets = set(targets)
    anc_of_target = {t: ancestors(graph, t, relations) for t in targets}
    out = {}
    for term in terms:
        hits = ancestors(graph, term, relations) & targets
        # drop every hit that is a (strict) ancestor of another hit: keep the most specific ones
        best = {h for h in hits if not any(h != o and h in anc_of_target[o] for o in hits)}
        status = "unmapped" if not hits else ("mapped" if len(best) == 1 else "ambiguous")
        out[term] = {"target": next(iter(best)) if status == "mapped" else None, "candidates": sorted(hits), "status": status}
    return out


def label(graph: nx.MultiDiGraph, term: str) -> str | None:
    return graph.nodes[term].get("name") if term in graph else None


def search(graph: nx.MultiDiGraph, text: str, limit: int = 10) -> list[tuple[str, str]]:
    """Terms whose name or a synonym contains `text` (case-insensitive): a helper for curating mapping tables."""
    text = text.lower()
    hits = []
    for t, d in graph.nodes(data=True):
        names = [d.get("name", "")] + [s.split('"')[1] for s in d.get("synonym", []) if '"' in s]
        if any(text in n.lower() for n in names):
            hits.append((t, d.get("name", "")))
    return sorted(hits, key=lambda x: len(x[1]))[:limit]
