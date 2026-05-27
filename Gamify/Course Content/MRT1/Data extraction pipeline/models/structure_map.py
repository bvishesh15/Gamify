# ================================================================================
# models/structure_map.py  --  Structure Map Dataclasses
# ================================================================================
#
# PURPOSE:
#   Defines StructureNode and StructureMap -- the transient data models that
#   represent the raw structural analysis of a topic before full content
#   extraction begins.  The StructureMap is the output of Phase 2
#   (Structure Scan) and the direct input to Phase 3 (Content Extraction).
#
# LOGICAL ALGORITHM:
#   Phase 2 (StructureScanner) sends ALL topic page images in one Gemini call
#   and receives back a JSON array.  Each item in that array becomes one
#   StructureNode.  The StructureMap wraps that list with topic-level metadata.
#
#   Each StructureNode carries enough information to:
#     1. Determine the exact page range for its content extraction call
#        (enabling precise multi-page batching -- no context bleed).
#     2. Determine the node type and hierarchy for correct node ID generation.
#     3. Identify the parent node so the IDBuilder can scope block counters.
#
#   After Phase 2, the StructureMap is persisted to:
#       workdir/{topic_id}/structure_map.json
#   so the pipeline can resume from Phase 3 if interrupted.
#
# PREREQUISITES:
#   - Python 3.10+
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  structure_scanner.py, content_extractor.py, id_builder.py,
#               orchestrator.py
#   - Uses:     nothing (no internal imports)
#
# NOTES:
#   - This is a TRANSIENT model -- it is not part of the final deliverable.
#     Only _main.json and _qa.json are deliverables.
#   - parent_section_number uses the same dot-notation as section_number
#     (e.g. "4.1" is the parent_section_number for a CYU inside section 4.1).
#   - Gemini may occasionally mis-identify a page boundary by +/-1 page.
#     ContentExtractor tolerates this gracefully by loading the pages Gemini
#     specified; the QA phase catches any resulting inaccuracies.
# ================================================================================

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class StructureNode:
    """
    A single structural element identified during the Phase 2 full-chapter scan.

    Gemini returns one of these per detected element when given all page images.
    The fields map directly to what the structure-scan prompt requests.
    """

    node_type:             str            # maps to a data_type vocabulary value
    title:                 str            # exact heading as printed in the book
    page_start:            int            # book page number (as printed)
    page_end:              int            # book page number (as printed)
    section_number:        str   = ""     # printed section number e.g. "4.1", "4.1.2"
    parent_section_number: Optional[str] = None  # section_number of parent; None if top-level
    hierarchy_level:       int   = 1      # 1=top-level, 2=subsection/block, 3=nested block

    # ------------------------------------------------------------------
    # Serialisation (for workdir state persistence)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "node_type":             self.node_type,
            "title":                 self.title,
            "page_start":            self.page_start,
            "page_end":              self.page_end,
            "section_number":        self.section_number,
            "parent_section_number": self.parent_section_number,
            "hierarchy_level":       self.hierarchy_level,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StructureNode":
        return cls(
            node_type             = d.get("node_type", "section"),
            title                 = d.get("title", ""),
            page_start            = int(d.get("page_start", 0)),
            page_end              = int(d.get("page_end", 0)),
            section_number        = str(d.get("section_number", "")),
            parent_section_number = d.get("parent_section_number"),
            hierarchy_level       = int(d.get("hierarchy_level", 1)),
        )


@dataclass
class StructureMap:
    """
    Complete structural analysis of one topic -- the output of Phase 2.

    Wraps an ordered list of StructureNodes with topic-level metadata.
    The ordering of nodes matches their page order in the book.
    """

    topic_id:   str                                           # e.g. "T04"
    page_start: int                                           # first book page of the topic
    page_end:   int                                           # last book page of the topic
    nodes:      List[StructureNode] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Serialisation (for workdir state persistence)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "topic_id":   self.topic_id,
            "page_start": self.page_start,
            "page_end":   self.page_end,
            "nodes":      [n.to_dict() for n in self.nodes],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StructureMap":
        nodes = [StructureNode.from_dict(n) for n in d.get("nodes", [])]
        return cls(
            topic_id   = d["topic_id"],
            page_start = int(d["page_start"]),
            page_end   = int(d["page_end"]),
            nodes      = nodes,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.nodes)

    def non_tyk_nodes(self) -> List[StructureNode]:
        """Return only main-content nodes (excludes test_your_knowledge)."""
        return [n for n in self.nodes if n.node_type != "test_your_knowledge"]

    def tyk_nodes(self) -> List[StructureNode]:
        """Return only Test Your Knowledge structural entries."""
        return [n for n in self.nodes if n.node_type == "test_your_knowledge"]
