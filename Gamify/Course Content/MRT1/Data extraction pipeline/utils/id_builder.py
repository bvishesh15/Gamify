# ================================================================================
# utils/id_builder.py  --  Node ID and Section Number Builder
# ================================================================================
#
# PURPOSE:
#   Generates node_id strings and section_number strings that comply exactly
#   with the naming convention defined in Section 5 of
#   MRT1_Pipeline_Reference.md.  This is the SINGLE authoritative source for
#   ID generation -- no other module constructs node IDs manually.
#
# LOGICAL ALGORITHM:
#   IDBuilder is a STATEFUL class.  Instantiate one IDBuilder per topic
#   and call build() for each node in page order (top to bottom, left to right).
#   The instance maintains counters scoped to (parent_node_id, block_code) so
#   that FIG01 in section S01 and FIG01 in section S02 are independent.
#
#   ID Formula (Section 5 of Reference doc):
#       {subject_id}-{topic_id}-{SEGMENT}[-{SEGMENT}...]
#
#   Segment resolution rules (in order of precedence):
#     1. "intro"      --> fixed suffix INTRO  (no counters)
#     2. "conclusion" --> fixed suffix CONC   (no counters)
#     3. "section" / "subsection" --> S{NN} segments derived from section_number
#        e.g. "4.1"   --> S01
#             "4.1.2" --> S01-S02
#     4. Special blocks (definition, figure, in_brief, important, factfind,
#        check_understanding, activity, case_study):
#            parent_node_id + BLOCKCODE{NN}
#            where NN is a per-(parent, blockcode) counter starting at 01
#     5. test_your_knowledge --> build_tyk() uses a separate sequential counter
#
#   Section number string formula:
#       intro           --> "{topic_num}.intro"
#       conclusion      --> "{topic_num}.conc"
#       section N       --> "{topic_num}.{N}"         e.g. "4.1"
#       subsection N.M  --> "{topic_num}.{N}.{M}"     e.g. "4.1.2"
#       block P of type X in section N
#                       --> "{topic_num}.{N}.{abbrev}.{P}"
#       block in subsection N.M
#                       --> "{topic_num}.{N}.{M}.{abbrev}.{P}"
#
# PREREQUISITES:
#   - Python 3.10+
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  content_extractor.py, tyk_extractor.py
#   - Uses:     config.py (SUBJECT_ID constant)
#
# NOTES:
#   - All numeric suffixes are zero-padded to two digits: S01 not S1.
#   - Call reset() between topics if the same IDBuilder instance is ever reused
#     (the orchestrator creates a fresh IDBuilder per topic, so reset() is
#     provided as a safety net rather than a required step).
#   - The segment code lookup table _BLOCK_META is the canonical mapping from
#     data_type to (segment_code, section_abbrev).  Add new data_types here
#     if the vocabulary in Section 6 of the Reference doc is ever extended.
# ================================================================================

from __future__ import annotations

from config import SUBJECT_ID


# ---------------------------------------------------------------------------
# Block type metadata:  data_type  -->  (segment_code, section_abbrev)
# ---------------------------------------------------------------------------
# segment_code  : appended to parent_node_id  e.g. FIG01, IB01
# section_abbrev: used in the dotted section_number string  e.g. "fig", "brief"
# ---------------------------------------------------------------------------
_BLOCK_META: dict[str, tuple[str, str]] = {
    "definition":          ("DEF", "def"),
    "figure":              ("FIG", "fig"),
    "in_brief":            ("IB",  "brief"),
    "important":           ("IMP", "imp"),
    "factfind":            ("FF",  "ff"),
    "check_understanding": ("CYU", "cyu"),
    "activity":            ("ACT", "act"),
    "case_study":          ("CS",  "cs"),
}


class IDBuilder:
    """
    Stateful node-ID generator for one topic.

    Instantiate once per topic.  Call build() for each main-content node in
    page order, and build_tyk() for each TYK node in question order.
    """

    def __init__(self, topic_id: str, topic_number: int) -> None:
        """
        Args:
            topic_id:     Zero-padded topic string, e.g. "T04"
            topic_number: Integer topic number,     e.g. 4
        """
        self.topic_id     = topic_id        # e.g. "T04"
        self.topic_number = topic_number    # e.g. 4
        self.subject_id   = SUBJECT_ID      # "mrt1"

        # Block counter: keyed by (parent_node_id, segment_code) --> count
        self._counters: dict[tuple[str, str], int] = {}

        # TYK question counter (independent sequence)
        self._tyk_counter: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        node_type:      str,
        section_number: str,
        parent_node_id: str,
    ) -> tuple[str, str]:
        """
        Build (node_id, section_number_str) for one main-content node.

        Args:
            node_type:      data_type value e.g. "section", "figure", "in_brief"
            section_number: printed section number from the book e.g. "4.1", "4.1.2"
                            Pass "" for blocks that carry no section number of their own.
            parent_node_id: node_id of the parent node.
                            For top-level nodes this is the topic root e.g. "mrt1-T04".

        Returns:
            (node_id, section_number_str) -- both strings ready to write to JSON.
        """
        base = f"{self.subject_id}-{self.topic_id}"

        if node_type == "intro":
            return f"{base}-INTRO", f"{self.topic_number}.intro"

        if node_type == "conclusion":
            return f"{base}-CONC", f"{self.topic_number}.conc"

        if node_type in ("section", "subsection"):
            return self._build_section_id(base, section_number)

        if node_type in _BLOCK_META:
            return self._build_block_id(base, node_type, parent_node_id)

        # Unknown type -- should not happen if data_type vocab is respected
        return f"{base}-UNKNOWN", section_number

    def build_tyk(self) -> tuple[str, str]:
        """
        Build (node_id, section_number_str) for the next TYK node.
        Call once per question, in question order (Q1 first, Q19 last).

        Returns:
            (node_id, "0")  -- section_number for TYK nodes is always "0".
        """
        self._tyk_counter += 1
        base    = f"{self.subject_id}-{self.topic_id}"
        node_id = f"{base}-TYK{self._tyk_counter:02d}"
        return node_id, "0"

    def reset(self) -> None:
        """Reset all counters.  Use if reprocessing a topic from scratch."""
        self._counters.clear()
        self._tyk_counter = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_section_id(self, base: str, section_number: str) -> tuple[str, str]:
        """
        Convert a printed section_number into a node_id and section_number_str.

        Examples:
            "4.1"   --> ("mrt1-T04-S01",      "4.1")
            "4.1.2" --> ("mrt1-T04-S01-S02",  "4.1.2")
        """
        parts = section_number.split(".")
        # Drop the topic-number prefix (first element, e.g. "4")
        section_parts = parts[1:] if len(parts) > 1 else parts

        # Build S{NN} segments from numeric parts only
        segments = [f"S{int(p):02d}" for p in section_parts if p.isdigit()]

        if segments:
            node_id = base + "-" + "-".join(segments)
        else:
            # Fallback: if section_number is unparseable, derive from title context
            node_id = f"{base}-S00"

        return node_id, section_number

    def _build_block_id(
        self, base: str, node_type: str, parent_node_id: str
    ) -> tuple[str, str]:
        """
        Build node_id and section_number_str for a special block node.

        Counter is scoped to (parent_node_id, segment_code) so that each parent
        section independently counts its own FIG01, CYU01, IB01 etc.

        Examples:
            parent "mrt1-T04-S01", type "figure"
                --> node_id  = "mrt1-T04-S01-FIG01"
                --> sec_str  = "4.1.fig.1"

            parent "mrt1-T04-S01-S02", type "check_understanding"
                --> node_id  = "mrt1-T04-S01-S02-CYU01"
                --> sec_str  = "4.1.2.cyu.1"
        """
        seg_code, sec_abbrev = _BLOCK_META[node_type]

        key = (parent_node_id, seg_code)
        self._counters[key] = self._counters.get(key, 0) + 1
        count = self._counters[key]

        node_id = f"{parent_node_id}-{seg_code}{count:02d}"

        # Build section_number_str from the parent's section number
        parent_sec = self._reverse_section_number(parent_node_id)
        sec_str    = f"{parent_sec}.{sec_abbrev}.{count}"

        return node_id, sec_str

    def _reverse_section_number(self, parent_node_id: str) -> str:
        """
        Derive the dotted section_number string from a parent node_id.

        This is the inverse of _build_section_id -- needed to build the
        correct section_number_str for child block nodes.

        Examples:
            "mrt1-T04-S01"       --> "4.1"
            "mrt1-T04-S01-S02"   --> "4.1.2"
            "mrt1-T04"           --> "4"      (topic root)
        """
        prefix = f"{self.subject_id}-{self.topic_id}-"
        if not parent_node_id.startswith(prefix):
            # Parent is the topic root (e.g. "mrt1-T04")
            return str(self.topic_number)

        remainder = parent_node_id[len(prefix):]
        parts = remainder.split("-")

        # Extract only S{NN} segments (skip block code segments like FIG01)
        numeric_parts = []
        for part in parts:
            if part.startswith("S") and part[1:].isdigit():
                numeric_parts.append(str(int(part[1:])))

        if numeric_parts:
            return f"{self.topic_number}." + ".".join(numeric_parts)
        return str(self.topic_number)
