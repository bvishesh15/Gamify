# ================================================================================
# models/node.py  --  Core Node Dataclasses for the MRT1 Extraction Pipeline
# ================================================================================
#
# PURPOSE:
#   Defines the two canonical data models that flow through the entire pipeline:
#     - MainNode  : a single extracted content node written to _main.json
#     - QANode    : a Test Your Knowledge node written to _qa.json
#
#   These dataclasses are the single source of truth for schema conformance.
#   Every pipeline stage produces and consumes these objects -- never raw dicts.
#   The to_dict() method on each class produces exactly the JSON schema defined
#   in Sections 4.2 and 4.3 of MRT1_Pipeline_Reference.md.
#
# LOGICAL ALGORITHM:
#   Pure data containers only (Python dataclasses).  No business logic lives
#   here.  The two pipeline-internal fields (status, retry_count) track the
#   QA lifecycle of each node:
#     - status      : "ok" until RecursiveFixer exhausts MAX_RETRIES,
#                     then set to "needs_review" so the pipeline can still
#                     complete without hanging.
#     - retry_count : incremented by RecursiveFixer on each re-extraction
#                     attempt.  Used to enforce the MAX_RETRIES ceiling.
#   Both internal fields are stripped from final JSON output by to_dict().
#
# PREREQUISITES:
#   - Python 3.10+  (dataclasses, Optional from typing)
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  content_extractor.py, tyk_extractor.py, qa_validator.py,
#               recursive_fixer.py, json_builder.py, orchestrator.py
#   - Uses:     nothing (no internal imports)
#
# NOTES:
#   - image_path is set only for figure nodes (data_type == "figure") and is
#     populated by json_builder.py after PageRenderer saves the figure PNG.
#     For all other nodes it stays None and is excluded from the JSON output.
#   - section_number is stored as a string (e.g. "3.1", "3.1.cyu.1") not int,
#     despite the Reference doc listing it as int for top-level sections.
#     The actual existing JSON files use dotted strings throughout, so strings
#     are the correct type here.
# ================================================================================

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Main content node  (Section 4.2 of MRT1_Pipeline_Reference.md)
# ---------------------------------------------------------------------------

@dataclass
class MainNode:
    """
    One extracted content node destined for the _main.json file.

    Fields prefixed with '_pipeline_' are internal tracking fields and are
    never written to the final JSON output.
    """

    # --- Schema fields (written to JSON) ---
    node_id:           str
    subject_id:        str            = "mrt1"
    topic_number:      int            = 0
    section_number:    str            = ""
    parent_section:    str            = ""
    hierarchy_level:   int            = 1
    data_type:         str            = ""
    section_title_raw: str            = ""
    page_start:        int            = 0
    page_end:          int            = 0
    raw_text:          str            = ""
    para_text:         str            = ""
    image_path:        Optional[str]  = None   # figure nodes only

    # --- Pipeline-internal fields (stripped from JSON output) ---
    status:            str            = "ok"   # "ok" | "needs_review"
    retry_count:       int            = 0

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Produce a JSON-ready dict that matches the Section 4.2 schema exactly.
        Pipeline-internal fields (status, retry_count) are excluded.
        image_path is included only when set (figure nodes).
        """
        d: dict = {
            "node_id":           self.node_id,
            "subject_id":        self.subject_id,
            "topic_number":      self.topic_number,
            "section_number":    self.section_number,
            "parent_section":    self.parent_section,
            "hierarchy_level":   self.hierarchy_level,
            "data_type":         self.data_type,
            "section_title_raw": self.section_title_raw,
            "page_start":        self.page_start,
            "page_end":          self.page_end,
            "raw_text":          self.raw_text,
            "para_text":         self.para_text,
        }
        if self.image_path is not None:
            d["image_path"] = self.image_path
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "MainNode":
        """Reconstruct a MainNode from a previously serialised dict (e.g. draft JSON)."""
        return cls(
            node_id           = d.get("node_id", ""),
            subject_id        = d.get("subject_id", "mrt1"),
            topic_number      = d.get("topic_number", 0),
            section_number    = str(d.get("section_number", "")),
            parent_section    = d.get("parent_section", ""),
            hierarchy_level   = d.get("hierarchy_level", 1),
            data_type         = d.get("data_type", ""),
            section_title_raw = d.get("section_title_raw", ""),
            page_start        = d.get("page_start", 0),
            page_end          = d.get("page_end", 0),
            raw_text          = d.get("raw_text", ""),
            para_text         = d.get("para_text", ""),
            image_path        = d.get("image_path"),
            status            = d.get("status", "ok"),
            retry_count       = d.get("retry_count", 0),
        )


# ---------------------------------------------------------------------------
# QA (Test Your Knowledge) node  (Section 4.3 of MRT1_Pipeline_Reference.md)
# ---------------------------------------------------------------------------

@dataclass
class QANode:
    """
    One Test Your Knowledge node destined for the _qa.json file.
    question_raw and answer_raw are always verbatim.
    para_text is the only field where rewriting is permitted.
    """

    # --- Schema fields (written to JSON) ---
    node_id:           str
    subject_id:        str            = "mrt1"
    topic_number:      int            = 0
    section_number:    str            = "0"
    parent_section:    str            = ""
    hierarchy_level:   int            = 2
    data_type:         str            = "test_your_knowledge"
    section_title_raw: str            = "Test your knowledge"
    page_start:        int            = 0
    page_end:          int            = 0
    question_raw:      str            = ""
    options_raw:       Optional[str]  = None   # None for open-ended questions
    answer_raw:        str            = ""
    para_text:         str            = ""

    # --- Pipeline-internal fields (stripped from JSON output) ---
    status:            str            = "ok"
    retry_count:       int            = 0

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Produce a JSON-ready dict matching the Section 4.3 schema exactly.
        options_raw is always included (even when None) per the schema spec.
        """
        return {
            "node_id":           self.node_id,
            "subject_id":        self.subject_id,
            "topic_number":      self.topic_number,
            "section_number":    self.section_number,
            "parent_section":    self.parent_section,
            "hierarchy_level":   self.hierarchy_level,
            "data_type":         self.data_type,
            "section_title_raw": self.section_title_raw,
            "page_start":        self.page_start,
            "page_end":          self.page_end,
            "question_raw":      self.question_raw,
            "options_raw":       self.options_raw,
            "answer_raw":        self.answer_raw,
            "para_text":         self.para_text,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "QANode":
        """Reconstruct a QANode from a previously serialised dict."""
        return cls(
            node_id           = d.get("node_id", ""),
            subject_id        = d.get("subject_id", "mrt1"),
            topic_number      = d.get("topic_number", 0),
            section_number    = str(d.get("section_number", "0")),
            parent_section    = d.get("parent_section", ""),
            hierarchy_level   = d.get("hierarchy_level", 2),
            data_type         = d.get("data_type", "test_your_knowledge"),
            section_title_raw = d.get("section_title_raw", "Test your knowledge"),
            page_start        = d.get("page_start", 0),
            page_end          = d.get("page_end", 0),
            question_raw      = d.get("question_raw", ""),
            options_raw       = d.get("options_raw"),
            answer_raw        = d.get("answer_raw", ""),
            para_text         = d.get("para_text", ""),
            status            = d.get("status", "ok"),
            retry_count       = d.get("retry_count", 0),
        )
