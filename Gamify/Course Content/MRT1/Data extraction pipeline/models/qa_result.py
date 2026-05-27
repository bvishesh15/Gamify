# ================================================================================
# models/qa_result.py  --  QA Result Dataclasses
# ================================================================================
#
# PURPOSE:
#   Defines the data models for representing quality-assurance results at
#   two levels of granularity:
#     - NodeQAResult   : per-node accuracy result (did this node pass?)
#     - TopicQAResult  : full-topic result across all four QA checks
#
#   These models are the communication contract between QAValidator and
#   RecursiveFixer.  QAValidator populates them; RecursiveFixer reads them
#   to know exactly which nodes to re-extract and why.
#
# LOGICAL ALGORITHM:
#   QAValidator produces one NodeQAResult per node (accuracy check via Gemini
#   image comparison) and populates the three aggregate checks on
#   TopicQAResult: coverage (Gemini image), structure (code-side), and
#   QA JSON completeness (code-side).
#
#   RecursiveFixer reads TopicQAResult.failing_nodes -- the derived list of
#   nodes that did not pass -- and re-extracts only those.  After each fix
#   batch, QAValidator re-runs on the fixed nodes only (targeted re-QA),
#   updates the existing NodeQAResult objects in place, and RecursiveFixer
#   checks all_passed again.
#
#   The pipeline completes (saves final JSON) only when all_passed is True
#   OR when every failing node has hit MAX_RETRIES (in which case those nodes
#   are marked "needs_review" in their MainNode/QANode and the pipeline still
#   saves -- no infinite loop possible).
#
# PREREQUISITES:
#   - Python 3.10+
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  qa_validator.py, recursive_fixer.py, orchestrator.py
#   - Uses:     nothing (no internal imports)
#
# NOTES:
#   - all_passed is the single completion gate. The orchestrator checks it
#     after every fix iteration to decide whether to proceed or retry.
#   - The summary() method produces the FINAL QA REPORT block that is both
#     printed to the console and saved as the _qa_report.txt file.
# ================================================================================

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Per-node result
# ---------------------------------------------------------------------------

@dataclass
class NodeQAResult:
    """
    QA accuracy result for one MainNode or QANode.

    accuracy_score is the 0-100 value returned by Gemini when it compares
    the extracted raw_text against the corresponding page images.
    """

    node_id:        str
    accuracy_score: float              # 0-100 from Gemini image QA
    issues:         List[str] = field(default_factory=list)
    passed:         bool      = False  # True when accuracy_score >= ACCURACY_THRESHOLD

    def to_dict(self) -> dict:
        return {
            "node_id":        self.node_id,
            "accuracy_score": self.accuracy_score,
            "issues":         self.issues,
            "passed":         self.passed,
        }


# ---------------------------------------------------------------------------
# Full-topic aggregated result
# ---------------------------------------------------------------------------

@dataclass
class TopicQAResult:
    """
    Aggregated QA result for a complete topic across all four checks.

    Check 1 -- Accuracy  : per-node verbatim check via Gemini image comparison
    Check 2 -- Coverage  : full-chapter completeness check via Gemini image
    Check 3 -- Structure : structural integrity via code-side validation
    Check 4 -- QA JSON   : TYK field completeness via code-side validation
    """

    topic_id: str

    # Check 1: per-node accuracy results
    node_results:      List[NodeQAResult] = field(default_factory=list)

    # Check 2: coverage
    coverage_passed:   bool       = False
    coverage_issues:   List[str]  = field(default_factory=list)

    # Check 3: structure
    structure_passed:  bool       = False
    structure_issues:  List[str]  = field(default_factory=list)

    # Check 4: QA JSON completeness
    qa_json_passed:    bool       = False
    qa_json_issues:    List[str]  = field(default_factory=list)

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def all_passed(self) -> bool:
        """
        The single completion gate.
        True only when ALL four checks are green.
        The orchestrator calls this to decide whether to save or retry.
        """
        accuracy_ok = all(r.passed for r in self.node_results)
        return (accuracy_ok
                and self.coverage_passed
                and self.structure_passed
                and self.qa_json_passed)

    @property
    def failing_nodes(self) -> List[NodeQAResult]:
        """
        All nodes that failed the accuracy check.
        This is the input list for RecursiveFixer on each retry cycle.
        """
        return [r for r in self.node_results if not r.passed]

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """
        Human-readable QA report.
        Printed to console at pipeline end and saved as _qa_report.txt.
        """
        passed_nodes  = sum(1 for r in self.node_results if r.passed)
        total_nodes   = len(self.node_results)
        accuracy_ok   = (passed_nodes == total_nodes)

        lines = [
            "",
            f"{'=' * 60}",
            f"  FINAL QA REPORT  --  MRT1 {self.topic_id}",
            f"{'=' * 60}",
            "",
            f"  Accuracy  : {'PASS' if accuracy_ok else 'FAIL'}"
            f"  ({passed_nodes}/{total_nodes} nodes passed)",
            f"  Coverage  : {'PASS' if self.coverage_passed else 'FAIL'}",
            f"  Structure : {'PASS' if self.structure_passed else 'FAIL'}",
            f"  QA JSON   : {'PASS' if self.qa_json_passed else 'FAIL'}",
            "",
            f"  Overall   : {'*** ALL PASS ***' if self.all_passed else '*** NEEDS REVIEW ***'}",
            "",
        ]

        # Coverage details
        if self.coverage_issues:
            lines.append("  Coverage issues:")
            for issue in self.coverage_issues:
                lines.append(f"    - {issue}")
            lines.append("")

        # Structure details
        if self.structure_issues:
            lines.append("  Structure issues:")
            for issue in self.structure_issues:
                lines.append(f"    - {issue}")
            lines.append("")

        # QA JSON details
        if self.qa_json_issues:
            lines.append("  QA JSON issues:")
            for issue in self.qa_json_issues:
                lines.append(f"    - {issue}")
            lines.append("")

        # Per-node accuracy failures
        failing = self.failing_nodes
        if failing:
            lines.append(f"  Accuracy failures ({len(failing)} nodes):")
            for r in failing:
                lines.append(f"    [{r.accuracy_score:.0f}/100]  {r.node_id}")
                for issue in r.issues:
                    lines.append(f"              {issue}")
            lines.append("")

        lines.append(f"{'=' * 60}")
        return "\n".join(lines)
