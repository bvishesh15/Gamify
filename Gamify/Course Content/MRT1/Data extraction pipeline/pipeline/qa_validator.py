# ================================================================================
# pipeline/qa_validator.py  --  Quality Assurance Validator  (Phase 4)
# ================================================================================
#
# PURPOSE:
#   Performs Phase 4: validates the quality of the extracted JSON across all
#   four QA checks defined in Section 8 of MRT1_Pipeline_Reference.md:
#
#     Check 1 -- Accuracy   : per-node verbatim accuracy via Gemini image comparison
#     Check 2 -- Coverage   : full-chapter completeness check via Gemini image
#     Check 3 -- Structure  : structural integrity via code-side validation
#     Check 4 -- QA JSON    : TYK field completeness via code-side validation
#
#   The QA phase is fully IMAGE-BASED -- no pdfplumber is used anywhere.
#   This matches the extraction approach and is more reliable for a book with
#   complex layout (coloured boxes, tables, multi-column text).
#
# LOGICAL ALGORITHM:
#   validate_full():
#     1. Run code-side structure check on all main nodes.
#     2. Run code-side QA JSON check on all TYK nodes.
#     3. Run per-node Gemini accuracy checks (one call per node).
#        Each call sends the node's page images + its raw_text and asks
#        Gemini whether the text matches the book verbatim.
#     4. Run one Gemini coverage check (all pages + compact nodes summary).
#     5. Populate and return a TopicQAResult.
#
#   validate_nodes() (used by RecursiveFixer):
#     Re-runs ONLY the accuracy check for a specific subset of nodes,
#     updating their NodeQAResult objects in the existing TopicQAResult.
#     Does NOT re-run coverage, structure, or QA JSON checks.
#
# PREREQUISITES:
#   - Phase 3 (ContentExtractor) and TYKExtractor must be complete.
#   - page_paths available from PageRenderer.
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:   orchestrator.py, recursive_fixer.py
#   - Uses:      gemini/client.py, gemini/prompts.py
#                models/node.py (MainNode, QANode)
#                models/qa_result.py (TopicQAResult, NodeQAResult)
#                config.py (ACCURACY_THRESHOLD, SUBJECT_ID, WORKDIR)
#                utils/logger.py
#
# NOTES:
#   - The accuracy check makes ONE Gemini call per node. For a 45-node topic
#     this is 45 API calls -- at CALL_DELAY_SECONDS=4, roughly 3-4 minutes.
#   - The coverage check sends all page images in one call. It may miss elements
#     that are very small or stylistically unusual -- the per-node accuracy check
#     is the primary safety net.
#   - ALLOWED_DATA_TYPES and ALLOWED_PARENT_PATTERN are kept in sync with
#     Section 6 and Section 5 of the Reference doc respectively.
# ================================================================================

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

import config
from gemini.client import GeminiClient
from gemini.prompts import PromptLibrary
from models.node import MainNode, QANode
from models.qa_result import NodeQAResult, TopicQAResult
from utils.logger import get_logger


# Allowed data_type values (Section 6 of Reference doc)
_ALLOWED_DATA_TYPES = frozenset({
    "intro", "section", "subsection", "definition", "figure",
    "in_brief", "important", "factfind", "check_understanding",
    "activity", "case_study", "conclusion", "test_your_knowledge",
})

# Valid parent_section pattern: "mrt1-T{NN}" or a full node_id
_PARENT_PATTERN = re.compile(r"^mrt1-T\d{2}")


class QAValidator:
    """
    Phase 4: Runs all four QA checks and returns a TopicQAResult.
    """

    def __init__(self, client: GeminiClient) -> None:
        """
        Args:
            client: Shared GeminiClient instance.
        """
        self._client = client
        self._logger = get_logger()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate_full(
        self,
        topic_id:    str,
        topic_number: int,
        main_nodes:  list[MainNode],
        qa_nodes:    list[QANode],
        page_paths:  dict[int, Path],
        page_start:  int,
        page_end:    int,
    ) -> TopicQAResult:
        """
        Run all four QA checks for a complete topic extraction.

        Args:
            topic_id:     Zero-padded topic string e.g. "T04".
            topic_number: Integer topic number.
            main_nodes:   List of MainNode objects from ContentExtractor.
            qa_nodes:     List of QANode objects from TYKExtractor.
            page_paths:   Mapping {book_page: PNG_path} from PageRenderer.
            page_start:   First book page of the topic.
            page_end:     Last book page of the topic.

        Returns:
            TopicQAResult populated with results from all four checks.
        """
        result = TopicQAResult(topic_id=topic_id)

        # --- Check 3: Structure (code-side, fast, run first) ---
        self._logger.info("[Phase 4] Check 3/4: Structure integrity ...")
        result.structure_passed, result.structure_issues = self._check_structure(
            main_nodes, topic_id
        )
        self._log_check_result("Structure", result.structure_passed, result.structure_issues)

        # --- Check 4: QA JSON (code-side, fast) ---
        self._logger.info("[Phase 4] Check 4/4: QA JSON completeness ...")
        result.qa_json_passed, result.qa_json_issues = self._check_qa_json(qa_nodes)
        self._log_check_result("QA JSON", result.qa_json_passed, result.qa_json_issues)

        # --- Check 1: Per-node Accuracy (Gemini, slowest -- one call per node) ---
        self._logger.info(
            f"[Phase 4] Check 1/4: Accuracy ({len(main_nodes)} nodes) ..."
        )
        result.node_results = self._check_accuracy_all(main_nodes, page_paths)
        passed_count = sum(1 for r in result.node_results if r.passed)
        self._logger.info(
            f"[Phase 4] Accuracy: {passed_count}/{len(result.node_results)} nodes passed."
        )

        # --- Check 2: Coverage (Gemini, one call with all pages) ---
        self._logger.info("[Phase 4] Check 2/4: Coverage ...")
        result.coverage_passed, result.coverage_issues = self._check_coverage(
            main_nodes, page_paths, topic_number, page_start, page_end
        )
        self._log_check_result("Coverage", result.coverage_passed, result.coverage_issues)

        self._logger.info(result.summary())
        return result

    def validate_nodes(
        self,
        nodes:       list[MainNode],
        page_paths:  dict[int, Path],
        qa_result:   TopicQAResult,
    ) -> None:
        """
        Re-run ONLY the accuracy check for a specific subset of nodes.
        Updates the existing NodeQAResult entries in qa_result.node_results in place.

        Called by RecursiveFixer after each fix cycle to re-evaluate fixed nodes.

        Args:
            nodes:      Subset of MainNode objects that were just re-extracted.
            page_paths: Mapping {book_page: PNG_path}.
            qa_result:  TopicQAResult to update in place.
        """
        self._logger.info(
            f"[Phase 4 re-QA] Checking {len(nodes)} fixed nodes ..."
        )
        # Build a lookup of existing results
        existing: dict[str, NodeQAResult] = {
            r.node_id: r for r in qa_result.node_results
        }

        new_results = self._check_accuracy_all(nodes, page_paths)

        for new_r in new_results:
            if new_r.node_id in existing:
                # Update in place
                existing[new_r.node_id].accuracy_score = new_r.accuracy_score
                existing[new_r.node_id].issues         = new_r.issues
                existing[new_r.node_id].passed         = new_r.passed
            else:
                qa_result.node_results.append(new_r)

        passed = sum(1 for r in new_results if r.passed)
        self._logger.info(
            f"[Phase 4 re-QA] {passed}/{len(new_results)} re-checked nodes now pass."
        )

    # ------------------------------------------------------------------
    # Check 1: Per-node accuracy (Gemini image comparison)
    # ------------------------------------------------------------------

    def _check_accuracy_all(
        self, nodes: list[MainNode], page_paths: dict[int, Path]
    ) -> list[NodeQAResult]:
        """Run accuracy check for every node in the list."""
        results: list[NodeQAResult] = []
        for idx, node in enumerate(nodes, start=1):
            self._logger.debug(
                f"  Accuracy {idx}/{len(nodes)}: {node.node_id}"
            )
            result = self._check_node_accuracy(node, page_paths)
            results.append(result)
            status = "PASS" if result.passed else f"FAIL ({result.accuracy_score:.0f}/100)"
            self._logger.info(
                f"  [{status:12s}]  {node.node_id}"
            )
        return results

    def _check_node_accuracy(
        self, node: MainNode, page_paths: dict[int, Path]
    ) -> NodeQAResult:
        """
        Check one node's raw_text accuracy via Gemini image comparison.
        Sends the node's page images + raw_text and asks Gemini to score verbatim match.
        """
        images = self._load_images(page_paths, node.page_start, node.page_end)

        try:
            prompt  = PromptLibrary.qa_accuracy(
                node_id    = node.node_id,
                node_type  = node.data_type,
                page_start = node.page_start,
                page_end   = node.page_end,
                raw_text   = node.raw_text,
            )
            response = self._client.call_json(prompt, images)

            score  = float(response.get("accuracy_score", 0))
            issues = [str(i) for i in response.get("issues", [])]
            passed = bool(response.get("passed", False)) or score >= config.ACCURACY_THRESHOLD

        except Exception as exc:
            self._logger.warning(
                f"  Accuracy check API error for {node.node_id}: {exc}"
            )
            score  = 0.0
            issues = [f"API error during QA: {str(exc)[:100]}"]
            passed = False

        return NodeQAResult(
            node_id        = node.node_id,
            accuracy_score = score,
            issues         = issues,
            passed         = passed,
        )

    # ------------------------------------------------------------------
    # Check 2: Coverage (Gemini, full chapter)
    # ------------------------------------------------------------------

    def _check_coverage(
        self,
        main_nodes:   list[MainNode],
        page_paths:   dict[int, Path],
        topic_number: int,
        page_start:   int,
        page_end:     int,
    ) -> tuple[bool, list[str]]:
        """
        Send all topic pages + a compact node summary to Gemini.
        Ask whether any structural element visible in the pages is missing.
        """
        all_pages = list(range(page_start, page_end + 1))
        images    = self._load_images_list(page_paths, all_pages)

        # Build compact nodes summary (node_id, type, title, pages)
        summary_lines = [
            f"  {n.node_id}  [{n.data_type}]  pp.{n.page_start}-{n.page_end}  {n.section_title_raw[:50]}"
            for n in main_nodes
        ]
        nodes_summary = "\n".join(summary_lines)

        try:
            prompt   = PromptLibrary.qa_coverage(
                topic_number  = topic_number,
                page_start    = page_start,
                page_end      = page_end,
                nodes_summary = nodes_summary,
            )
            response = self._client.call_json(prompt, images)
            passed   = bool(response.get("coverage_passed", False))
            missing  = response.get("missing_elements", [])
            issues   = [
                f"{m.get('description', str(m))} (approx. p.{m.get('approximate_page', '?')})"
                for m in missing
                if isinstance(m, dict)
            ]
            if not issues and not passed:
                issues = ["Coverage check returned failed but no missing elements listed."]

        except Exception as exc:
            self._logger.warning(f"  Coverage check API error: {exc}")
            passed = False
            issues = [f"API error during coverage check: {str(exc)[:100]}"]

        return passed, issues

    # ------------------------------------------------------------------
    # Check 3: Structure (code-side)
    # ------------------------------------------------------------------

    def _check_structure(
        self, main_nodes: list[MainNode], topic_id: str
    ) -> tuple[bool, list[str]]:
        """
        Validate structural integrity of all main nodes without Gemini.

        Checks:
        - Required fields non-empty
        - page_start <= page_end
        - parent_section references a valid node_id or the topic root
        - data_type is in the allowed vocabulary
        - node_id follows the expected prefix pattern
        """
        issues: list[str] = []
        topic_root  = f"{config.SUBJECT_ID}-{topic_id}"
        valid_ids   = {n.node_id for n in main_nodes} | {topic_root}

        for node in main_nodes:
            prefix = f"{node.node_id}: "

            # Required non-empty fields
            for field in ("node_id", "raw_text", "para_text", "section_title_raw"):
                val = getattr(node, field, "")
                if not str(val).strip():
                    issues.append(f"{prefix}Empty required field '{field}'")

            # Page range
            if node.page_start > node.page_end:
                issues.append(
                    f"{prefix}page_start ({node.page_start}) > page_end ({node.page_end})"
                )

            # Parent reference
            if node.parent_section not in valid_ids:
                issues.append(
                    f"{prefix}parent_section '{node.parent_section}' not a valid node_id"
                )

            # data_type vocabulary
            if node.data_type not in _ALLOWED_DATA_TYPES:
                issues.append(
                    f"{prefix}data_type '{node.data_type}' not in allowed vocabulary"
                )

            # node_id prefix
            if not _PARENT_PATTERN.match(node.node_id):
                issues.append(
                    f"{prefix}node_id does not start with expected 'mrt1-T{{NN}}' pattern"
                )

        return (len(issues) == 0), issues

    # ------------------------------------------------------------------
    # Check 4: QA JSON completeness (code-side)
    # ------------------------------------------------------------------

    def _check_qa_json(self, qa_nodes: list[QANode]) -> tuple[bool, list[str]]:
        """
        Validate that all TYK nodes have the required non-empty fields.
        """
        issues: list[str] = []

        for node in qa_nodes:
            prefix = f"{node.node_id}: "
            for field in ("question_raw", "answer_raw", "para_text"):
                val = getattr(node, field, "")
                if not str(val).strip():
                    issues.append(f"{prefix}Empty required field '{field}'")
            if node.page_start > node.page_end:
                issues.append(
                    f"{prefix}page_start ({node.page_start}) > page_end ({node.page_end})"
                )

        return (len(issues) == 0), issues

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _load_images(
        self, page_paths: dict[int, Path], page_start: int, page_end: int
    ) -> list[Image.Image]:
        """Load PNGs for page_start..page_end as PIL Images."""
        return self._load_images_list(page_paths, list(range(page_start, page_end + 1)))

    def _load_images_list(
        self, page_paths: dict[int, Path], book_pages: list[int]
    ) -> list[Image.Image]:
        """Load PNGs for an arbitrary list of book page numbers."""
        images: list[Image.Image] = []
        for bp in book_pages:
            if bp in page_paths:
                images.append(Image.open(str(page_paths[bp])))
            else:
                self._logger.debug(f"  Page {bp} not in page_paths -- skipped.")
        return images

    def _log_check_result(
        self, check_name: str, passed: bool, issues: list[str]
    ) -> None:
        """Log a compact result line for a check."""
        status = "PASS" if passed else f"FAIL ({len(issues)} issue(s))"
        self._logger.info(f"[Phase 4] {check_name}: {status}")
        for issue in issues:
            self._logger.warning(f"  - {issue}")
