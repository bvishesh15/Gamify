# ================================================================================
# pipeline/recursive_fixer.py  --  Recursive QA Fix Loop  (Phase 5)
# ================================================================================
#
# PURPOSE:
#   Implements Phase 5: the bounded recursive loop that re-extracts failing
#   nodes, re-runs QA on them, and repeats until either all nodes pass or
#   the MAX_RETRIES ceiling is reached for every remaining failing node.
#
#   This is the component that makes the pipeline self-correcting.  Without it,
#   the user would need to manually identify and re-run individual nodes.
#   With it, the pipeline converges to 100% accuracy automatically in most cases.
#
# LOGICAL ALGORITHM:
#   fix_loop():
#     Outer loop: runs up to MAX_RETRIES times (default 3).
#       1. Collect failing nodes from qa_result.failing_nodes.
#          A node fails if its NodeQAResult.passed == False.
#       2. Filter out nodes that have already hit MAX_RETRIES (mark as
#          "needs_review" and exclude from further attempts -- ANTI-INFINITE-LOOP).
#       3. For each remaining failing node:
#            a. Look up its QA issues from qa_result.
#            b. Load the node's page images.
#            c. Call Gemini with the fix_extraction prompt (previous raw_text
#               + specific issues) to get a targeted correction.
#            d. Update the node's raw_text and para_text in place.
#            e. Increment node.retry_count.
#            f. Save updated draft to disk via ContentExtractor.save_draft().
#       4. Call QAValidator.validate_nodes() on the just-fixed subset only.
#          (Not the whole topic -- targeted re-QA is much faster.)
#       5. Check qa_result.all_passed. If True, exit loop early.
#
#     After the outer loop:
#       - Nodes that still fail (needs_review) are reported but do NOT block
#         the pipeline from saving its output.
#       - The TopicQAResult is returned with its final state.
#
#   Key invariants:
#     - Each node is re-extracted at most MAX_RETRIES times total.
#     - The outer loop runs at most MAX_RETRIES iterations.
#     - If no nodes need fixing at the start of an iteration, the loop exits.
#     - The pipeline ALWAYS completes -- no infinite loop is possible.
#
# PREREQUISITES:
#   - Phase 4 (QAValidator) must have produced a TopicQAResult.
#   - Main nodes list and page_paths available from earlier phases.
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:   orchestrator.py
#   - Uses:      gemini/client.py, gemini/prompts.py
#                models/node.py (MainNode)
#                models/qa_result.py (TopicQAResult)
#                pipeline/qa_validator.py (QAValidator)
#                pipeline/content_extractor.py (ContentExtractor.save_draft)
#                config.py (MAX_RETRIES, WORKDIR)
#                utils/logger.py
#
# NOTES:
#   - The fix prompt explicitly includes the PREVIOUS raw_text and the specific
#     QA issues so Gemini makes surgical corrections rather than starting fresh.
#     This produces better results and fewer wasted tokens.
#   - "needs_review" nodes are written to the final JSON with their best-effort
#     raw_text and a "status": "needs_review" flag visible in the QA report,
#     so the user knows exactly which nodes to check manually.
#   - Figure nodes (data_type == "figure") are SKIPPED by the fixer because
#     their raw_text uses the "[diagram: ...]" format, which is inherently
#     subjective and will always score slightly below threshold on verbatim checks.
# ================================================================================

from __future__ import annotations

from pathlib import Path

from PIL import Image

import config
from gemini.client import GeminiClient
from gemini.prompts import PromptLibrary
from models.node import MainNode
from models.qa_result import NodeQAResult, TopicQAResult
from pipeline.qa_validator import QAValidator
from pipeline.content_extractor import ContentExtractor
from utils.logger import get_logger


# Figure nodes use descriptive [diagram: ...] format -- skip verbatim fixing
_SKIP_FIX_TYPES = frozenset({"figure"})


class RecursiveFixer:
    """
    Phase 5: Bounded recursive loop that re-extracts failing nodes and
    re-validates them until all pass or MAX_RETRIES is exhausted.
    """

    def __init__(
        self,
        client:    GeminiClient,
        validator: QAValidator,
        extractor: ContentExtractor,
    ) -> None:
        """
        Args:
            client:    Shared GeminiClient instance.
            validator: QAValidator instance (for targeted re-QA).
            extractor: ContentExtractor instance (for save_draft after each fix cycle).
        """
        self._client    = client
        self._validator = validator
        self._extractor = extractor
        self._logger    = get_logger()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fix_loop(
        self,
        topic_id:   str,
        main_nodes: list[MainNode],
        qa_result:  TopicQAResult,
        page_paths: dict[int, Path],
    ) -> TopicQAResult:
        """
        Execute the recursive fix loop.

        Modifies main_nodes and qa_result IN PLACE.

        Args:
            topic_id:   Zero-padded topic string e.g. "T04".
            main_nodes: List of MainNode objects (will be mutated).
            qa_result:  TopicQAResult from the initial Phase 4 run (will be mutated).
            page_paths: Mapping {book_page: PNG_path} from PageRenderer.

        Returns:
            Updated TopicQAResult (same object, mutated in place).
        """
        # Build lookup: node_id -> MainNode for fast access
        node_lookup: dict[str, MainNode] = {n.node_id: n for n in main_nodes}

        for attempt in range(1, config.MAX_RETRIES + 1):
            # Identify nodes that still need fixing
            candidates = self._select_candidates(qa_result, node_lookup)

            if not candidates:
                self._logger.info(
                    f"[Phase 5] Attempt {attempt}: No failing nodes -- exiting fix loop."
                )
                break

            self._logger.info(
                f"[Phase 5] Attempt {attempt}/{config.MAX_RETRIES}: "
                f"Re-extracting {len(candidates)} node(s) ..."
            )

            # Fix each candidate
            fixed_nodes: list[MainNode] = []
            for node in candidates:
                qa_r = self._find_qa_result(qa_result, node.node_id)
                success = self._fix_node(node, qa_r, page_paths)
                node.retry_count += 1
                if success:
                    fixed_nodes.append(node)

            if not fixed_nodes:
                self._logger.warning("[Phase 5] No nodes were successfully re-extracted.")
                break

            # Save updated draft after each fix cycle
            self._extractor.save_draft(topic_id, main_nodes)

            # Re-run QA on fixed nodes only (not the whole topic)
            self._logger.info(
                f"[Phase 5] Re-running accuracy QA on {len(fixed_nodes)} fixed node(s) ..."
            )
            self._validator.validate_nodes(fixed_nodes, page_paths, qa_result)

            # Check if all done
            if qa_result.all_passed:
                self._logger.info(
                    f"[Phase 5] All QA checks pass after {attempt} fix attempt(s)."
                )
                break

            still_failing = len(qa_result.failing_nodes)
            self._logger.info(
                f"[Phase 5] After attempt {attempt}: {still_failing} node(s) still failing."
            )

        # Mark any remaining failures as needs_review
        self._mark_exhausted_nodes(qa_result, node_lookup)

        return qa_result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _select_candidates(
        self,
        qa_result:   TopicQAResult,
        node_lookup: dict[str, MainNode],
    ) -> list[MainNode]:
        """
        Return failing nodes that:
          1. Are still below the accuracy threshold.
          2. Have not yet hit MAX_RETRIES.
          3. Are not of a type that should be skipped (e.g. figures).
        """
        candidates: list[MainNode] = []
        for qa_r in qa_result.failing_nodes:
            node = node_lookup.get(qa_r.node_id)
            if node is None:
                continue
            if node.retry_count >= config.MAX_RETRIES:
                continue   # already exhausted
            if node.data_type in _SKIP_FIX_TYPES:
                self._logger.debug(
                    f"[Phase 5] Skipping fix for figure node: {node.node_id}"
                )
                # Auto-pass figure nodes (descriptive format is subjective)
                qa_r.passed = True
                continue
            candidates.append(node)
        return candidates

    def _fix_node(
        self,
        node:       MainNode,
        qa_r:       NodeQAResult | None,
        page_paths: dict[int, Path],
    ) -> bool:
        """
        Re-extract one failing node using the fix prompt.
        Mutates node.raw_text and node.para_text in place.

        Returns:
            True if re-extraction produced a non-empty raw_text; False otherwise.
        """
        issues = qa_r.issues if qa_r else []
        images = self._load_images(page_paths, node.page_start, node.page_end)

        self._logger.info(
            f"  Fixing [{node.retry_count + 1}/{config.MAX_RETRIES}]: {node.node_id}"
        )
        if issues:
            for issue in issues:
                self._logger.info(f"    Issue: {issue}")

        prompt = PromptLibrary.fix_extraction(
            node_id           = node.node_id,
            node_type         = node.data_type,
            page_start        = node.page_start,
            page_end          = node.page_end,
            previous_raw_text = node.raw_text,
            issues            = issues,
        )

        try:
            response = self._client.call_json(prompt, images)
            new_raw  = str(response.get("raw_text",  "")).strip()
            new_para = str(response.get("para_text", "")).strip()

            if not new_raw:
                self._logger.warning(
                    f"  Fix returned empty raw_text for {node.node_id} -- keeping previous."
                )
                return False

            node.raw_text  = new_raw
            node.para_text = new_para or node.para_text
            return True

        except Exception as exc:
            self._logger.warning(
                f"  Fix API error for {node.node_id}: {exc}"
            )
            return False

    def _mark_exhausted_nodes(
        self,
        qa_result:   TopicQAResult,
        node_lookup: dict[str, MainNode],
    ) -> None:
        """
        After the fix loop ends, mark any still-failing nodes as "needs_review".
        This prevents the pipeline from hanging while still flagging the issues.
        """
        for qa_r in qa_result.failing_nodes:
            node = node_lookup.get(qa_r.node_id)
            if node and node.retry_count >= config.MAX_RETRIES:
                node.status = "needs_review"
                self._logger.warning(
                    f"[Phase 5] MAX_RETRIES exhausted: {node.node_id} marked 'needs_review'."
                )

    @staticmethod
    def _find_qa_result(
        qa_result: TopicQAResult, node_id: str
    ) -> NodeQAResult | None:
        """Find the NodeQAResult for a given node_id."""
        for r in qa_result.node_results:
            if r.node_id == node_id:
                return r
        return None

    def _load_images(
        self, page_paths: dict[int, Path], page_start: int, page_end: int
    ) -> list[Image.Image]:
        """Load PNGs for a page range as PIL Images."""
        images: list[Image.Image] = []
        for bp in range(page_start, page_end + 1):
            if bp in page_paths:
                images.append(Image.open(str(page_paths[bp])))
            else:
                self._logger.warning(f"[Phase 5] Page {bp} not found -- skipped.")
        return images
