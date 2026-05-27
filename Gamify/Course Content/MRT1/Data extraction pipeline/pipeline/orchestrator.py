# ================================================================================
# pipeline/orchestrator.py  --  Main Pipeline Orchestrator
# ================================================================================
#
# PURPOSE:
#   The central controller that wires all pipeline phases together and drives
#   them in the correct order.  All business-level decisions (phase sequencing,
#   phase skip logic, output routing) live here.  Individual phase classes
#   contain only their own domain logic.
#
# LOGICAL ALGORITHM:
#   ExtractionPipeline.run() executes these phases in order:
#
#     Phase 1 -- PageRenderer
#       Render all topic pages (+ answer pages) to PNG.
#       Result: page_paths dict {book_page: PNG_path}
#
#     Phase 2 -- StructureScanner
#       Send all page images to Gemini in one call.
#       Result: StructureMap (ordered list of all structural elements)
#
#     Phase 3 -- ContentExtractor
#       For each node in StructureMap, send its page images to Gemini.
#       Result: list[MainNode] (verbatim + paraphrase for every content node)
#
#     TYK -- TYKExtractor
#       Extract TYK questions from question pages.
#       Extract TYK answers from answer pages.
#       Stitch + paraphrase.
#       Result: list[QANode]
#
#     Phase 4 -- QAValidator
#       Run all four QA checks.
#       Result: TopicQAResult
#
#     Phase 5 (if needed) -- RecursiveFixer
#       Fix failing nodes, re-QA, repeat until all pass or MAX_RETRIES hit.
#       Result: updated TopicQAResult
#
#     Phase 6 -- JSONBuilder
#       Write _main.json, _qa.json, _qa_report.txt to output/.
#
#   After each phase the orchestrator checks for errors and logs progress.
#   Phase results are passed explicitly between phases -- no global state.
#
#   Resumability:
#     Phase 2, 3, and TYK each check for a cached workdir file on startup.
#     If found, they load from cache and skip the Gemini calls.  This means
#     an interrupted run can be restarted and will continue from the last
#     completed phase without re-spending API budget.
#
# PREREQUISITES:
#   - All phase classes instantiated and injected.
#   - User-provided inputs validated and passed via ExtractionInput.
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  main.py  (sole consumer)
#   - Uses:     pipeline/page_renderer.py
#               pipeline/structure_scanner.py
#               pipeline/content_extractor.py
#               pipeline/tyk_extractor.py
#               pipeline/qa_validator.py
#               pipeline/recursive_fixer.py
#               pipeline/json_builder.py
#               gemini/client.py
#               models/structure_map.py
#               models/qa_result.py
#               config.py
#               utils/logger.py
#               utils/add_file_handler
#
# NOTES:
#   - topic_title is read from the structure map's intro node title if Gemini
#     identifies it; otherwise the user-supplied topic_id is used as a fallback.
#   - The topic_id for TYK answer pages may differ from the main topic page range
#     (answers are at the back of the book).  PageRenderer.render_range() is
#     called a second time for the answer pages; it is idempotent so any pages
#     already rendered are served from cache.
# ================================================================================

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import config
from gemini.client import GeminiClient
from models.qa_result import TopicQAResult
from pipeline.content_extractor import ContentExtractor
from pipeline.json_builder import JSONBuilder
from pipeline.page_renderer import PageRenderer
from pipeline.qa_validator import QAValidator
from pipeline.recursive_fixer import RecursiveFixer
from pipeline.structure_scanner import StructureScanner
from pipeline.tyk_extractor import TYKExtractor
from utils.logger import get_logger, add_file_handler


# ---------------------------------------------------------------------------
# Input model
# ---------------------------------------------------------------------------

@dataclass
class ExtractionInput:
    """
    All user-supplied parameters for one topic extraction run.
    Validated by main.py before passing to ExtractionPipeline.run().
    """
    topic_id:         str   # e.g. "T04"   (validated format: T followed by 2 digits)
    topic_number:     int   # e.g. 4
    page_start:       int   # first book page of the topic
    page_end:         int   # last book page of the topic
    tyk_q_page_start: int   # first page of TYK questions (usually near topic end)
    tyk_q_page_end:   int   # last page of TYK questions
    ans_page_start:   int   # first page of the Answers section for this topic
    ans_page_end:     int   # last page of the Answers section for this topic


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class ExtractionPipeline:
    """
    Orchestrates all pipeline phases for a single topic extraction run.

    Instantiate once and call run().  All phase objects are created internally
    and share a single GeminiClient instance for rate-limit coherence.
    """

    def __init__(self) -> None:
        self._logger = get_logger()

    def run(self, inputs: ExtractionInput) -> None:
        """
        Execute the full extraction pipeline for one topic.

        Args:
            inputs: Validated ExtractionInput from main.py.
        """
        # ------------------------------------------------------------------
        # Setup: log file, working directory
        # ------------------------------------------------------------------
        topic_dir = Path(config.WORKDIR) / inputs.topic_id
        topic_dir.mkdir(parents=True, exist_ok=True)
        add_file_handler(str(topic_dir / "pipeline.log"))

        self._logger.info("=" * 60)
        self._logger.info(
            f"  MRT1 Extraction Pipeline  --  {inputs.topic_id}  "
            f"(pp. {inputs.page_start}-{inputs.page_end})"
        )
        self._logger.info("=" * 60)

        # ------------------------------------------------------------------
        # Shared Gemini client (single instance, shared across all phases)
        # ------------------------------------------------------------------
        client = GeminiClient()

        # ------------------------------------------------------------------
        # Phase 1: Render all required pages to PNG
        # ------------------------------------------------------------------
        self._logger.info("\n--- Phase 1: Page Rendering ---")
        renderer    = PageRenderer(inputs.topic_id)

        # Render main topic pages
        page_paths  = renderer.render_range(inputs.page_start, inputs.page_end)

        # Render TYK question pages (may overlap with main range -- idempotent)
        page_paths.update(
            renderer.render_range(inputs.tyk_q_page_start, inputs.tyk_q_page_end)
        )

        # Render answer pages (at the back of the book -- definitely separate)
        page_paths.update(
            renderer.render_range(inputs.ans_page_start, inputs.ans_page_end)
        )

        # ------------------------------------------------------------------
        # Phase 2: Structure scan -- full chapter in one Gemini call
        # ------------------------------------------------------------------
        self._logger.info("\n--- Phase 2: Structure Scan ---")
        scanner       = StructureScanner(client)
        structure_map = scanner.scan(
            topic_id     = inputs.topic_id,
            topic_number = inputs.topic_number,
            page_start   = inputs.page_start,
            page_end     = inputs.page_end,
            page_paths   = page_paths,
        )

        # Derive topic title from the intro node (fallback to topic_id)
        topic_title = self._extract_topic_title(structure_map, inputs.topic_id)
        self._logger.info(f"  Topic title: {topic_title}")

        # ------------------------------------------------------------------
        # Phase 3: Content extraction -- one node at a time
        # ------------------------------------------------------------------
        self._logger.info("\n--- Phase 3: Content Extraction ---")
        extractor  = ContentExtractor(client, inputs.topic_number)
        main_nodes = extractor.extract(
            topic_id      = inputs.topic_id,
            structure_map = structure_map,
            page_paths    = page_paths,
        )

        # ------------------------------------------------------------------
        # TYK: Test Your Knowledge extraction
        # ------------------------------------------------------------------
        self._logger.info("\n--- TYK: Test Your Knowledge Extraction ---")
        tyk_extractor = TYKExtractor(client, inputs.topic_number)
        qa_nodes      = tyk_extractor.extract(
            topic_id         = inputs.topic_id,
            tyk_q_page_start = inputs.tyk_q_page_start,
            tyk_q_page_end   = inputs.tyk_q_page_end,
            ans_page_start   = inputs.ans_page_start,
            ans_page_end     = inputs.ans_page_end,
            page_paths       = page_paths,
        )

        # ------------------------------------------------------------------
        # Phase 4: QA Validation -- all four checks
        # ------------------------------------------------------------------
        self._logger.info("\n--- Phase 4: QA Validation ---")
        validator = QAValidator(client)
        qa_result = validator.validate_full(
            topic_id     = inputs.topic_id,
            topic_number = inputs.topic_number,
            main_nodes   = main_nodes,
            qa_nodes     = qa_nodes,
            page_paths   = page_paths,
            page_start   = inputs.page_start,
            page_end     = inputs.page_end,
        )

        # ------------------------------------------------------------------
        # Phase 5: Recursive fix loop (only if QA failed)
        # ------------------------------------------------------------------
        if not qa_result.all_passed:
            self._logger.info(
                f"\n--- Phase 5: Recursive Fix "
                f"({len(qa_result.failing_nodes)} failing node(s)) ---"
            )
            fixer = RecursiveFixer(client, validator, extractor)
            qa_result = fixer.fix_loop(
                topic_id   = inputs.topic_id,
                main_nodes = main_nodes,
                qa_result  = qa_result,
                page_paths = page_paths,
            )
        else:
            self._logger.info("\n--- Phase 5: Skipped (all QA checks passed) ---")

        # ------------------------------------------------------------------
        # Phase 6: Save final outputs
        # ------------------------------------------------------------------
        self._logger.info("\n--- Phase 6: Saving Outputs ---")
        builder = JSONBuilder()

        main_path   = builder.build_main_json(
            topic_id     = inputs.topic_id,
            topic_number = inputs.topic_number,
            topic_title  = topic_title,
            page_start   = inputs.page_start,
            page_end     = inputs.page_end,
            main_nodes   = main_nodes,
        )
        qa_path     = builder.build_qa_json(
            topic_id     = inputs.topic_id,
            topic_number = inputs.topic_number,
            topic_title  = topic_title,
            page_start   = inputs.page_start,
            page_end     = inputs.page_end,
            qa_nodes     = qa_nodes,
        )
        report_path = builder.save_qa_report(inputs.topic_id, qa_result)

        # ------------------------------------------------------------------
        # Final summary
        # ------------------------------------------------------------------
        self._logger.info("\n" + qa_result.summary())
        self._logger.info(
            f"\nOutputs:"
            f"\n  {main_path}"
            f"\n  {qa_path}"
            f"\n  {report_path}"
        )

        # Surface any needs_review nodes prominently
        needs_review = [n.node_id for n in main_nodes if n.status == "needs_review"]
        if needs_review:
            self._logger.warning(
                f"\n*** {len(needs_review)} node(s) require manual review: ***"
            )
            for nid in needs_review:
                self._logger.warning(f"    {nid}")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_topic_title(structure_map, topic_id: str) -> str:
        """
        Extract the topic title from the intro node's title field.
        The intro node's title is typically "Topic N <Title>".
        Strip the "Topic N " prefix to get just the title.

        Fallback: return topic_id if no intro node found.
        """
        for node in structure_map.nodes:
            if node.node_type == "intro":
                title = node.title
                # Strip common prefix "Topic N " or "Topic NN "
                import re
                stripped = re.sub(r"^Topic\s+\d+\s*", "", title, flags=re.IGNORECASE)
                return stripped.strip() or title
        return topic_id
