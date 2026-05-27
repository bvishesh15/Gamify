# ================================================================================
# pipeline/json_builder.py  --  Final JSON Assembler and File Writer  (Phase 6)
# ================================================================================
#
# PURPOSE:
#   Assembles the final _main.json and _qa.json files from validated MainNode
#   and QANode lists, writes them to the output directory, and saves the QA
#   report text file.  This is the last step in the pipeline -- no business
#   logic lives here, only serialisation and file I/O.
#
# LOGICAL ALGORITHM:
#   build_main_json():
#     1. Wrap node dicts in the standard top-level structure (metadata + nodes array).
#     2. Count only nodes whose status == "ok" for node_count in metadata
#        (needs_review nodes are included in the array but not counted as clean).
#     3. Set image_path on all figure nodes:  "extracted/figures/{node_id}.png"
#        (consistent with the patch_figures.py convention from earlier topics).
#     4. Write to output/{mrt1_T{NN}_main.json}.
#
#   build_qa_json():
#     1. Same top-level structure with appropriate metadata.
#     2. Write to output/{mrt1_T{NN}_qa.json}.
#
#   save_qa_report():
#     Writes TopicQAResult.summary() to output/{mrt1_T{NN}_qa_report.txt}.
#
# PREREQUISITES:
#   - Phase 4/5 (QAValidator / RecursiveFixer) must have completed.
#   - main_nodes and qa_nodes are final validated lists.
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:   orchestrator.py
#   - Uses:      models/node.py (MainNode, QANode)
#                models/qa_result.py (TopicQAResult)
#                config.py (OUTPUT_DIR, SUBJECT_ID)
#                utils/logger.py
#
# NOTES:
#   - image_path is set here (not in ContentExtractor) because figure PNG files
#     do not exist yet at extraction time -- they are rendered by a separate
#     patch_figures script run AFTER the JSON is saved.  The path is set
#     anticipatorily so the JSON is already correct when patch_figures runs.
#   - The output directory is created if it does not exist.
#   - ensure_ascii=False preserves special characters (e.g. smart quotes,
#     pound signs) in the JSON output without escape sequences.
# ================================================================================

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import config
from models.node import MainNode, QANode
from models.qa_result import TopicQAResult
from utils.logger import get_logger


class JSONBuilder:
    """
    Phase 6: Serialises validated nodes to the final _main.json and _qa.json files.
    """

    def __init__(self) -> None:
        self._logger    = get_logger()
        self._output_dir = Path(config.OUTPUT_DIR)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_main_json(
        self,
        topic_id:     str,
        topic_number: int,
        topic_title:  str,
        page_start:   int,
        page_end:     int,
        main_nodes:   list[MainNode],
    ) -> Path:
        """
        Assemble and write the _main.json file.

        Args:
            topic_id:     Zero-padded topic string e.g. "T04".
            topic_number: Integer topic number.
            topic_title:  Topic title string from user input or Gemini.
            page_start:   First book page of the topic.
            page_end:     Last book page of the topic.
            main_nodes:   Validated MainNode list.

        Returns:
            Path to the written file.
        """
        # Set image_path on figure nodes
        self._set_figure_paths(main_nodes)

        # Count clean nodes
        clean_count = sum(1 for n in main_nodes if n.status == "ok")

        payload = {
            "metadata": {
                "subject_id":    config.SUBJECT_ID,
                "topic_number":  topic_number,
                "topic_title":   topic_title,
                "page_start":    page_start,
                "page_end":      page_end,
                "node_count":    clean_count,
                "generated":     date.today().isoformat(),
            },
            "nodes": [n.to_dict() for n in main_nodes],
        }

        # Add needs_review flag to metadata if any nodes were not fully resolved
        needs_review = [n.node_id for n in main_nodes if n.status == "needs_review"]
        if needs_review:
            payload["metadata"]["needs_review"] = needs_review
            self._logger.warning(
                f"[Phase 6] {len(needs_review)} node(s) marked needs_review in main JSON."
            )

        out_path = self._output_dir / f"mrt1_{topic_id}_main.json"
        self._write_json(out_path, payload)
        self._logger.info(f"[Phase 6] Main JSON saved:  {out_path}")
        return out_path

    def build_qa_json(
        self,
        topic_id:     str,
        topic_number: int,
        topic_title:  str,
        page_start:   int,
        page_end:     int,
        qa_nodes:     list[QANode],
    ) -> Path:
        """
        Assemble and write the _qa.json file.

        Args:
            (same pattern as build_main_json, qa_nodes instead of main_nodes)

        Returns:
            Path to the written file.
        """
        payload = {
            "metadata": {
                "subject_id":    config.SUBJECT_ID,
                "topic_number":  topic_number,
                "topic_title":   topic_title,
                "page_start":    page_start,
                "page_end":      page_end,
                "node_count":    len(qa_nodes),
                "generated":     date.today().isoformat(),
            },
            "nodes": [n.to_dict() for n in qa_nodes],
        }

        out_path = self._output_dir / f"mrt1_{topic_id}_qa.json"
        self._write_json(out_path, payload)
        self._logger.info(f"[Phase 6] QA JSON saved:   {out_path}")
        return out_path

    def save_qa_report(self, topic_id: str, qa_result: TopicQAResult) -> Path:
        """
        Write the plain-text QA report to the output directory.

        Args:
            topic_id:  Zero-padded topic string e.g. "T04".
            qa_result: Final TopicQAResult from QAValidator/RecursiveFixer.

        Returns:
            Path to the written report file.
        """
        out_path = self._output_dir / f"mrt1_{topic_id}_qa_report.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(qa_result.summary())
        self._logger.info(f"[Phase 6] QA report saved: {out_path}")
        return out_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _set_figure_paths(main_nodes: list[MainNode]) -> None:
        """
        Set image_path on all figure nodes.
        Path format: "extracted/figures/{node_id}.png"
        Consistent with the convention established by patch_figures.py (T01-T03).
        """
        for node in main_nodes:
            if node.data_type == "figure":
                node.image_path = f"extracted/figures/{node.node_id}.png"

    @staticmethod
    def _write_json(path: Path, payload: dict) -> None:
        """Write a dict to a JSON file with standard formatting."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
