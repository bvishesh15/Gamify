# ================================================================================
# pipeline/tyk_extractor.py  --  Test Your Knowledge Extractor
# ================================================================================
#
# PURPOSE:
#   Extracts all "Test Your Knowledge" (TYK) questions and their corresponding
#   answers from the MRT1 book, then stitches them together into QANode objects
#   for the _qa.json file.
#
#   The TYK questions and answers are ALWAYS in different locations:
#     - Questions: near the END of each topic chapter (user specifies these pages)
#     - Answers:   in the shared Answers section at the BACK of the book
#                  (user specifies these pages at runtime)
#
# LOGICAL ALGORITHM:
#   Three separate Gemini calls are made:
#
#   Step 1 -- Extract questions:
#     Load page images for the question pages (end of topic).
#     Call Gemini with tyk_extract_questions prompt.
#     Returns a list of {question_number, question_raw, options_raw, page}.
#
#   Step 2 -- Extract answers:
#     Load page images for the answer pages (back of book).
#     Call Gemini with tyk_extract_answers prompt (includes topic_number so
#     Gemini knows which topic's answers to return -- ignoring other topics).
#     Returns a list of {question_number, answer_raw}.
#
#   Step 3 -- Stitch + generate para_text:
#     Match each question to its answer by question_number.
#     For each matched pair, call Gemini with tyk_paraphrase prompt to generate
#     the student-facing para_text.
#     Build a QANode for each matched pair.
#
#   Results are persisted to workdir/{topic_id}/draft_qa.json.
#
# PREREQUISITES:
#   - Phase 1 (PageRenderer) must have rendered both the question pages
#     AND the answer pages.
#   - User has provided tyk_q_page_start, tyk_q_page_end (question pages)
#     and ans_page_start, ans_page_end (answer pages) at runtime.
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:   orchestrator.py
#   - Uses:      gemini/client.py, gemini/prompts.py
#                models/node.py (QANode)
#                utils/id_builder.py (IDBuilder.build_tyk)
#                config.py (WORKDIR, SUBJECT_ID)
#                utils/logger.py
#
# NOTES:
#   - If a question has no matching answer (question_number not found in answers),
#     the QANode is still created with answer_raw = "[ANSWER NOT FOUND]" so the
#     QA check will catch it and flag it for review.
#   - para_text generation uses one Gemini call per TYK node (no images needed --
#     just text). Temperature is 0.4 for slightly more natural prose.
#   - The answer extraction prompt filters by topic_number so that Gemini returns
#     only the relevant answers even though the Answers section covers all topics.
# ================================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

import config
from gemini.client import GeminiClient
from gemini.prompts import PromptLibrary
from models.node import QANode
from utils.id_builder import IDBuilder
from utils.logger import get_logger


class TYKExtractor:
    """
    Extracts, stitches, and paraphrases all Test Your Knowledge nodes for one topic.
    """

    def __init__(self, client: GeminiClient, topic_number: int) -> None:
        """
        Args:
            client:       Shared GeminiClient instance.
            topic_number: Integer topic number (e.g. 4).
        """
        self._client       = client
        self._topic_number = topic_number
        self._logger       = get_logger()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        topic_id:         str,
        tyk_q_page_start: int,
        tyk_q_page_end:   int,
        ans_page_start:   int,
        ans_page_end:     int,
        page_paths:       dict[int, Path],
    ) -> list[QANode]:
        """
        Execute the full TYK extraction pipeline for one topic.

        Checks for a cached draft_qa.json first (for resumability).

        Args:
            topic_id:         Zero-padded topic string e.g. "T04".
            tyk_q_page_start: First book page containing TYK questions.
            tyk_q_page_end:   Last book page containing TYK questions.
            ans_page_start:   First book page of the Answers section for this topic.
            ans_page_end:     Last book page of the Answers section for this topic.
            page_paths:       Mapping {book_page: PNG_path} from PageRenderer.

        Returns:
            List of QANode objects, one per TYK question.
        """
        # Check for cached draft
        cache_path = Path(config.WORKDIR) / topic_id / "draft_qa.json"
        if cache_path.exists():
            self._logger.info("[TYK] Loading cached draft QA JSON ...")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            nodes = [QANode.from_dict(d) for d in data]
            self._logger.info(f"[TYK] Loaded {len(nodes)} TYK nodes from cache.")
            return nodes

        topic_root = f"{config.SUBJECT_ID}-{topic_id}"
        id_builder = IDBuilder(topic_id=topic_id, topic_number=self._topic_number)

        # Step 1: Extract questions
        self._logger.info(
            f"[TYK] Step 1: Extracting questions from pp.{tyk_q_page_start}-{tyk_q_page_end} ..."
        )
        q_images   = self._load_images(page_paths, tyk_q_page_start, tyk_q_page_end)
        questions  = self._extract_questions(q_images)
        self._logger.info(f"[TYK] Found {len(questions)} questions.")

        # Step 2: Extract answers
        self._logger.info(
            f"[TYK] Step 2: Extracting answers from pp.{ans_page_start}-{ans_page_end} ..."
        )
        a_images   = self._load_images(page_paths, ans_page_start, ans_page_end)
        answers    = self._extract_answers(a_images)
        self._logger.info(f"[TYK] Found {len(answers)} answers.")

        # Step 3: Stitch and paraphrase
        self._logger.info("[TYK] Step 3: Stitching Q+A pairs and generating para_text ...")
        nodes = self._stitch(
            questions, answers, id_builder, topic_root,
            tyk_q_page_start, ans_page_start
        )
        self._logger.info(f"[TYK] {len(nodes)} TYK nodes created.")

        # Cache to disk
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(
                [n.to_dict() | {"status": n.status, "retry_count": n.retry_count}
                 for n in nodes],
                f, indent=2, ensure_ascii=False
            )
        self._logger.debug(f"[TYK] Draft QA JSON cached: {cache_path}")

        return nodes

    def save_draft(self, topic_id: str, nodes: list[QANode]) -> None:
        """Overwrite the cached draft with the current node state."""
        cache_path = Path(config.WORKDIR) / topic_id / "draft_qa.json"
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(
                [n.to_dict() | {"status": n.status, "retry_count": n.retry_count}
                 for n in nodes],
                f, indent=2, ensure_ascii=False
            )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_questions(self, images: list[Image.Image]) -> list[dict]:
        """
        Step 1: Call Gemini to extract TYK questions from the question pages.
        Returns a list of dicts: {question_number, question_raw, options_raw, page}.
        """
        prompt   = PromptLibrary.tyk_extract_questions(self._topic_number)
        raw      = self._client.call_json(prompt, images)
        return self._normalise_list(raw, "questions")

    def _extract_answers(self, images: list[Image.Image]) -> dict[int, str]:
        """
        Step 2: Call Gemini to extract TYK answers from the answers section.
        Returns a mapping {question_number: answer_raw}.
        """
        prompt  = PromptLibrary.tyk_extract_answers(self._topic_number)
        raw     = self._client.call_json(prompt, images)
        items   = self._normalise_list(raw, "answers")

        answer_map: dict[int, str] = {}
        for item in items:
            try:
                qnum = int(item.get("question_number", 0))
                ans  = str(item.get("answer_raw", "")).strip()
                if qnum > 0 and ans:
                    answer_map[qnum] = ans
            except (ValueError, TypeError):
                pass
        return answer_map

    def _stitch(
        self,
        questions:    list[dict],
        answers:      dict[int, str],
        id_builder:   IDBuilder,
        topic_root:   str,
        q_page_start: int,
        a_page_start: int,
    ) -> list[QANode]:
        """
        Step 3: Match each question to its answer, generate para_text, build QANodes.
        """
        nodes: list[QANode] = []

        for q in questions:
            try:
                qnum = int(q.get("question_number", 0))
            except (ValueError, TypeError):
                qnum = len(nodes) + 1

            question_raw = str(q.get("question_raw", "")).strip()
            options_raw  = q.get("options_raw")     # may be None (open-ended)
            if options_raw is not None:
                options_raw = str(options_raw).strip() or None

            answer_raw = answers.get(qnum, "")
            if not answer_raw:
                self._logger.warning(
                    f"[TYK] No answer found for question {qnum} -- placeholder inserted."
                )
                answer_raw = "[ANSWER NOT FOUND -- review manually]"

            # Generate para_text via Gemini (text-only, no images needed)
            para_text = self._generate_para_text(question_raw, options_raw, answer_raw)

            # Build node_id
            node_id, sec_num = id_builder.build_tyk()

            q_page = int(q.get("page", q_page_start))

            node = QANode(
                node_id           = node_id,
                subject_id        = config.SUBJECT_ID,
                topic_number      = self._topic_number,
                section_number    = sec_num,
                parent_section    = topic_root,
                hierarchy_level   = 2,
                data_type         = "test_your_knowledge",
                section_title_raw = "Test your knowledge",
                page_start        = q_page,
                page_end          = a_page_start,   # answer is in a different location
                question_raw      = question_raw,
                options_raw       = options_raw,
                answer_raw        = answer_raw,
                para_text         = para_text,
            )
            nodes.append(node)

            self._logger.info(
                f"[TYK]  Q{qnum:02d}: {question_raw[:60]}..."
            )

        return nodes

    def _generate_para_text(
        self,
        question_raw: str,
        options_raw:  str | None,
        answer_raw:   str,
    ) -> str:
        """
        Generate student-facing para_text for one TYK question+answer pair.
        Uses a text-only Gemini call (no images).
        Temperature 0.4 for slightly more natural prose.
        """
        prompt = PromptLibrary.tyk_paraphrase(question_raw, options_raw, answer_raw)
        try:
            result = self._client.call_json(prompt, images=[])
            if isinstance(result, dict):
                return str(result.get("para_text", "")).strip()
        except Exception as exc:
            self._logger.warning(f"[TYK] para_text generation failed: {exc}")
        return f"Q: {question_raw[:120]} | A: {answer_raw[:120]}"

    @staticmethod
    def _normalise_list(raw: Any, context: str) -> list[dict]:
        """
        Ensure the Gemini response is a list of dicts.
        Handles common response variants (dict with a list value, etc.).
        """
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]
        if isinstance(raw, dict):
            for key in ("questions", "answers", "items", "data"):
                if isinstance(raw.get(key), list):
                    return [item for item in raw[key] if isinstance(item, dict)]
        return []

    def _load_images(
        self, page_paths: dict[int, Path], page_start: int, page_end: int
    ) -> list[Image.Image]:
        """Load PNGs for a page range as PIL Images."""
        images: list[Image.Image] = []
        for bp in range(page_start, page_end + 1):
            if bp in page_paths:
                images.append(Image.open(str(page_paths[bp])))
            else:
                self._logger.warning(f"[TYK] Page {bp} not found in page_paths.")
        return images
