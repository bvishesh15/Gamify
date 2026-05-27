# ================================================================================
# pipeline/structure_scanner.py  --  Full-Chapter Structure Scanner  (Phase 2)
# ================================================================================
#
# PURPOSE:
#   Performs the Phase 2 structural analysis: sends ALL page images of a topic
#   to Gemini in a single API call to obtain a complete, context-aware map of
#   every structural element in the chapter.  This StructureMap becomes the
#   blueprint for Phase 3 (content extraction) -- every node to be extracted
#   is first discovered here.
#
# LOGICAL ALGORITHM:
#   1. Load all rendered page PNGs for the topic's page range as PIL Images.
#   2. Send them all in one Gemini call with the structure-scan prompt.
#      Sending all pages together gives Gemini full chapter context so it can
#      accurately identify where each section starts and ends -- even when a
#      section heading appears mid-page or a block spans page boundaries.
#   3. Parse Gemini's JSON array response into a list of StructureNode objects.
#   4. Validate and clean the response:
#        - Clamp page numbers to the topic's known range.
#        - Ensure page_end >= page_start.
#        - Normalise node_type values to the allowed vocabulary.
#        - Fill in sensible defaults for missing fields.
#   5. Persist the StructureMap to workdir/{topic_id}/structure_map.json for
#      resumability (Phase 3 can load this without re-scanning if interrupted).
#   6. Return the validated StructureMap.
#
# PREREQUISITES:
#   - Phase 1 (PageRenderer) must have completed for the same topic/page range.
#   - PIL images passed in via render_range() return value.
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:   orchestrator.py
#   - Uses:      gemini/client.py (GeminiClient)
#                gemini/prompts.py (PromptLibrary.structure_scan)
#                models/structure_map.py (StructureMap, StructureNode)
#                config.py (WORKDIR)
#                utils/logger.py
#
# NOTES:
#   - The single all-pages Gemini call may take 15-30 seconds for a large topic.
#     This is acceptable -- it produces a far more accurate structure map than
#     page-by-page scanning would, and it is only called once per topic.
#   - Gemini occasionally returns page numbers off by +-1. Validation clamps
#     them to the known range; QA in Phase 4 catches any resulting gaps.
#   - If Gemini returns an empty list (very rare), scan() raises a clear error
#     rather than silently producing an empty extraction.
# ================================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

import config
from gemini.client import GeminiClient
from gemini.prompts import PromptLibrary
from models.structure_map import StructureMap, StructureNode
from utils.logger import get_logger


# Allowed data_type values (Section 6 of MRT1_Pipeline_Reference.md)
_ALLOWED_NODE_TYPES = frozenset({
    "intro", "section", "subsection", "definition", "figure",
    "in_brief", "important", "factfind", "check_understanding",
    "activity", "case_study", "conclusion", "test_your_knowledge",
})


class StructureScanner:
    """
    Phase 2: Sends all chapter page images to Gemini and returns a validated
    StructureMap describing every structural element in the topic.
    """

    def __init__(self, client: GeminiClient) -> None:
        """
        Args:
            client: Shared GeminiClient instance (shared to respect rate limiting).
        """
        self._client = client
        self._logger = get_logger()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(
        self,
        topic_id:     str,
        topic_number: int,
        page_start:   int,
        page_end:     int,
        page_paths:   dict[int, Path],
    ) -> StructureMap:
        """
        Execute Phase 2: full-chapter structure discovery.

        Checks for a cached structure_map.json first (for resumability).
        If not found, calls Gemini and caches the result.

        Args:
            topic_id:     Zero-padded topic string e.g. "T04".
            topic_number: Integer topic number e.g. 4.
            page_start:   First book page number of this topic.
            page_end:     Last book page number of this topic.
            page_paths:   Mapping {book_page: PNG_path} from PageRenderer.

        Returns:
            Validated StructureMap for the topic.
        """
        # Check for cached result
        cache_path = Path(config.WORKDIR) / topic_id / "structure_map.json"
        if cache_path.exists():
            self._logger.info("[Phase 2] Loading cached structure map ...")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            structure_map = StructureMap.from_dict(data)
            self._logger.info(
                f"[Phase 2] Loaded {len(structure_map)} nodes from cache."
            )
            return structure_map

        # Load all page images
        self._logger.info(
            f"[Phase 2] Loading {page_end - page_start + 1} page images ..."
        )
        all_pages = list(range(page_start, page_end + 1))
        images: list[Image.Image] = []
        for bp in all_pages:
            if bp in page_paths:
                images.append(Image.open(str(page_paths[bp])))
            else:
                self._logger.warning(f"  Page {bp} missing from page_paths -- skipped.")

        self._logger.info(
            f"[Phase 2] Sending {len(images)} images to Gemini for structure analysis ..."
        )

        # Build prompt and call Gemini
        prompt = PromptLibrary.structure_scan(topic_number, page_start, page_end)
        raw_response = self._client.call_json(prompt, images)

        # Parse and validate the response
        structure_map = self._parse_response(
            raw_response, topic_id, topic_number, page_start, page_end
        )

        if not structure_map.nodes:
            raise RuntimeError(
                "[Phase 2] Gemini returned an empty structure map. "
                "Check the prompt or the page images."
            )

        self._logger.info(
            f"[Phase 2] Structure scan complete: {len(structure_map)} nodes identified."
        )
        self._log_structure_summary(structure_map)

        # Phase 2 QA: verify page numbers match printed numbers before caching.
        # Corrects for PAGE_OFFSET mismatches so Phase 3 loads the right images.
        structure_map = self._validate_page_offset(structure_map, page_paths)

        # Cache to disk for resumability
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(structure_map.to_dict(), f, indent=2)
        self._logger.debug(f"[Phase 2] Structure map cached: {cache_path}")

        return structure_map

    def clear_cache(self, topic_id: str) -> None:
        """Delete the cached structure map to force a fresh scan on next run."""
        cache_path = Path(config.WORKDIR) / topic_id / "structure_map.json"
        if cache_path.exists():
            cache_path.unlink()
            self._logger.info(f"[Phase 2] Cache cleared: {cache_path}")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        raw: Any,
        topic_id:     str,
        topic_number: int,
        page_start:   int,
        page_end:     int,
    ) -> StructureMap:
        """
        Convert the raw Gemini JSON response into a validated StructureMap.

        Handles:
        - Response as a list (expected)
        - Response as a dict with a "nodes" key (common alternative format)
        - Individual field validation and sanitisation
        """
        # Normalise to a list
        if isinstance(raw, dict):
            items = raw.get("nodes", raw.get("elements", raw.get("structure", [])))
        elif isinstance(raw, list):
            items = raw
        else:
            self._logger.warning(
                f"[Phase 2] Unexpected response type {type(raw)} -- treating as empty."
            )
            items = []

        nodes: list[StructureNode] = []
        for i, item in enumerate(items):
            node = self._validate_node(item, i, topic_number, page_start, page_end)
            if node is not None:
                nodes.append(node)

        return StructureMap(
            topic_id   = topic_id,
            page_start = page_start,
            page_end   = page_end,
            nodes      = nodes,
        )

    def _validate_node(
        self,
        item:         dict,
        index:        int,
        topic_number: int,
        page_start:   int,
        page_end:     int,
    ) -> StructureNode | None:
        """
        Validate and sanitise a single raw node dict from Gemini.
        Returns None if the node is fundamentally unusable (e.g. missing type).
        """
        if not isinstance(item, dict):
            self._logger.warning(f"[Phase 2] Node {index}: not a dict -- skipped.")
            return None

        # node_type: normalise to lowercase and check vocabulary
        raw_type = str(item.get("node_type", "")).strip().lower()
        if raw_type not in _ALLOWED_NODE_TYPES:
            # Attempt common synonym mapping before discarding
            raw_type = _SYNONYM_MAP.get(raw_type, raw_type)
            if raw_type not in _ALLOWED_NODE_TYPES:
                self._logger.warning(
                    f"[Phase 2] Node {index}: unknown type '{raw_type}' -- defaulting to 'section'."
                )
                raw_type = "section"

        # title
        title = str(item.get("title", "")).strip()
        if not title:
            self._logger.warning(f"[Phase 2] Node {index} (type={raw_type}): empty title.")

        # page numbers -- clamp to topic range
        try:
            ps = int(item.get("page_start", page_start))
            pe = int(item.get("page_end",   ps))
        except (ValueError, TypeError):
            ps = page_start
            pe = page_start

        ps = max(page_start, min(ps, page_end))
        pe = max(ps, min(pe, page_end))   # ensure page_end >= page_start

        # section_number
        sec_num = str(item.get("section_number", "")).strip()

        # parent_section_number
        parent_sec = item.get("parent_section_number")
        if parent_sec is not None:
            parent_sec = str(parent_sec).strip() or None

        # hierarchy_level
        try:
            hlevel = int(item.get("hierarchy_level", 1))
        except (ValueError, TypeError):
            hlevel = 1

        return StructureNode(
            node_type             = raw_type,
            title                 = title,
            page_start            = ps,
            page_end              = pe,
            section_number        = sec_num,
            parent_section_number = parent_sec,
            hierarchy_level       = hlevel,
        )

    def _validate_page_offset(
        self,
        structure_map: StructureMap,
        page_paths:    dict[int, Path],
    ) -> StructureMap:
        """
        Phase 2 QA: verify that the page numbers in the structure map actually
        correspond to the correct images in page_paths.

        Strategy:
          1. Load the image stored at page_paths[structure_map.page_start].
          2. Ask Gemini what page number is PRINTED at the bottom of that image.
          3. Compute delta = page_start_key - printed_number.
             e.g. page_paths[95] shows "94" printed  -->  delta = +1
          4. If delta != 0, shift every node's page_start and page_end by delta,
             clamped to the range of available page_paths keys so we never
             reference a page that was not rendered.
          5. Return the corrected StructureMap (will be cached by the caller).

        This catches PAGE_OFFSET mismatches (e.g. config PAGE_OFFSET=7 but the
        PDF physically needs 8 for a given topic range) without requiring a
        full Phase 2 re-scan.
        """
        first_key = structure_map.page_start
        if first_key not in page_paths:
            self._logger.warning(
                "[Phase 2 QA] First page key not in page_paths -- skipping offset check."
            )
            return structure_map

        self._logger.info(
            f"[Phase 2 QA] Checking page number alignment "
            f"(loading page_paths[{first_key}]) ..."
        )

        try:
            image  = Image.open(str(page_paths[first_key]))
            prompt = PromptLibrary.page_number_check()
            result = self._client.call_json(prompt, [image])
            printed = int(result.get("printed_page", first_key))
        except Exception as exc:
            self._logger.warning(
                f"[Phase 2 QA] Page number check failed: {exc} -- skipping."
            )
            return structure_map

        delta = first_key - printed   # positive means page_paths keys are AHEAD of printed numbers
        if delta == 0:
            self._logger.info(
                f"[Phase 2 QA] Alignment OK -- "
                f"page_paths[{first_key}] correctly shows printed '{printed}'."
            )
            return structure_map

        self._logger.warning(
            f"[Phase 2 QA] Page offset mismatch: "
            f"page_paths[{first_key}] shows printed '{printed}' (delta={delta:+d}). "
            f"Shifting all node page numbers by {delta:+d} to compensate ..."
        )

        # Clamp shift to the available page_paths range so we never reference
        # a page that was not rendered.
        min_key = min(page_paths.keys())
        max_key = max(page_paths.keys())

        corrected_nodes: list[StructureNode] = []
        clamped_count = 0
        for node in structure_map.nodes:
            new_start = node.page_start + delta
            new_end   = node.page_end   + delta
            # Clamp both ends to the rendered range
            clamped_start = max(min_key, min(new_start, max_key))
            clamped_end   = max(min_key, min(new_end,   max_key))
            if clamped_start != new_start or clamped_end != new_end:
                clamped_count += 1
            corrected_nodes.append(StructureNode(
                node_type             = node.node_type,
                title                 = node.title,
                page_start            = clamped_start,
                page_end              = clamped_end,
                section_number        = node.section_number,
                parent_section_number = node.parent_section_number,
                hierarchy_level       = node.hierarchy_level,
            ))

        if clamped_count:
            self._logger.warning(
                f"[Phase 2 QA] {clamped_count} node(s) clamped to rendered range "
                f"[{min_key}..{max_key}]. Re-run with page_end="
                f"{structure_map.page_end + delta} for full coverage."
            )

        self._logger.info(
            f"[Phase 2 QA] Page offset correction applied: "
            f"{len(corrected_nodes)} nodes shifted by {delta:+d}."
        )

        # Keep the metadata (page_start/page_end) as the user-entered values
        # so Phase 4 coverage check still loads the right page range.
        return StructureMap(
            topic_id   = structure_map.topic_id,
            page_start = structure_map.page_start,
            page_end   = structure_map.page_end,
            nodes      = corrected_nodes,
        )

    def _log_structure_summary(self, structure_map: StructureMap) -> None:
        """Print a compact summary of identified nodes to the log."""
        self._logger.info("[Phase 2] Structure summary:")
        for node in structure_map.nodes:
            indent = "  " * node.hierarchy_level
            self._logger.info(
                f"{indent}[{node.node_type:22s}] pp.{node.page_start:3d}-"
                f"{node.page_end:3d}  {node.title[:60]}"
            )


# ---------------------------------------------------------------------------
# Synonym mapping for common Gemini variant type names
# ---------------------------------------------------------------------------
_SYNONYM_MAP: dict[str, str] = {
    "test your knowledge":    "test_your_knowledge",
    "check your understanding": "check_understanding",
    "check_your_understanding": "check_understanding",
    "inbrief":                "in_brief",
    "in brief":               "in_brief",
    "fact_find":              "factfind",
    "fact find":              "factfind",
    "casestudy":              "case_study",
    "case study":             "case_study",
    "key term":               "definition",
    "key_term":               "definition",
    "diagram":                "figure",
    "illustration":           "figure",
    "summary":                "conclusion",
}
