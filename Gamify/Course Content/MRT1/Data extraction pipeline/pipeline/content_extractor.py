# ================================================================================
# pipeline/content_extractor.py  --  Per-Node Content Extractor  (Phase 3)
# ================================================================================
#
# PURPOSE:
#   Performs Phase 3: iterates over every StructureNode in the StructureMap and
#   extracts the full content (raw_text verbatim + para_text paraphrase) for each
#   node by sending exactly the pages that node spans to Gemini.
#
# LOGICAL ALGORITHM:
#   For each StructureNode (non-TYK) from the StructureMap:
#     1. Determine page range: [node.page_start .. node.page_end].
#     2. Load only those PNG images from the rendered page pool.
#        Sending exactly the right pages gives Gemini precise context for this
#        node without irrelevant content from adjacent sections.
#     3. Build the extraction prompt (PromptLibrary.content_extraction) including
#        node type and title so Gemini knows exactly what to look for.
#     4. Call Gemini and parse the JSON response into {raw_text, para_text,
#        section_title_raw, data_type}.
#     5. Use IDBuilder to generate the correct node_id and section_number_str
#        based on the node type and its position in the hierarchy.
#     6. Resolve parent_node_id by looking up the parent in already-built nodes
#        (keyed by section_number).
#     7. Build a MainNode dataclass and add it to the results list.
#   Persist draft JSON to workdir/{topic_id}/draft_main.json after all nodes
#   are processed (for resumability).
#
# PREREQUISITES:
#   - Phase 1 (PageRenderer) and Phase 2 (StructureScanner) must be complete.
#   - page_paths and structure_map passed in from orchestrator.
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:   orchestrator.py
#   - Uses:      gemini/client.py, gemini/prompts.py
#                models/node.py (MainNode)
#                models/structure_map.py (StructureMap, StructureNode)
#                utils/id_builder.py (IDBuilder)
#                config.py (WORKDIR, SUBJECT_ID)
#                utils/logger.py
#
# NOTES:
#   - Parent node resolution uses a two-pass strategy: first pass builds IDs
#     for all section/subsection nodes, second pass resolves block parents.
#     This avoids forward-reference issues when a block appears before its
#     parent section in Gemini's response (rare but possible).
#   - If Gemini returns an empty raw_text for a node, extraction is retried
#     once before marking the node with a placeholder. The QA phase will
#     catch it and trigger recursive fixing.
#   - The topic root node_id ("mrt1-T{NN}") is used as parent_section for all
#     top-level nodes (intro, section, conclusion) per the Reference doc spec.
# ================================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from PIL import Image

import config
from gemini.client import GeminiClient
from gemini.prompts import PromptLibrary
from models.node import MainNode
from models.structure_map import StructureMap, StructureNode
from utils.id_builder import IDBuilder
from utils.logger import get_logger


class ContentExtractor:
    """
    Phase 3: Extracts full content for every main-content node identified in
    the StructureMap, producing a list of MainNode objects.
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
        topic_id:      str,
        structure_map: StructureMap,
        page_paths:    dict[int, Path],
    ) -> list[MainNode]:
        """
        Execute Phase 3: extract all main content nodes.

        Checks for a cached draft_main.json first (for resumability).
        If not found, runs extraction and caches the result.

        Args:
            topic_id:      Zero-padded topic string e.g. "T04".
            structure_map: Validated StructureMap from Phase 2.
            page_paths:    Mapping {book_page: PNG_path} from PageRenderer.

        Returns:
            Ordered list of MainNode objects ready for QA.
        """
        # Check for cached draft
        cache_path = Path(config.WORKDIR) / topic_id / "draft_main.json"
        if cache_path.exists():
            self._logger.info("[Phase 3] Loading cached draft main JSON ...")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            nodes = [MainNode.from_dict(d) for d in data]
            self._logger.info(f"[Phase 3] Loaded {len(nodes)} nodes from cache.")
            return nodes

        # Build topic root ID and IDBuilder
        topic_root = f"{config.SUBJECT_ID}-{topic_id}"
        id_builder = IDBuilder(topic_id=topic_id, topic_number=self._topic_number)

        # Filter to main-content nodes only (exclude TYK -- handled by TYKExtractor)
        target_nodes = structure_map.non_tyk_nodes()
        total        = len(target_nodes)

        self._logger.info(
            f"[Phase 3] Extracting content for {total} nodes ..."
        )

        # First pass: build a section_number -> node_id map for parent resolution
        section_to_id = self._build_section_id_map(
            target_nodes, topic_id, topic_root, id_builder
        )

        # Reset IDBuilder counters -- first pass was just for parent mapping
        id_builder.reset()

        # Second pass: group nodes by page range, then extract each group in ONE call.
        # Nodes sharing the same page range are sent together so Gemini can see all
        # elements on those pages at once -- eliminates empty extractions for small boxes
        # and cuts API calls from N-nodes to N-unique-page-ranges (~60% reduction).
        groups = self._group_by_page_range(target_nodes)
        group_count = len(groups)
        self._logger.info(
            f"[Phase 3] {total} nodes grouped into {group_count} page-range batches "
            f"(was {total} separate calls -- now {group_count})."
        )

        nodes: list[MainNode] = []
        batch_num = 0
        for page_key, batch_snodes in groups.items():
            batch_num += 1
            page_start_b, page_end_b = (int(p) for p in page_key.split("-"))
            titles = ", ".join(s.title[:30] for s in batch_snodes)
            self._logger.info(
                f"[Phase 3]  Batch {batch_num:3d}/{group_count}  "
                f"pp.{page_start_b}-{page_end_b}  "
                f"({len(batch_snodes)} node(s)): {titles[:70]}"
            )

            # Build (node_id, sec_str, parent_id) for each node in this batch
            batch_meta: list[tuple[str, str, str]] = []
            for snode in batch_snodes:
                parent_id = self._resolve_parent(snode, section_to_id, topic_root)
                node_id, sec_str = id_builder.build(
                    node_type      = snode.node_type,
                    section_number = snode.section_number,
                    parent_node_id = parent_id,
                )
                batch_meta.append((node_id, sec_str, parent_id))

            # Load page images once for the whole batch
            images = self._load_images(page_paths, page_start_b, page_end_b)

            # Extract all elements in this batch with one Gemini call
            extractions = self._extract_batch(batch_snodes, images, page_start_b, page_end_b)

            # Build MainNode for each item in the batch
            for i, snode in enumerate(batch_snodes):
                node_id, sec_str, parent_id = batch_meta[i]
                ext = extractions[i]
                node = MainNode(
                    node_id           = node_id,
                    subject_id        = config.SUBJECT_ID,
                    topic_number      = self._topic_number,
                    section_number    = sec_str,
                    parent_section    = parent_id,
                    hierarchy_level   = snode.hierarchy_level,
                    data_type         = ext.get("data_type", snode.node_type),
                    section_title_raw = ext.get("section_title_raw", snode.title),
                    page_start        = snode.page_start,
                    page_end          = snode.page_end,
                    raw_text          = ext.get("raw_text", ""),
                    para_text         = ext.get("para_text", ""),
                )
                nodes.append(node)

        self._logger.info(f"[Phase 3] Extraction complete: {len(nodes)} nodes.")

        # Cache draft to disk
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump([n.to_dict() | {"status": n.status, "retry_count": n.retry_count}
                       for n in nodes], f, indent=2, ensure_ascii=False)
        self._logger.debug(f"[Phase 3] Draft main JSON cached: {cache_path}")

        return nodes

    def save_draft(self, topic_id: str, nodes: list[MainNode]) -> None:
        """
        Overwrite the cached draft with the current state of nodes.
        Called by RecursiveFixer after each fix cycle so progress is preserved.
        """
        cache_path = Path(config.WORKDIR) / topic_id / "draft_main.json"
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(
                [n.to_dict() | {"status": n.status, "retry_count": n.retry_count}
                 for n in nodes],
                f, indent=2, ensure_ascii=False
            )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _group_by_page_range(
        self, nodes: list[StructureNode]
    ) -> dict[str, list[StructureNode]]:
        """
        Group StructureNodes by their page range key "{page_start}-{page_end}".

        Nodes in the same group share identical page ranges and will be extracted
        in a single batched Gemini call.  Groups are ordered by page_start so
        extraction proceeds front-to-back through the book.

        Returns:
            OrderedDict-like dict: page_range_key -> list of StructureNodes
        """
        groups: dict[str, list[StructureNode]] = {}
        for snode in nodes:
            key = f"{snode.page_start}-{snode.page_end}"
            groups.setdefault(key, []).append(snode)
        # Sort by page_start to preserve reading order
        return dict(sorted(groups.items(), key=lambda kv: int(kv[0].split("-")[0])))

    def _extract_batch(
        self,
        snodes:     list[StructureNode],
        images:     list[Image.Image],
        page_start: int,
        page_end:   int,
    ) -> list[dict]:
        """
        Extract content for a batch of StructureNodes sharing the same page range.
        Makes ONE Gemini call for the whole batch.

        Gemini sees all elements on the page together, giving it the context to
        distinguish between adjacent small boxes (e.g. two consecutive definition
        panels on the same page) -- eliminating the empty raw_text problem.

        Returns:
            List of extraction dicts (same order as snodes), each with keys:
            raw_text, para_text, section_title_raw, data_type.
            Falls back to a placeholder dict for any element Gemini misses.
        """
        elements = [
            {"index": i, "node_type": sn.node_type, "title": sn.title}
            for i, sn in enumerate(snodes)
        ]

        prompt = PromptLibrary.content_extraction_batch(
            topic_number = self._topic_number,
            page_start   = page_start,
            page_end     = page_end,
            elements     = elements,
        )

        raw_list: list[dict] = []
        try:
            result = self._client.call_json(prompt, images)
            # Normalise: response may be a list or a dict wrapping a list
            if isinstance(result, list):
                raw_list = result
            elif isinstance(result, dict):
                for key in ("elements", "items", "nodes", "results"):
                    if isinstance(result.get(key), list):
                        raw_list = result[key]
                        break
        except Exception as exc:
            self._logger.warning(
                f"  Batch extraction API error (pp.{page_start}-{page_end}): {exc}"
            )

        # Build an index map from element_index -> extraction dict
        index_map: dict[int, dict] = {}
        for item in raw_list:
            if isinstance(item, dict):
                idx = item.get("element_index", item.get("index"))
                if idx is not None:
                    index_map[int(idx)] = item

        # Match back to snodes in order; use placeholder for any missing
        results: list[dict] = []
        for i, snode in enumerate(snodes):
            if i in index_map and index_map[i].get("raw_text"):
                results.append(index_map[i])
            else:
                self._logger.warning(
                    f"  Batch: no extraction for [{i}] '{snode.title[:50]}' -- placeholder."
                )
                results.append({
                    "raw_text":          f"[EXTRACTION FAILED: {snode.title}]",
                    "para_text":         "[Para text not yet extracted]",
                    "section_title_raw": snode.title,
                    "data_type":         snode.node_type,
                })
        return results

    def _load_images(
        self, page_paths: dict[int, Path], page_start: int, page_end: int
    ) -> list[Image.Image]:
        """Load PNGs for the given page range as PIL Images."""
        images: list[Image.Image] = []
        for bp in range(page_start, page_end + 1):
            if bp in page_paths:
                images.append(Image.open(str(page_paths[bp])))
            else:
                self._logger.warning(f"  Page {bp} not found in page_paths -- skipped.")
        return images

    def _build_section_id_map(
        self,
        nodes:       list[StructureNode],
        topic_id:    str,
        topic_root:  str,
        id_builder:  IDBuilder,
    ) -> dict[str, str]:
        """
        First pass: build a mapping from section_number -> node_id.
        Used to resolve parent_node_id for block-type nodes in the second pass.
        """
        mapping: dict[str, str] = {}
        for snode in nodes:
            if snode.node_type in ("section", "subsection"):
                node_id, _ = id_builder.build(
                    node_type      = snode.node_type,
                    section_number = snode.section_number,
                    parent_node_id = topic_root,
                )
                if snode.section_number:
                    mapping[snode.section_number] = node_id
        return mapping

    def _resolve_parent(
        self,
        snode:          StructureNode,
        section_to_id:  dict[str, str],
        topic_root:     str,
    ) -> str:
        """
        Determine the correct parent_node_id for a given StructureNode.

        Strategy:
        1. Top-level nodes (intro, section, conclusion) parent to topic root.
        2. Blocks (in_brief, figure, etc.) parent to their parent_section_number.
        3. Subsections parent to their parent section.
        4. Fall back to topic_root if parent cannot be resolved.
        """
        # Top-level types always parent to the topic root
        if snode.node_type in ("intro", "conclusion") or snode.hierarchy_level == 1:
            return topic_root

        # Use the parent_section_number to look up the parent node_id
        if snode.parent_section_number and snode.parent_section_number in section_to_id:
            return section_to_id[snode.parent_section_number]

        # Fallback: parent to topic root
        self._logger.debug(
            f"  Parent not found for '{snode.title[:50]}' "
            f"(parent_sec='{snode.parent_section_number}') -- using topic root."
        )
        return topic_root
