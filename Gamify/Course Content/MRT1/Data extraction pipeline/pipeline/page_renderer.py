# ================================================================================
# pipeline/page_renderer.py  --  PDF Page Renderer  (Phase 1)
# ================================================================================
#
# PURPOSE:
#   Converts specified pages of the MRT1 PDF into PNG image files at 150 DPI
#   using pdf2image.  These PNG files are the shared visual input for all
#   subsequent pipeline phases: structure scan, content extraction, and QA.
#
# LOGICAL ALGORITHM:
#   render_range(page_start, page_end) iterates over book page numbers in the
#   given range.  For each page:
#     1. Compute the 1-based PDF index:  pdf_idx = book_page + PAGE_OFFSET
#        (PAGE_OFFSET = 7, verified for T01-T03 of MRT1).
#     2. Check whether the PNG already exists on disk.  If so, skip rendering
#        (idempotent -- safe to re-run without duplicating work).
#     3. Call pdf2image.convert_from_path() with first_page=pdf_idx and
#        last_page=pdf_idx to render exactly one page at a time.
#     4. Save the PIL image as a PNG to the topic's pages directory.
#     5. Return a mapping  {book_page_number: Path_to_PNG}  so callers can
#        look up the file for any page number.
#
#   All images are saved under:
#       workdir/{topic_id}/pages/page_{NNN}.png
#   where NNN is the zero-padded book page number.
#
# PREREQUISITES:
#   - pip install pdf2image Pillow
#   - Poppler installed and its /bin on system PATH  (or POPPLER_PATH set in config).
#     Windows download: https://github.com/oschwartz10612/poppler-windows/releases
#     Verify with: pdftoppm -v
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  orchestrator.py  (called in Phase 1, then paths passed to all phases)
#   - Uses:     config.py (PDF_PATH, PAGE_OFFSET, DPI, WORKDIR, POPPLER_PATH)
#               utils/logger.py
#
# NOTES:
#   - Rendering is the most time-consuming step for large topics (e.g. 30 pages
#     at 150 DPI takes ~20-40 seconds depending on PDF complexity).
#   - Because rendered PNGs are cached on disk, the orchestrator can re-run any
#     phase without re-rendering.  Delete the workdir/{topic_id}/pages/ folder
#     to force a fresh render.
#   - pdf2image raises PDFInfoNotInstalledError if Poppler is not found.
#     A friendly error message with installation instructions is raised in its
#     place to avoid confusing the user.
# ================================================================================

from __future__ import annotations

from pathlib import Path

from PIL import Image

import config
from utils.logger import get_logger


class PageRenderer:
    """
    Renders a range of MRT1 PDF book pages to PNG files on disk.

    One instance per pipeline run is sufficient -- it is stateless except
    for the topic's pages directory path.
    """

    def __init__(self, topic_id: str) -> None:
        """
        Args:
            topic_id: Zero-padded topic string, e.g. "T04".
                      Used to create an isolated pages folder under workdir.
        """
        self._topic_id  = topic_id
        self._logger    = get_logger()
        self._pages_dir = Path(config.WORKDIR) / topic_id / "pages"
        self._pages_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render_range(self, page_start: int, page_end: int) -> dict[int, Path]:
        """
        Render all book pages from page_start to page_end (inclusive) as PNGs.

        Skips pages that already have a PNG on disk (idempotent).

        Args:
            page_start: First book page number (as printed in the book).
            page_end:   Last book page number (as printed in the book).

        Returns:
            dict mapping each book page number to its absolute PNG Path.

        Raises:
            FileNotFoundError: If the source PDF is not found.
            RuntimeError:      If Poppler is not installed / not on PATH.
        """
        self._check_pdf_exists()
        self._check_poppler()

        result: dict[int, Path] = {}
        total_pages = page_end - page_start + 1
        rendered    = 0
        cached      = 0

        self._logger.info(
            f"[Phase 1] Rendering {total_pages} pages "
            f"(book pp. {page_start}-{page_end}) ..."
        )

        for book_page in range(page_start, page_end + 1):
            png_path = self._png_path(book_page)

            if png_path.exists():
                result[book_page] = png_path
                cached += 1
                self._logger.debug(f"  Page {book_page:03d}: cached ({png_path.name})")
                continue

            # Render this page
            pdf_index = book_page + config.PAGE_OFFSET   # 1-based PDF page index
            try:
                from pdf2image import convert_from_path
                images = convert_from_path(
                    config.PDF_PATH,
                    dpi=config.DPI,
                    first_page=pdf_index,
                    last_page=pdf_index,
                    poppler_path=config.POPPLER_PATH,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"pdf2image failed on book page {book_page} "
                    f"(PDF index {pdf_index}): {exc}"
                ) from exc

            images[0].save(str(png_path), "PNG")
            result[book_page] = png_path
            rendered += 1
            self._logger.debug(f"  Page {book_page:03d}: rendered -> {png_path.name}")

        self._logger.info(
            f"[Phase 1] Complete: {rendered} rendered, {cached} from cache."
        )
        return result

    def load_images(
        self, page_paths: dict[int, Path], book_pages: list[int]
    ) -> list[Image.Image]:
        """
        Load a subset of rendered PNGs as PIL Image objects.

        Args:
            page_paths:  Mapping from book page number to PNG path
                         (returned by render_range).
            book_pages:  Ordered list of book page numbers to load.

        Returns:
            List of PIL Images in the order specified by book_pages.
        """
        images: list[Image.Image] = []
        for bp in book_pages:
            if bp not in page_paths:
                self._logger.warning(f"Page {bp} not in rendered page_paths -- skipping.")
                continue
            images.append(Image.open(str(page_paths[bp])))
        return images

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _png_path(self, book_page: int) -> Path:
        """Return the expected PNG path for a given book page number."""
        return self._pages_dir / f"page_{book_page:03d}.png"

    def _check_pdf_exists(self) -> None:
        """Raise a clear error if the source PDF cannot be found."""
        if not Path(config.PDF_PATH).exists():
            raise FileNotFoundError(
                f"Source PDF not found: {config.PDF_PATH}\n"
                f"Expected location: MRT1 2025 final full v2.pdf\n"
                f"Check MRT1_DIR in config.py."
            )

    @staticmethod
    def _check_poppler() -> None:
        """
        Verify Poppler is available before starting a potentially long render.
        Raises a friendly error with installation instructions if not found.
        """
        try:
            from pdf2image import convert_from_path   # noqa: F401  (import check only)
            import subprocess
            cmd = [config.POPPLER_PATH + r"\pdftoppm.exe"
                   if config.POPPLER_PATH else "pdftoppm", "-v"]
            result = subprocess.run(cmd, capture_output=True, timeout=5)
            # pdftoppm prints version to stderr; exit 0 means it's found
        except FileNotFoundError:
            raise RuntimeError(
                "Poppler not found on PATH.\n"
                "Install it from: https://github.com/oschwartz10612/poppler-windows/releases\n"
                "Then add the /bin folder to your system PATH, OR\n"
                "set POPPLER_PATH in config.py to the absolute /bin path."
            )
        except Exception:
            pass   # other errors (e.g. timeout) -- proceed and let pdf2image handle it
