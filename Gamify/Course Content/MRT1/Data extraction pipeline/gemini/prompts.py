# ================================================================================
# gemini/prompts.py  --  All Gemini Prompt Templates (Centralised)
# ================================================================================
#
# PURPOSE:
#   The single authoritative source for every prompt sent to the Gemini API.
#   Keeping all prompts here means they can be tuned, versioned, and reviewed
#   without touching any business-logic code.  All other modules call methods
#   on the PromptLibrary class -- they never construct prompt strings themselves.
#
# LOGICAL ALGORITHM:
#   PromptLibrary is a static utility class (no instance state).  Each method
#   receives the runtime parameters needed to fill the template and returns
#   a complete, ready-to-send prompt string.
#
#   Prompt design principles applied throughout:
#     1. Always provide the MRT1 / CeMAP context so Gemini understands the
#        domain and content structure of the book.
#     2. Enumerate allowed values explicitly (data_type vocabulary, node_type
#        list) to minimise hallucination of new type names.
#     3. Specify the EXACT JSON schema to return in every prompt.  Gemini is
#        called with response_mime_type="application/json" so it MUST return
#        valid JSON matching the specified schema.
#     4. For verbatim extraction prompts: repeat the "VERBATIM" requirement
#        multiple times -- this is the single most important rule in the
#        whole pipeline.
#     5. For fix prompts: include the previous extraction AND the specific
#        issue list so Gemini can make targeted corrections rather than a
#        full re-extraction from scratch.
#
# PREREQUISITES:
#   - Python 3.10+
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  structure_scanner.py, content_extractor.py, tyk_extractor.py,
#               qa_validator.py, recursive_fixer.py
#   - Uses:     nothing (no internal imports)
#
# NOTES:
#   - All f-string templates use double-brace {{ }} for literal braces in the
#     JSON examples (Python f-string escaping requirement).
#   - The data_type vocabulary list in STRUCTURE_SCAN_PROMPT must always match
#     Section 6 of MRT1_Pipeline_Reference.md.  If a new type is added to the
#     Reference doc, add it here first.
#   - temperature=0.1 is used for all extraction and QA prompts (determinism).
#     The paraphrase prompt uses temperature=0.4 for slightly more natural prose.
# ================================================================================

from __future__ import annotations


class PromptLibrary:
    """
    Static container for all Gemini prompt templates.
    All methods are class methods -- never instantiate this class.
    """

    # ------------------------------------------------------------------
    # Phase 2 -- Structure Scan
    # Sent once with ALL topic pages simultaneously.
    # ------------------------------------------------------------------

    @classmethod
    def structure_scan(cls, topic_number: int, page_start: int, page_end: int) -> str:
        """
        Full-chapter structural analysis prompt.
        Receives all page images at once so Gemini has complete context
        to accurately identify where each node starts and ends.

        Returns a JSON array of structural element descriptors.
        """
        return f"""You are analysing Chapter/Topic {topic_number} of the MRT1 (Certificate in Mortgage Advice and Practice) textbook, published by the Chartered Insurance Institute (CII).

I have provided images of ALL pages from this chapter (book pages {page_start} to {page_end}, as printed at the bottom of each page).

YOUR TASK: Identify and list EVERY structural element in this chapter, in page order.

ALLOWED NODE TYPES (use only these exact string values):
- "intro"               : Topic introduction with learning objectives (start of chapter)
- "section"             : Top-level numbered section  e.g. "4.1 ..."
- "subsection"          : Numbered sub-section within a section  e.g. "4.1.1 ..."
- "definition"          : Key term definition panel or box
- "figure"              : Any diagram, chart, flowchart, or illustration
- "in_brief"            : "In brief" summary box (often has a coloured header)
- "important"           : "Important" highlighted panel
- "factfind"            : "Fact find" callout or activity box
- "check_understanding" : "Check your understanding" question(s) with inline answers
- "activity"            : Structured activity, table exercise, or comparative task
- "case_study"          : Case study narrative
- "conclusion"          : Topic conclusion or summary section
- "test_your_knowledge" : "Test your knowledge" numbered questions (near end of chapter, NO answers shown)

RULES:
1. Capture EVERY element without exception.
2. section_number: use the printed number exactly (e.g. "4.1", "4.1.2"). Use "" for elements with no section number.
3. parent_section_number: the section_number of the parent; null if this element is top-level.
4. hierarchy_level: 1 for intro and top-level sections, 2 for subsections and special blocks inside a section, 3 for blocks nested inside a subsection.
5. page_start and page_end are the BOOK page numbers as printed at the bottom of the page (not PDF index numbers).
6. If a section ends on the same page that the next section starts, page_end equals that shared page number.
7. For figure nodes: title should be the full caption as printed (e.g. "Figure 4.1 Types of mortgage").
8. Do NOT merge separate structural elements into one entry.

Return ONLY a JSON array. No explanatory text before or after. Example format:
[
  {{"node_type": "intro", "title": "Topic {topic_number} ...", "page_start": {page_start}, "page_end": {page_start}, "section_number": "", "parent_section_number": null, "hierarchy_level": 1}},
  {{"node_type": "section", "title": "4.1 ...", "page_start": {page_start + 1}, "page_end": {page_start + 3}, "section_number": "4.1", "parent_section_number": null, "hierarchy_level": 1}},
  {{"node_type": "in_brief", "title": "In brief: ...", "page_start": {page_start + 2}, "page_end": {page_start + 2}, "section_number": "", "parent_section_number": "4.1", "hierarchy_level": 2}}
]"""

    # ------------------------------------------------------------------
    # Phase 3 -- Content Extraction
    # Sent once per node with only that node's pages.
    # ------------------------------------------------------------------

    @classmethod
    def content_extraction(
        cls,
        topic_number: int,
        node_type:    str,
        title:        str,
        page_start:   int,
        page_end:     int,
    ) -> str:
        """
        Per-node verbatim extraction prompt.
        Receives only the pages that span the target node.
        """
        return f"""You are extracting content from the MRT1 (Certificate in Mortgage Advice and Practice) textbook for the CeMAP qualification.

I have provided images of book pages {page_start} to {page_end}.

EXTRACT THIS ELEMENT:
  Node type : {node_type}
  Title     : {title}

FIELD EXTRACTION RULES:

1. raw_text  --  VERBATIM text, word-for-word exactly as printed in the book.
   - Copy every word, bullet point, number, and heading exactly as they appear.
   - Permitted cleaning only: join hyphenated line-break words (e.g. "mort-\\ngage" -> "mortgage"); normalise whitespace to single spaces.
   - Include the section heading/title as the FIRST LINE of raw_text.
   - Preserve all list markers (bullets, a/b/c, i/ii/iii, numbered items).
   - Do NOT omit any sentences, clauses, or bullet points.
   - Do NOT paraphrase even a single word.
   - EXCEPTION for "figure" nodes: describe the diagram instead of transcribing, using this format:
       "[diagram: Figure N.N <caption title>\\n<describe all labels, categories, arrows, flow, and key distinctions visible>\\nVisual cues likely include <colours, icons, arrows, layout>.]"
   - For "check_understanding" nodes: include BOTH the question text AND its answer.

2. para_text  --  Student-friendly paraphrase for CeMAP exam preparation.
   - Summarise the content clearly and concisely for a student.
   - This is the ONLY field where rewriting and condensing are permitted.
   - Must not be empty.

3. section_title_raw  --  The exact heading or label as printed (e.g. "4.1 Key mortgage terms").

4. data_type  --  Confirm or correct the node type. Must be exactly one of:
   intro, section, subsection, definition, figure, in_brief, important,
   factfind, check_understanding, activity, case_study, conclusion

Return ONLY a JSON object with these four fields:
{{
  "raw_text": "...",
  "para_text": "...",
  "section_title_raw": "...",
  "data_type": "..."
}}"""

    # ------------------------------------------------------------------
    # Phase 3 -- Batch Content Extraction  (NEW)
    # Sent once per unique page range with ALL nodes on those pages.
    # Replaces multiple single-node calls with one call per page group.
    # ------------------------------------------------------------------

    @classmethod
    def content_extraction_batch(
        cls,
        topic_number: int,
        page_start:   int,
        page_end:     int,
        elements:     list[dict],   # [{"index": 0, "node_type": "...", "title": "..."}, ...]
    ) -> str:
        """
        Batch extraction prompt: extract ALL listed elements from the page image(s)
        in a single Gemini call.

        Sending all elements on a page together gives Gemini full context to
        distinguish between adjacent boxes (e.g. "Conveyance" definition vs
        "Mortgage and mortgagor" definition on the same page).

        elements: list of dicts with keys: index, node_type, title
        Returns a JSON array indexed by element index.
        """
        elements_block = "\n".join(
            f'  [{e["index"]}] type={e["node_type"]}  title="{e["title"]}"'
            for e in elements
        )

        return f"""You are extracting content from the MRT1 (Certificate in Mortgage Advice and Practice) textbook for the CeMAP qualification.

I have provided images of book pages {page_start} to {page_end} (Topic {topic_number}).

EXTRACT ALL of the following elements that appear on these pages:
{elements_block}

Each element has an index number in square brackets. Return one result per element.

FIELD EXTRACTION RULES (apply to every element):

1. raw_text  --  VERBATIM text, word-for-word exactly as printed in the book.
   - Copy every word, bullet point, number, and heading exactly as they appear.
   - Permitted cleaning only: join hyphenated line-break words; normalise whitespace.
   - Include the section heading/title as the FIRST LINE of raw_text.
   - Preserve all list markers (bullets, a/b/c, i/ii/iii, numbered items).
   - Do NOT omit any sentences, clauses, or bullet points. Do NOT paraphrase.
   - EXCEPTION for "figure" nodes: use this format instead:
       "[diagram: Figure N.N <caption>\\n<describe labels, arrows, flow, categories>\\nVisual cues likely include <colours/icons/arrows>.]"
   - For "check_understanding" nodes: include BOTH question AND answer.

2. para_text  --  Student-friendly paraphrase for CeMAP exam preparation.
   - The ONLY field where rewriting is permitted. Must not be empty.

3. section_title_raw  --  Exact heading/label as printed.

4. data_type  --  Must be exactly one of:
   intro, section, subsection, definition, figure, in_brief, important,
   factfind, check_understanding, activity, case_study, conclusion

Return ONLY a JSON array with one object per element, in the same order as listed above:
[
  {{
    "element_index": 0,
    "raw_text": "...",
    "para_text": "...",
    "section_title_raw": "...",
    "data_type": "..."
  }},
  {{
    "element_index": 1,
    "raw_text": "...",
    "para_text": "...",
    "section_title_raw": "...",
    "data_type": "..."
  }}
]"""

    # ------------------------------------------------------------------
    # Phase 4 -- QA Accuracy Check
    # Sent once per node with that node's pages + extracted raw_text.
    # ------------------------------------------------------------------

    @classmethod
    def qa_accuracy(
        cls,
        node_id:    str,
        node_type:  str,
        page_start: int,
        page_end:   int,
        raw_text:   str,
    ) -> str:
        """
        Per-node verbatim accuracy verification prompt.
        Gemini is shown the page images AND the extracted raw_text and asked
        to judge how accurately the extraction matches the book.
        """
        # Truncate raw_text preview to avoid token overflow on very long nodes
        preview = raw_text[:3000] + " ...[truncated]" if len(raw_text) > 3000 else raw_text

        return f"""You are performing QUALITY ASSURANCE on a textbook extraction pipeline.

I have provided images of book pages {page_start} to {page_end} from the MRT1 textbook.

NODE BEING CHECKED:
  node_id   : {node_id}
  node_type : {node_type}

EXTRACTED raw_text (claimed to be verbatim from the pages above):
---
{preview}
---

YOUR TASK: Compare the extracted raw_text against the actual page images.

CHECK FOR:
1. Words changed, paraphrased, or incorrectly transcribed (any deviation from verbatim).
2. Content visible on the pages that belongs to this node but is MISSING from raw_text.
3. Text that appears cut off mid-sentence or is missing its ending.
4. Sentences or bullet points present in raw_text that do NOT appear in the pages (hallucination).

NOTE: For "figure" nodes, the raw_text uses "[diagram: ...]" format -- check that the
      diagram description accurately reflects what is visually shown on the page.

SCORING GUIDE:
  100    : Perfectly verbatim and complete
  90-99  : Minor formatting differences only (whitespace, bullet style) -- no wording changes
  70-89  : Some words changed or small sections missing
  Below 70: Significant inaccuracies or substantial content missing

Return ONLY a JSON object:
{{
  "accuracy_score": <integer 0-100>,
  "issues": ["<specific issue 1>", "<specific issue 2>"],
  "passed": <true if accuracy_score >= 95, otherwise false>
}}

If the extraction is perfectly accurate: {{"accuracy_score": 100, "issues": [], "passed": true}}"""

    # ------------------------------------------------------------------
    # Phase 4 -- QA Coverage Check
    # Sent ONCE for the whole topic with all pages + a node summary.
    # ------------------------------------------------------------------

    @classmethod
    def qa_coverage(
        cls,
        topic_number: int,
        page_start:   int,
        page_end:     int,
        nodes_summary: str,
    ) -> str:
        """
        Full-chapter coverage verification prompt.
        Checks whether any structural element visible in the pages is
        missing from the extracted node list.

        nodes_summary: compact listing of extracted nodes (node_id, type, title, pages).
        """
        return f"""You are performing a COVERAGE CHECK on a textbook extraction.

I have provided images of ALL pages from Topic {topic_number} (book pages {page_start} to {page_end}) of the MRT1 textbook.

NODES ALREADY EXTRACTED (compact listing):
{nodes_summary}

YOUR TASK: Compare what is visible in the page images against the extracted node list.

LOOK FOR any elements visible in the pages that are MISSING from the node list:
- Any numbered sections or subsections not captured
- Any special boxes not listed: "In brief", "Definition", "Important", "Fact find"
- Any figures, diagrams, illustrations, or charts not captured
- Any "Check your understanding" blocks not listed
- Any "Activity" or "Case study" blocks not listed
- Any "Test your knowledge" questions not listed
- The topic introduction (learning objectives) if missing
- The topic conclusion if missing

Return ONLY a JSON object:
{{
  "coverage_passed": <true if nothing is missing, false otherwise>,
  "missing_elements": [
    {{"description": "...", "approximate_page": <book page number>}}
  ]
}}

If nothing is missing: {{"coverage_passed": true, "missing_elements": []}}"""

    # ------------------------------------------------------------------
    # Phase 5 -- Recursive Fix
    # Sent per failing node with page images + previous extraction + issues.
    # ------------------------------------------------------------------

    @classmethod
    def fix_extraction(
        cls,
        node_id:           str,
        node_type:         str,
        page_start:        int,
        page_end:          int,
        previous_raw_text: str,
        issues:            list[str],
    ) -> str:
        """
        Targeted re-extraction prompt for a node that failed QA.
        Gives Gemini the previous attempt and the specific issues to fix,
        so it can make surgical corrections rather than starting from scratch.
        """
        issues_block = "\n".join(f"  - {issue}" for issue in issues) if issues else "  - General accuracy below threshold"
        preview = previous_raw_text[:2000] + " ...[truncated]" if len(previous_raw_text) > 2000 else previous_raw_text

        return f"""You are CORRECTING a textbook extraction that failed quality assurance.

I have provided images of book pages {page_start} to {page_end} from the MRT1 textbook.

NODE TO FIX:
  node_id   : {node_id}
  node_type : {node_type}

PREVIOUS raw_text (which had accuracy issues):
---
{preview}
---

QA FOUND THESE SPECIFIC ISSUES:
{issues_block}

YOUR TASK: Re-extract the raw_text for this node, fixing the issues listed above.

RULES:
- raw_text must be VERBATIM -- copy every word exactly as it appears in the pages.
- Fix only the identified issues; do not change parts of the text that were already correct.
- Ensure the text is complete -- not cut off mid-sentence and not missing any content.
- Update para_text to reflect any corrections made to raw_text.

Return ONLY a JSON object:
{{
  "raw_text": "...",
  "para_text": "..."
}}"""

    # ------------------------------------------------------------------
    # TYK -- Question Extraction
    # ------------------------------------------------------------------

    @classmethod
    def tyk_extract_questions(cls, topic_number: int) -> str:
        """
        Prompt to extract all TYK questions from the end-of-chapter pages.
        Returns a JSON array of question objects.
        """
        return f"""You are extracting "Test Your Knowledge" questions from the end of Topic {topic_number} in the MRT1 textbook.

These questions are numbered and appear near the end of the chapter for self-assessment.
There are NO answers shown on these pages -- answers are in a separate section at the back of the book.

For each question, extract:
- question_number : integer (1, 2, 3 ... in order as printed)
- question_raw    : VERBATIM question text exactly as printed (include the question number prefix if printed, e.g. "1. Which of the following...")
- options_raw     : for multiple-choice questions, verbatim options as a single string with "\\n" between each option
                    (e.g. "a) Higher.\\nb) Lower.\\nc) The same.\\nd) Variable.")
                    Set to null for open-ended questions that have no a/b/c/d options.
- page            : book page number where this question appears (as printed)

Return ONLY a JSON array:
[
  {{
    "question_number": 1,
    "question_raw": "...",
    "options_raw": "a) ...\\nb) ...\\nc) ...\\nd) ...",
    "page": 93
  }},
  {{
    "question_number": 2,
    "question_raw": "...",
    "options_raw": null,
    "page": 93
  }}
]"""

    # ------------------------------------------------------------------
    # TYK -- Answer Extraction
    # ------------------------------------------------------------------

    @classmethod
    def tyk_extract_answers(cls, topic_number: int) -> str:
        """
        Prompt to extract TYK answers from the Answers section at the back of the book.
        Returns a JSON array of answer objects keyed by question number.
        """
        return f"""You are extracting answers to "Test Your Knowledge" questions for Topic {topic_number} from the MRT1 textbook.

These pages are from the Answers section at the back of the book.

For each answer that belongs to Topic {topic_number}, extract:
- question_number : integer matching the original question number
- answer_raw      : VERBATIM answer text exactly as printed (include the full explanation, not just the letter)

Return ONLY a JSON array:
[
  {{
    "question_number": 1,
    "answer_raw": "..."
  }}
]

Only include answers that belong to Topic {topic_number}. Ignore answers for other topics."""

    # ------------------------------------------------------------------
    # TYK -- Paraphrase Generation
    # Called once per TYK node to generate para_text.
    # ------------------------------------------------------------------

    @classmethod
    def tyk_paraphrase(
        cls,
        question_raw: str,
        options_raw:  str | None,
        answer_raw:   str,
    ) -> str:
        """
        Prompt to generate a student-friendly para_text combining the TYK question
        and its answer.  This is the only TYK prompt that does NOT need page images.
        """
        options_section = f"Options: {options_raw}" if options_raw else "This is an open-ended question."
        return f"""Write a student-friendly paraphrase combining the following CeMAP exam question and answer.
The para_text should help a student understand both the question and the correct answer.
Keep it concise (2-4 sentences).

Question : {question_raw}
{options_section}
Answer   : {answer_raw}

Return ONLY a JSON object:
{{"para_text": "..."}}"""

    # ------------------------------------------------------------------
    # Phase 2 QA -- Page Number Alignment Check
    # Sent once per topic immediately after structure scan completes.
    # Used to detect PAGE_OFFSET mismatches before Phase 3 begins.
    # ------------------------------------------------------------------

    @classmethod
    def page_number_check(cls) -> str:
        """
        Single-image prompt that reads the printed page number from a rendered
        PDF page.  Used by StructureScanner._validate_page_offset() to detect
        whether the page_paths keys match what is actually printed on the pages.

        If the number returned differs from the expected key, all structure map
        node page references are shifted to compensate -- preventing Phase 3
        from extracting content from the wrong pages.
        """
        return """Look at the bottom of this page image from a textbook.
There is a page number printed at the bottom of the page (a small integer, e.g. 95, 96, 120).

Read that printed number carefully and return it.

Return ONLY a JSON object:
{"printed_page": <integer>}"""
