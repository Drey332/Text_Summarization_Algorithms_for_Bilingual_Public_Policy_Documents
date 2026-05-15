"""
Text Preprocessing file for Project 7.

Since the goal of the project is to analyze text using three different
extractive summarization algorithms, namely TextRank, greedy submodular, and
lazy greedy, I need to preprocess the documents before I can honestly compare
their quality, runtime, and memory usage.

The reason is simple: all three algorithms depend on the text representation.
TextRank builds a graph where sentences are vertices and sentence similarities
become edges. Greedy submodular and lazy greedy both ask which sentence adds the
most new information under a summary budget. If the input still has PDF headers,
page numbers, catalog codes, repeated UN labels, broken words, and bad French
tokenization, then the algorithms may accidentally rank PDF noise instead of
policy meaning. That would make my experiment unfair because I would be testing
the messiness of PDF extraction more than the algorithms.

Based on the nature of my corpus, I have to make a few design choices obvious:

1. The corpus is bilingual, English and French, so I cannot use an English-only
   tokenizer. French words like "développement", "dépend", and "l'économie"
   need to stay intact. This is why I use a Unicode-aware regex(regular expression to keep the accented french words from being split).

2. The corpus is public policy documentation, mostly UN-style PDFs. These files
   contain repeated headers, footers, document symbols, dates, page numbers, and
   formatting leftovers. This is why I remove PDF junk before counting anything.
3. The algorithms are extractive, meaning they select real sentences from the
   original document. This is why I save a clean sentence file separately. The
   sentence file is the version TextRank, greedy submodular, and lazy greedy can
   use when they need candidate sentences.
4. The algorithms also need a cleaner word-level representation for similarity,
   coverage, redundancy, and later MapReduce-style word counting. This is why I
   also save a preprocessed lemma file where words are tokenized, stopwords are
   removed, and grammatical forms are reduced with spaCy.
5. I keep the outputs organized into separate folders because each folder has a
   different job:
   - Data/Converted_Text keeps the raw text extracted from the PDF.
   - Data/Clean_Text keeps the readable cleaned document.
   - Data/Clean_Sentences keeps sentence units for extractive summarization.
   - Data/Preprocessed keeps final lemma tokens for counting/similarity work.
   - Data/Preprocessing_Reports keeps inspection numbers so I can check whether
     preprocessing removed too much or too little.

So this file is not the main intellectual contribution of the project, but it is
the foundation that makes the later comparison meaningful. If preprocessing is
inconsistent between English and French, then the algorithms may look better or
worse for the wrong reason.

Update to preprocessing after checking TextRank again:
After running TextRank on the cleaned sentence files, i realized that the
algorithm is reading from the right place, Data/Clean_Sentences, but those
sentence files are still not clean enough yet. TextRank is not causing the junk.
It is only ranking the sentence candidates that preprocessing gives it.

What i found:
- Some documents still have PDF extraction symbols like +, !, and weird J
  hyphen breaks inside the actual sentence text.
- Some very long documents still include the table of contents as sentence
  candidates, especially the Law of the Sea file.
- Some French files still keep running page titles like
  | déclaration universelle des droits de l'homme | inside the sentences.
- Some Kyoto files still have page markers like - 2 -, - 9 -, and - 19 -.
- Some annexes and tables are being treated like normal prose.
- Some sentence candidates are way too long because legal paragraphs, numbered
  clauses, and article sections are not being split well enough.

Why this matters:
TextRank, greedy submodular, and lazy greedy all depend on the candidate
sentences. If the candidates contain table of contents lines, page headers,
annex tables, page numbers, or giant paragraph blocks, then the algorithms may
rank formatting noise instead of the real policy meaning. That would make the
summary look bad and would also make the experiment unfair, because i would be
measuring PDF extraction problems instead of summarization quality.

How i need to improve the preprocessing:
1. Normalize extraction symbols before sentence splitting, especially +, !, and
   broken J hyphen artifacts.
2. Remove table of contents blocks before they become sentence candidates.
3. Remove repeated headers and footers using frequency-based checks, not only
   hardcoded labels.
4. Strip inline page numbers and page markers like - 9 - or -21-.
5. Split UN/legal text more carefully before articles, numbered paragraphs,
   list markers like (a), a), (i), and long semicolon-separated clauses.
6. Filter sentence candidates that are mostly headers, article labels, table
   rows, annex material, or too long to be useful as extractive summary units.
7. Keep the readable cleaned sentence for final display, but use a more
   normalized version for scoring so similarity is not driven by formatting.
8. Add simple QA counts to the preprocessing report so i can verify the cleanup:
   plus-symbol artifacts, pipe headers, table-of-contents lines, page markers,
   annex/table lines, average sentence length, and max sentence length.

The main goal is simple: Clean_Sentences should contain real readable sentence
candidates, not PDF furniture. Once that is true, TextRank and the later greedy
algorithms will have a fair input to summarize.


To run the file in terminal use:
python3 Algorithms/text_preprocessing.py

"""

from collections import Counter
from pathlib import Path
import json
import re
import unicodedata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "Data"

# I split the outputs by purpose instead of dumping everything into one folder.
# This makes the pipeline easier to inspect: one folder shows PDF extraction,
# one shows cleaned readable text, one shows sentence candidates, one shows final
# lemma tokens, and one shows the report numbers.
CONVERTED_TEXT_FOLDER = DATA_FOLDER / "Converted_Text"
CLEAN_TEXT_FOLDER = DATA_FOLDER / "Clean_Text"
CLEAN_SENTENCE_FOLDER = DATA_FOLDER / "Clean_Sentences"
PREPROCESSED_FOLDER = DATA_FOLDER / "Preprocessed"
REPORT_FOLDER = DATA_FOLDER / "Preprocessing_Reports"

# These limits are for sentence candidates, not for the final summaries. UN
# legal text can be long, but once a candidate becomes hundreds of words long it
# stops being a useful sentence unit for TextRank or the greedy algorithms.
MIN_SENTENCE_WORDS = 5
MAX_SENTENCE_WORDS = 120

# spaCy models take time to load, so I keep them here after the first load.
# This matters because the long and very long documents are where runtime starts
# to matter for the project.
SPACY_MODELS = {}


def path_handler():
    """
    Handle all input and output paths for the preprocessing pipeline.

    So here basically this function is the path manager. Before I run the
    cleaning stages, I need to know where the raw files are and where each
    processed version should go.

    Why this matters for the project:
    TextRank, greedy submodular, and lazy greedy all need the same input
    organization so I can compare them fairly. If one algorithm reads raw PDFs
    and another reads cleaned text, then the comparison is not really about the
    algorithms anymore. This function creates one consistent folder structure
    that all three algorithms can reuse later.

    This project currently stores the PDFs like this:
    Data/English/Short_UN_Doc_EN.pdf
    Data/French/short_UN_Doc_FR.pdf

    This function prepares matching output folders like this:
    Data/Converted_Text/English/
    Data/Clean_Text/English/
    Data/Clean_Sentences/English/
    Data/Preprocessed/English/
    Data/Preprocessing_Reports/English/

    It also understands the older pattern:
    data/source=*/language=*/*.txt

    That way the preprocessing file can still work if I later reorganize the
    data by source, such as source=un or source=world_bank.

    What I give this function:
    Nothing directly. It uses the project folders defined at the top of this
    file.

    What this function gives back:
    A list of dictionaries. Each dictionary contains one input document and all
    of the output paths that will be used later in preprocessing.
    """

    print("I am looking for the project files that need preprocessing...")

    input_paths = []

    for language_folder in ["English", "French"]:
        folder_path = DATA_FOLDER / language_folder

        if not folder_path.exists():
            continue

        input_paths.extend(folder_path.glob("*.pdf"))
        input_paths.extend(folder_path.glob("*.txt"))

    older_data_folder = PROJECT_ROOT / "data"

    if older_data_folder.exists():
        input_paths.extend(older_data_folder.glob("source=*/language=*/*.pdf"))
        input_paths.extend(older_data_folder.glob("source=*/language=*/*.txt"))

    input_paths = sorted(set(input_paths), key=lambda path: str(path).lower())

    if not input_paths:
        raise FileNotFoundError(
            "I could not find PDFs or TXTs under Data/English, Data/French, "
            "or data/source=*/language=*"
        )

    collected_paths = []

    for input_path in input_paths:
        input_path = input_path.resolve()
        language = find_language_from_path(input_path)
        language_folder = language_code_to_folder(language)
        source = find_source_from_path(input_path)
        document_size = guess_document_size_from_name(input_path.name)

        converted_output_dir = CONVERTED_TEXT_FOLDER / language_folder
        clean_text_output_dir = CLEAN_TEXT_FOLDER / language_folder
        clean_sentence_output_dir = CLEAN_SENTENCE_FOLDER / language_folder
        preprocessed_output_dir = PREPROCESSED_FOLDER / language_folder
        report_output_dir = REPORT_FOLDER / language_folder

        for output_dir in [
            converted_output_dir,
            clean_text_output_dir,
            clean_sentence_output_dir,
            preprocessed_output_dir,
            report_output_dir,
        ]:
            output_dir.mkdir(parents=True, exist_ok=True)

        collected_paths.append(
            {
                "input_path": input_path,
                "source": source,
                "language": language,
                "language_folder": language_folder,
                "document_size": document_size,
                "converted_text_path": converted_output_dir / f"{input_path.stem}.txt",
                "clean_text_path": clean_text_output_dir / f"{input_path.stem}.txt",
                "clean_sentence_path": clean_sentence_output_dir
                / f"{input_path.stem}_sentences.txt",
                "preprocessed_path": preprocessed_output_dir
                / f"{input_path.stem}_lemmas.txt",
                "report_path": report_output_dir / f"{input_path.stem}_report.json",
            }
        )

        print(f"Oh I found this document: {input_path}")

    return collected_paths


def find_language_from_path(input_path):
    """
    Find the language from the file path.

    So here basically I am reading the folder names instead of hardcoding one
    language for every document. This matters because the project is bilingual:
    English documents need the English spaCy model, and French documents need
    the French spaCy model.

    Why:
    If I accidentally process French text with English assumptions, accented
    words and French grammar will be handled badly. Then the downstream
    similarity scores used by TextRank or the coverage scores used by the
    submodular algorithms would be distorted.

    What I give this function:
    A file path for one PDF or TXT document.

    What this function gives back:
    "en" for English or "fr" for French. If the path does not contain a clear
    language folder, I stop with an error because guessing would make the
    bilingual experiment unreliable.
    """

    for part in input_path.parts:
        clean_part = part.lower()

        if clean_part in {"english", "language=en", "en"}:
            return "en"

        if clean_part in {"french", "language=fr", "fr"}:
            return "fr"

    raise ValueError(f"I could not detect English or French from this path: {input_path}")


def language_code_to_folder(language):
    """
    Convert a short language code into the output folder name.

    I keep the output folders readable because it is easier to inspect:
    en -> English
    fr -> French

    Why:
    Later, when I compare English and French runtime or quality, I want the
    files to be separated clearly. This makes the bilingual part of the project
    visible in the folder structure instead of hidden in the code.

    What I give this function:
    A language label like "en", "english", "fr", or "french".

    What this function gives back:
    The matching readable folder name, either "English" or "French".
    """

    language = language.lower()

    if language in {"en", "english"}:
        return "English"

    if language in {"fr", "french"}:
        return "French"

    raise ValueError("language must be 'en', 'english', 'fr', or 'french'")


def find_source_from_path(input_path):
    """
    Find the source name from the path when it exists.

    In the older workflow I may have folders like source=un or source=world_bank.
    In the current project folder, the PDFs are UN documents, so I use 'un' as
    the default source.

    What I give this function:
    The path to one source document.

    What this function gives back:
    The source name from a source=... folder when it exists, otherwise "un".
    This keeps the report honest about where the documents came from.
    """

    for part in input_path.parts:
        if part.startswith("source="):
            return part.replace("source=", "")

    return "un"


def guess_document_size_from_name(file_name):
    """
    Guess the document size group from the file name.

    The project document groups the data into short, medium, long, and very long
    documents so I keep that label in the report. This helps later when I compare
    runtime and memory usage as document size increases.

    Why:
    One of my hypotheses is about scalability. TextRank may become expensive
    because it builds sentence graphs, while lazy greedy should reduce repeated
    marginal gain computations. Keeping this size label in the report helps me
    connect preprocessing outputs to the later scaling experiment.

    What I give this function:
    A document file name.

    What this function gives back:
    The size group label short, medium, long, very_long, or unknown. I use this
    label later to compare runtime and memory as the documents get larger.
    """

    file_name = file_name.lower()

    if "verylong" in file_name or "very_long" in file_name:
        return "very_long"

    if "long" in file_name:
        return "long"

    if "medium" in file_name:
        return "medium"

    if "short" in file_name:
        return "short"

    return "unknown"


def read_document_as_text(paths):
    """
    Read the raw document as text.

    So here basically this function hides the difference between PDF and TXT.
    If the input is a PDF, it uses PyMuPDF to convert the PDF into text first.
    If the input is already a TXT file, it simply reads it.

    Why:
    The algorithms should not care whether a document originally came from PDF
    or TXT. They should receive consistent text. This keeps file conversion as a
    preprocessing responsibility, not something each algorithm has to repeat.

    What I give this function:
    The path dictionary for one document.

    What this function gives back:
    The raw text as a string. It also saves the converted text file so I can
    inspect what came out of the PDF before heavier cleaning happens.
    """

    input_path = paths["input_path"]

    if input_path.suffix.lower() == ".pdf":
        text = convert_pdf_to_text(input_path)
    elif input_path.suffix.lower() == ".txt":
        text = input_path.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"I only know how to preprocess PDF and TXT files: {input_path}")

    paths["converted_text_path"].write_text(text, encoding="utf-8")

    return text


def convert_pdf_to_text(pdf_path):
    """
    Convert one PDF file into plain text using PyMuPDF.

    So here basically PyMuPDF opens the PDF, walks page by page, and extracts
    the text. I add a small page marker before each page so that the cleaning
    step can remove it later if needed.

    Why PyMuPDF:
    My project data starts as PDFs, and I need a reliable way to turn those PDFs
    into text before running algorithms. PyMuPDF is useful here because it reads
    PDF pages directly and gives me plain text without needing to manually copy
    anything. This also makes the preprocessing repeatable: if I rerun the
    experiment, I get the same extraction workflow.

    Install PyMuPDF with:
    python3 -m pip install PyMuPDF

    What I give this function:
    The path to one PDF file.

    What this function gives back:
    One plain-text string containing all extracted pages. I add page markers
    during extraction so later cleaning steps can recognize page boundaries.
    """

    try:
        import fitz
    except ImportError as error:
        raise ImportError(
            "PyMuPDF is not installed yet. Install it with: "
            "python3 -m pip install PyMuPDF"
        ) from error

    page_texts = []

    with fitz.open(pdf_path) as pdf_document:
        for page_number, page in enumerate(pdf_document, start=1):
            page_text = page.get_text("text")
            page_texts.append(f"\n[[PAGE {page_number}]]\n{page_text}")

    return "\n".join(page_texts)


def normalize_pdf_extraction_symbols(text):
    """
    Normalize obvious PDF extraction symbols before the real cleanup starts.

    Some of my PDFs do not use normal spaces after extraction. For example, the
    2030 Agenda has lines like Transforming+our+world and followJup. If I wait
    until tokenization to fix this, the sentence splitter has already been hurt.

    What I give this function:
    Raw or partially cleaned document text.

    What this function gives back:
    Text where obvious extraction symbols have been replaced with normal spaces
    or normal hyphens. This makes later sentence splitting more reliable.
    """

    text = text.replace("+", " ")
    text = text.replace("!", " ")
    text = text.replace("&", " ")

    # In some extracted UN PDFs a capital J is really a broken hyphen.
    text = re.sub(
        r"(?<=[A-Za-zÀ-ÖØ-öø-ÿ])J(?=[A-Za-zÀ-ÖØ-öø-ÿ])",
        "-",
        text,
    )

    return text


def strip_inline_page_markers(text):
    """
    Remove page labels that survived inside a line instead of on their own line.

    So here basically I am catching page numbers that PDF extraction mixed into
    the prose. I have to be careful because a number at the start of a real date
    should not automatically disappear.

    What I give this function:
    A line or text fragment that may still contain page markers.

    What this function gives back:
    The same text with page labels removed and whitespace normalized.
    """

    month_words = {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "janvier",
        "février",
        "fevrier",
        "mars",
        "avril",
        "mai",
        "juin",
        "juillet",
        "août",
        "aout",
        "septembre",
        "octobre",
        "novembre",
        "décembre",
        "decembre",
    }

    def remove_leading_page_number(match):
        number = match.group(1)
        next_word = match.group(2).lower()

        if next_word in month_words:
            return match.group(0)

        return f" {match.group(2)}"

    text = re.sub(
        r"^\s*(\d{1,4})\s+([^\W\d_]+)",
        remove_leading_page_number,
        text,
        flags=re.UNICODE,
    )
    text = re.sub(r"\s*-\s*\d{1,4}\s*-\s*", " ", text)
    text = re.sub(r"\bpage\s+\d+(\s+of\s+\d+)?\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b\d{1,4}\s+\d{1,4}\s+(?=(preamble|préambule|article|annex|annexe)\b)",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    return re.sub(r"\s+", " ", text).strip()


def strip_inline_layout_fragments(text):
    """
    Remove running titles and layout fragments that appear inside sentences.

    So here basically I am removing pieces of page design that got stuck inside
    sentence text, such as pipe-separated running headers or dotted table-of-
    contents leaders.

    What I give this function:
    A line, sentence, or text fragment.

    What this function gives back:
    A cleaner text fragment where layout furniture has been removed.
    """

    text = re.sub(r"\|\s*[^|]{3,160}\s*\|", " ", text)
    text = text.replace("|", " ")
    text = re.sub(r"\.{4,}\s*\d*", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def canonical_layout_line(line):
    """
    Build a comparable version of a line for repeated header/footer detection.

    So here basically I make different-looking versions of the same header look
    the same to the computer. For example, a page number may change, but the
    repeated title around it is still the same header.

    What I give this function:
    One raw line from the extracted document text.

    What this function gives back:
    A lowercase, simplified line used only for comparison. This is not display
    text; it is a helper form for detecting repeated layout noise.
    """

    line = normalize_pdf_extraction_symbols(line)
    line = strip_inline_layout_fragments(line)
    line = strip_inline_page_markers(line)
    line = line.lower()
    line = re.sub(r"\b\d+\b", " ", line)
    line = re.sub(r"[^a-zà-öø-ÿ]+", " ", line, flags=re.IGNORECASE)
    line = re.sub(r"\s+", " ", line)

    return line.strip()


def is_repeated_layout_line(line, line_counts):
    """
    Decide whether a line looks like a repeated PDF header or footer.

    What I give this function:
    One document line and a Counter of how often each canonical line appears.

    What this function gives back:
    True if the line looks like repeated layout noise, otherwise False. This is
    important because repeated headers can trick summarization algorithms into
    thinking formatting text is important content.
    """

    canonical_line = canonical_layout_line(line)

    if not canonical_line:
        return True

    repeated_count = line_counts.get(canonical_line, 0)
    tokens = unicode_aware_regex(canonical_line)

    if repeated_count >= 3 and len(tokens) <= 12:
        return True

    repeated_title_phrases = [
        "declaration universelle des droits de l'homme",
        "déclaration universelle des droits de l'homme",
        "transforming our world",
        "sustainable development",
        "united nations treaty series",
        "nations unies recueil des traités",
    ]

    if repeated_count >= 2:
        for phrase in repeated_title_phrases:
            if phrase in canonical_line:
                return True

    return False


def is_toc_start_line(line):
    """
    Detect the beginning of a table of contents block.

    What I give this function:
    One line from the extracted document.

    What this function gives back:
    True if the line looks like the start of a table of contents. I remove these
    blocks because a table of contents is document navigation, not summary
    content.
    """

    clean_line = canonical_layout_line(line)

    if clean_line in {"contents", "content", "table of contents", "page"}:
        return True

    if "contents page" in clean_line:
        return True

    if clean_line in {"sommaire", "table des matieres", "table des matières"}:
        return True

    return False


def has_toc_dotted_leader(line):
    """
    Detect table-of-contents rows that use dotted leaders to page numbers.

    What I give this function:
    One raw line from the document.

    What this function gives back:
    True if the line looks like "Section title ...... 12". That pattern usually
    means a table of contents row, not a sentence I want TextRank to rank.
    """

    return re.search(r"\.{6,}\s*\d+\s*$", line) is not None


def is_document_body_start(line):
    """
    Detect when a table of contents block has ended and real prose starts.

    What I give this function:
    One line that appears after a possible table of contents area.

    What this function gives back:
    True if the line looks like the start of real policy prose. This lets me
    stop skipping lines once the actual document body begins.
    """

    clean_line = canonical_layout_line(line)

    body_starters = [
        "this agenda is",
        "we the heads",
        "preamble the states parties",
        "the states parties",
        "states parties to this convention",
        "the parties to this",
        "the general assembly adopts",
        "the security council",
        "le programme de developpement",
        "le programme de développement",
        "preambule les etats parties",
        "préambule les états parties",
        "nous les chefs",
        "les etats parties",
        "les états parties",
        "les parties au present",
        "les parties au présent",
        "l assemblee generale adopte",
        "l assemblée générale adopte",
        "le conseil de securite",
        "le conseil de sécurité",
    ]

    for starter in body_starters:
        if clean_line.startswith(starter):
            return True

    return False


def is_toc_like_line(line):
    """
    Remove table-of-contents rows and structural headings.

    What I give this function:
    One document line.

    What this function gives back:
    True if the line looks like table-of-contents material, a cover title, or a
    bare structural heading. These are useful to a human reader of the PDF but
    bad as sentence candidates for summarization.
    """

    clean_line = canonical_layout_line(line)
    lower_line = line.lower()

    cover_title_lines = {
        "transforming our world",
        "the agenda for sustainable development",
        "the 2030 agenda for sustainable development",
        "sustainable development",
        "accord de paris",
        "paris agreement",
    }

    if clean_line in cover_title_lines:
        return True

    if re.search(r"\.{4,}\s*\d+\s*$", line):
        return True

    if re.fullmatch(r"(part|chapter|section|subsection)\s+[ivxlcdm0-9a-z .-]+", clean_line):
        return True

    if re.fullmatch(r"(partie|chapitre|section|sous section)\s+[ivxlcdm0-9a-z .-]+", clean_line):
        return True

    if re.fullmatch(r"article\s+\d+[a-z]?", clean_line):
        return True

    if re.fullmatch(r"article\s+(premier|[ivxlcdm]+)", clean_line):
        return True

    if "contents page" in clean_line or "table of contents" in clean_line:
        return True

    if len(unicode_aware_regex(clean_line)) <= 8 and re.search(
        r"\b(page|preamble|préambule|preambule)\b",
        lower_line,
    ):
        return True

    return False


def is_annex_start_line(line):
    """
    Detect annex sections that are usually tables rather than prose summaries.

    What I give this function:
    One line from the document.

    What this function gives back:
    True if the line begins an annex or annexe section. I skip these because
    annexes often contain tables and signatures that do not work well as
    extractive summary sentences.
    """

    clean_line = canonical_layout_line(line)

    if re.match(r"^(annex|annexe)\s+([a-zivxlcdm]+|\d+)\b", clean_line):
        return True

    return False


def remove_pdf_junk(text):
    """
    Remove common PDF junk from the text.

    This includes:
    - page markers and page numbers
    - URLs and emails
    - repeated UN and World Bank header/footer labels
    - document symbols like ECE/ENERGY/43
    - production codes like GE.03-31884
    - table of contents dotted lines
    - weird one-letter layout leftovers like E, C, N

    So here basically this function is the first cleaning gate. If I leave PDF
    furniture in the text, the algorithms may treat headers and page labels as
    important policy content, which would hurt TextRank and the submodular
    sentence scoring.

    Why this matters differently for the three algorithms:
    - TextRank could give high scores to repeated headers because repetition can
      create artificial similarity edges.
    - Greedy submodular could waste summary budget on repeated boilerplate if it
      looks like common content.
    - Lazy greedy would still be faster, but it would be speeding up the wrong
      objective if the candidate content is polluted.

    So this function protects the experiment from ranking document formatting
    instead of policy content.

    What I give this function:
    Raw text extracted from a PDF or read from a TXT file.

    What this function gives back:
    A cleaner document string with obvious PDF furniture removed. This is still
    readable text, not final tokens, because I still need to split it into real
    sentence candidates after this.
    """

    text = text.replace("\x0c", " ")
    text = normalize_pdf_extraction_symbols(text)

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w.-]+@[\w.-]+\.\w+\b", " ", text)
    text = re.sub(r"\b\S+\.(org|int|com|net|pdf)\S*\b", " ", text, flags=re.IGNORECASE)

    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]

    # I count simplified versions of lines so headers with different page
    # numbers can still be recognized as the same repeated layout line.
    line_counts = Counter(
        canonical_layout_line(line)
        for line in raw_lines
        if canonical_layout_line(line)
    )

    cleaned_lines = []
    in_toc_block = False
    in_annex_block = False

    for line in raw_lines:
        line = line.strip()

        if not line:
            continue

        if is_toc_start_line(line) or has_toc_dotted_leader(line):
            in_toc_block = True
            continue

        if in_toc_block:
            if is_document_body_start(line):
                in_toc_block = False

                if canonical_layout_line(line) in {"preamble", "préambule", "preambule"}:
                    continue
            else:
                continue

        if in_annex_block:
            continue

        if is_annex_start_line(line):
            in_annex_block = True
            continue

        if is_toc_like_line(line):
            continue

        if is_repeated_layout_line(line, line_counts):
            continue

        line = strip_inline_layout_fragments(line)
        line = strip_inline_page_markers(line)

        line = re.sub(r"\.{4,}\s*\d*$", " ", line).strip()

        if not line:
            continue

        lower_line = line.lower()
        upper_line = line.upper()

        if re.fullmatch(r"\[\[page\s+\d+\]\]", lower_line):
            continue

        if lower_line == "public disclosure authorized":
            continue

        if re.fullmatch(r"page\s+\d+(\s+of\s+\d+)?", lower_line):
            continue

        if re.fullmatch(r"\d+\s*/\s*\d+", line):
            continue

        if upper_line in {
            "UNITED",
            "NATIONS",
            "UNIES",
            "UNITED NATIONS",
            "NATIONS UNIES",
            "GENERAL",
            "DISTR.",
            "DIST R.",
            "SECURITY COUNCIL",
            "CONSEIL DE SÉCURITÉ",
            "CONSEIL DE SECURITE",
            "ECONOMIC AND SOCIAL COUNCIL",
            "CONSEIL ECONOMIQUE ET SOCIAL",
            "CONSEIL ÉCONOMIQUE ET SOCIAL",
            "GENERAL ASSEMBLY",
            "ASSEMBLÉE GÉNÉRALE",
        }:
            continue

        if re.fullmatch(r"distr\.?\s*:?.*", lower_line):
            continue

        if re.fullmatch(r"GE\.\d{2}-\d+.*", line, flags=re.IGNORECASE):
            continue

        if re.fullmatch(r"[A-Z]/[A-Z]+/\d+\s+\(\d{4}\)", line, flags=re.IGNORECASE):
            continue

        if re.fullmatch(r"\d{2}-\d+(\s+\([A-Z]\))?", line, flags=re.IGNORECASE):
            continue

        if re.fullmatch(r"\*?\d{5,}\*?", line):
            continue

        if re.fullmatch(r"\d{1,2}\s+[^\W\d_]+\s+\d{4}", lower_line, flags=re.UNICODE):
            continue

        if re.fullmatch(r"resolution\s+\d+\s+\(\d{4}\)", lower_line):
            continue

        if re.fullmatch(r"résolution\s+\d+\s+\(\d{4}\)", lower_line):
            continue

        if re.fullmatch(r"adopted by .+", lower_line):
            continue

        if re.fullmatch(r"adoptée? par .+", lower_line):
            continue

        if lower_line in {"the security council,", "le conseil de sécurité,"}:
            continue

        if re.fullmatch(r"original\s*:?\s+.+", line, flags=re.IGNORECASE):
            continue

        if re.fullmatch(r"[A-Z]+(/[A-Z0-9.()-]+)+", line):
            continue

        if re.fullmatch(r"\d+\.", line) or re.fullmatch(r"[IVXLC]+\.", line):
            continue

        if re.fullmatch(r"[A-Z]", line):
            continue

        if is_toc_like_line(line):
            continue

        letters_or_numbers = re.findall(r"[^\W_]", line, flags=re.UNICODE)

        if len(letters_or_numbers) == 0:
            continue

        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    text = re.sub(
        r"([^\W\d_])-\s*\n\s*([^\W\d_])",
        r"\1\2",
        text,
        flags=re.UNICODE,
    )

    text = strip_inline_page_markers(text)
    text = strip_inline_layout_fragments(text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_text(text):
    """
    Normalize the text without throwing away meaning.

    So here basically I am making the text consistent before tokenization. This
    means:
    - lowercase the text
    - normalize curly apostrophes and curly quotes
    - preserve French accents like é, à, ç
    - fix common PDF ligatures like ﬁ and ﬂ
    - fix broken spaced-out words like e n e r g y
    - normalize whitespace

    I do this because "Energy" and "energy" should count as the same word, and
    French words should not lose their accents.

    Why:
    Similarity and coverage are sensitive to surface forms. If "Energy",
    "energy", "énergie", and broken PDF ligatures are not normalized carefully,
    then the algorithms may think related words are different just because the
    PDF extraction was messy. I preserve accents because French accents are part
    of the word, not decoration.

    What I give this function:
    Text that has already passed through the PDF-junk cleanup step.

    What this function gives back:
    A consistent lowercase text string with normalized quotes, hyphens, ligatures,
    spacing, and accents preserved. This prepares the document for sentence
    splitting and tokenization.
    """

    text = unicodedata.normalize("NFC", text)
    text = normalize_pdf_extraction_symbols(text)

    text = text.replace("ﬁ", "fi")
    text = text.replace("ﬂ", "fl")
    text = text.replace("ﬀ", "ff")
    text = text.replace("ﬃ", "ffi")
    text = text.replace("ﬄ", "ffl")

    text = text.replace("’", "'")
    text = text.replace("‘", "'")
    text = text.replace("`", "'")
    text = text.replace("“", '"')
    text = text.replace("”", '"')

    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace("−", "-")

    text = fix_spaced_out_words(text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def fix_spaced_out_words(text):
    """
    Fix words that were broken into separated letters by PDF extraction.

    Example:
    e n e r g y -> energy

    So here basically I only join a sequence when I see at least three single
    letters separated by spaces. This avoids being too aggressive with normal
    short phrases.

    Why:
    Broken PDF text can turn one meaningful word into many tiny fake tokens.
    Those fake tokens would either get removed as junk or counted incorrectly.
    Fixing them early helps preserve the actual policy vocabulary.

    What I give this function:
    A text string that may contain words split into individual letters.

    What this function gives back:
    The same text with obvious spaced-out words joined back together.
    """

    spaced_word_pattern = r"(?<![^\W\d_])(?:[^\W\d_]\s+){2,}[^\W\d_](?![^\W\d_])"

    def join_the_letters(match):
        return re.sub(r"\s+", "", match.group(0))

    return re.sub(spaced_word_pattern, join_the_letters, text, flags=re.UNICODE)


def clean_sentence_candidate(sentence):
    """
    Clean a sentence candidate without turning it into lemma tokens.

    So here basically I do the small readability cleanup that should happen
    after sentence splitting: remove leftover layout fragments, fix spaces
    before punctuation, and trim extra dashes.

    What I give this function:
    One possible sentence from the sentence splitter.

    What this function gives back:
    A cleaner sentence candidate that can still be printed as real source text.
    """

    sentence = strip_inline_layout_fragments(sentence)
    sentence = strip_inline_page_markers(sentence)
    sentence = re.sub(r"^(the 2030 agenda for\s+)+", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"\s+goal\.$", ".", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"\.{2,}", ".", sentence)
    sentence = re.sub(r"\s+([,.;:!?])", r"\1", sentence)
    sentence = re.sub(r"\(\s+", "(", sentence)
    sentence = re.sub(r"\s+\)", ")", sentence)
    sentence = re.sub(r"\s+", " ", sentence)

    return sentence.strip(" -")


def is_bare_article_label(sentence):
    """
    Catch candidates like 'article 02 1.' that are labels, not content.

    What I give this function:
    One cleaned sentence candidate.

    What this function gives back:
    True if the candidate is only an article label. I remove these because a
    label by itself does not summarize policy meaning.
    """

    clean_sentence = canonical_layout_line(sentence)

    if re.fullmatch(r"(article|art)\s+\d+(\s+\d+)?", clean_sentence):
        return True

    if re.fullmatch(r"article\s+(premier|[ivxlcdm]+)(\s+\d+)?", clean_sentence):
        return True

    return False


def is_annex_or_table_sentence(sentence):
    """
    Detect annex/table rows that should not be ranked as normal prose.

    What I give this function:
    One cleaned sentence candidate.

    What this function gives back:
    True if the sentence looks like annex material, signature text, or table
    content. This helps keep the algorithms focused on prose rather than tables.
    """

    clean_sentence = canonical_layout_line(sentence)

    if clean_sentence.startswith(("in witness whereof", "en foi de quoi")):
        return True

    if clean_sentence.startswith(("done at ", "fait a ", "fait à ")):
        return True

    if re.match(r"^(annex|annexe)\s+([a-zivxlcdm]+|\d+)\b", clean_sentence):
        return True

    table_words = {
        "greenhouse",
        "gases",
        "sectors",
        "source",
        "categories",
        "party",
        "percentage",
        "gaz",
        "secteurs",
        "categories",
        "catégories",
        "partie",
        "pourcentage",
    }
    tokens = set(unicode_aware_regex(clean_sentence))

    if len(tokens & table_words) >= 4 and len(tokens) > 20:
        return True

    return False


def is_toc_like_sentence(sentence):
    """
    Detect leftover table-of-contents candidates after sentence splitting.

    What I give this function:
    One cleaned sentence candidate.

    What this function gives back:
    True if the candidate still looks like table-of-contents or structural
    navigation text. This is a second safety check after line-level cleanup.
    """

    clean_sentence = canonical_layout_line(sentence)

    if "contents page" in clean_sentence or "table of contents" in clean_sentence:
        return True

    if clean_sentence.startswith(("contents ", "sommaire ", "table des matieres")):
        return True

    if re.fullmatch(r"(part|chapter|section|subsection)\s+[ivxlcdm0-9a-z .-]+", clean_sentence):
        return True

    if re.fullmatch(r"(partie|chapitre|section|sous section)\s+[ivxlcdm0-9a-z .-]+", clean_sentence):
        return True

    return False


def is_good_sentence_candidate(sentence):
    """
    Final quality gate for sentence candidates used by extractive algorithms.

    So here basically I ask whether this sentence is actually useful for
    TextRank, greedy submodular, and lazy greedy. A good candidate needs enough
    words to carry meaning and should not be mostly formatting noise.

    What I give this function:
    One cleaned sentence candidate.

    What this function gives back:
    True if the sentence should be kept as an extractive summary candidate,
    otherwise False.
    """

    tokens = unicode_aware_regex(sentence)

    if len(tokens) < MIN_SENTENCE_WORDS:
        return False

    if re.search(r"[+|]", sentence):
        return False

    if is_bare_article_label(sentence):
        return False

    if is_toc_like_sentence(sentence):
        return False

    if is_annex_or_table_sentence(sentence):
        return False

    return True


def split_long_sentence(sentence, max_words=MAX_SENTENCE_WORDS):
    """
    Split giant legal candidates into smaller extractive units.

    So here basically I am handling the fact that UN and legal writing can pack
    many ideas into one enormous sentence. If I leave that as one candidate, the
    algorithms have fewer useful choices and the final summary can become hard
    to read.

    What I give this function:
    One sentence candidate and the maximum word count I want in a candidate.

    What this function gives back:
    A list of one or more shorter sentence-like chunks. The chunks are not
    perfect grammar in every case, but they are more useful units for ranking and
    coverage than one giant paragraph sentence.
    """

    tokens = unicode_aware_regex(sentence)

    if len(tokens) <= max_words:
        return [sentence]

    split_pattern = (
        r"(?<=,)\s+(?=(?:and|or|which|that|including|where|when|while|"
        r"in order|to|et|ou|qui|que|dont|notamment|lorsque|afin)\b)"
    )
    parts = re.split(split_pattern, sentence, flags=re.IGNORECASE)

    if len(parts) == 1:
        parts = [part.strip() for part in re.split(r",\s+", sentence) if part.strip()]

    chunks = []
    current_parts = []
    current_word_count = 0

    for part in parts:
        part_word_count = len(unicode_aware_regex(part))

        if current_parts and current_word_count + part_word_count > max_words:
            chunks.append(" ".join(current_parts).strip())
            current_parts = [part]
            current_word_count = part_word_count
        else:
            current_parts.append(part)
            current_word_count += part_word_count

    if current_parts:
        chunks.append(" ".join(current_parts).strip())

    final_chunks = []

    for chunk in chunks:
        chunk_tokens = unicode_aware_regex(chunk)

        if len(chunk_tokens) <= max_words:
            final_chunks.append(chunk)
            continue

        words = chunk.split()

        for start in range(0, len(words), max_words):
            final_chunks.append(" ".join(words[start : start + max_words]).strip())

    return [chunk for chunk in final_chunks if chunk]


def split_text_into_sentences(text):
    """
    Split clean text into sentences for extractive summarization.

    The algorithms in this project select sentences, not random word chunks.
    So I save a sentence-level version of each document before I remove all the
    stopwords and punctuation.

    Why I save sentences before heavy token cleanup:
    TextRank, greedy submodular, and lazy greedy are extractive summarizers.
    Their final output should be readable source sentences. If I only saved the
    preprocessed tokens, the algorithms would lose the original sentence form
    needed for an actual summary. So the clean sentence file becomes the list of
    candidate sentences, while the token/lemma file can support scoring.

    What I give this function:
    A cleaned, normalized document string.

    What this function gives back:
    A list of readable sentence candidates that can be used directly by
    TextRank, greedy submodular, and lazy greedy.
    """

    text = re.sub(r"\s+", " ", text).strip()
    text = add_policy_sentence_boundaries(text)

    if not text:
        return []

    rough_sentences = re.split(r"(?<=[.!?])\s+", text)
    clean_sentences = []

    for sentence in rough_sentences:
        sentence = clean_sentence_candidate(sentence)

        if not sentence:
            continue

        smaller_candidates = split_long_sentence(sentence)

        for candidate in smaller_candidates:
            candidate = clean_sentence_candidate(candidate)

            if not is_good_sentence_candidate(candidate):
                continue

            clean_sentences.append(candidate)

    return clean_sentences


def add_policy_sentence_boundaries(text):
    """
    Add sentence breaks that are common in UN-style policy writing.

    So here basically regular sentence splitting is not enough because UN
    resolutions often write many decision clauses in one giant sentence with
    commas and semicolons. TextRank and the submodular algorithms need usable
    sentence units, so I split before common policy clause starters.

    Why:
    If a whole UN resolution becomes one giant sentence, then the algorithms have
    almost nothing to choose from. TextRank needs many sentence nodes, and the
    greedy algorithms need multiple candidate sentences so they can trade off
    coverage and redundancy. This function makes UN-style writing behave more
    like normal sentence-level input.

    What I give this function:
    Cleaned document text before final sentence splitting.

    What this function gives back:
    Text with extra sentence boundaries inserted before common policy clause
    markers. This improves the candidate list without changing the overall
    document meaning.
    """

    policy_clause_starters = [
        "guided by",
        "recalling",
        "reiterating",
        "expressing",
        "acknowledging",
        "demands",
        "emphasizes",
        "decides",
        "condemns",
        "requests",
        "calls upon",
        "encourages",
        "welcomes",
        "guided par",
        "rappelant",
        "réaffirmant",
        "réitérant",
        "exprimant",
        "se déclarant",
        "prenant note",
        "exige",
        "souligne",
        "décide",
        "condamne",
        "demande",
        "encourage",
        "accueille",
    ]

    starter_pattern = "|".join(re.escape(starter) for starter in policy_clause_starters)

    # These regex replacements add breaks before policy clause starters so one
    # legal paragraph can become several usable extractive candidates.
    text = re.sub(
        rf",\s+(?=({starter_pattern})\b)",
        ". ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r";\s+", ". ", text)
    text = re.sub(
        r"(?i)([:.])\s+(?=(article\s+\d+|article\s+premier)\b)",
        ". ",
        text,
    )
    text = re.sub(
        r"(?i)\s+(?=(article\s+\d+)\s+(this|the|each|all|any|le|la|les|"
        r"chaque|toute|toutes|chacune|present|présent)\b)",
        ". ",
        text,
    )
    text = re.sub(r"\s+(?=\d{1,3}\.\s+[^\d])", ". ", text)
    text = re.sub(r"[:.]\s+(?=\(?[a-z]\)\s+)", ". ", text, flags=re.IGNORECASE)
    text = re.sub(r"[:.]\s+(?=\([ivxlcdm]+\)\s+)", ". ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+•\s+", ". ", text)

    return text


def unicode_aware_regex(text):
    """
    Tokenize text using a Unicode-aware regular expression.

    So here basically tokenization means cutting the text into words that the
    computer can count. I use a Unicode-aware regex because the project has both
    English and French documents.

    A simple English-only pattern like [A-Za-z]+ would damage French words:
    L'économie     -> L + conomie
    dépend         -> d + pend
    développement -> d + veloppement

    This pattern keeps accented letters and allows apostrophes or hyphens inside
    a word when they are part of the word.

    Why Unicode-aware regex:
    My corpus is not only English. If I use a basic English regex, I damage the
    French side of the experiment. That would make the bilingual comparison
    unfair because French documents would lose information before the algorithms
    even start. Unicode-aware regex keeps both languages under comparable rules.

    What I give this function:
    Any text string that needs to be split into words.

    What this function gives back:
    A list of word tokens that keeps English and French words intact.
    """

    token_pattern = r"[^\W\d_]+(?:['-][^\W\d_]+)*"
    return re.findall(token_pattern, text, flags=re.UNICODE)


def remove_junk_tokens(tokens):
    """
    Remove tokens that are still junk after tokenization.

    So here basically the tokenizer already removed most punctuation and
    numbers. This function catches the leftovers, especially one-letter PDF
    layout tokens and document-code fragments.

    Why:
    The final token list is used for counting, similarity, and possibly
    MapReduce-style steps. Junk tokens can make the word distribution look more
    important than it really is. Removing them helps the later algorithms focus
    on content words instead of extraction artifacts.

    What I give this function:
    A list of tokens from the Unicode-aware tokenizer.

    What this function gives back:
    A shorter list of tokens after removing empty tokens, one-letter leftovers,
    punctuation-only tokens, and common PDF/document-code fragments.
    """

    cleaned_tokens = []

    for token in tokens:
        token = token.strip()

        if not token:
            continue

        if len(token) == 1:
            continue

        if re.fullmatch(r"['-]+", token):
            continue

        if token in {"ge", "ece", "wp", "un", "wbg", "pdf", "doc"}:
            continue

        cleaned_tokens.append(token)

    return cleaned_tokens


ENGLISH_STOPWORDS = {
    "the",
    "and",
    "my",
    "your",
    "a",
    "but",
    "or",
    "he",
    "she",
    "it",
    "for",
    "is",
    "be",
    "on",
    "as",
    "by",
    "with",
    "that",
    "are",
    "from",
    "will",
    "this",
    "at",
    "no",
    "an",
    "under",
    "not",
    "has",
    "have",
    "which",
    "other",
    "was",
    "all",
    "these",
    "its",
    "their",
    "also",
    "been",
    "than",
    "may",
    "such",
    "would",
    "can",
    "were",
    "should",
    "if",
    "they",
    "there",
    "while",
    "do",
    "so",
    "had",
    "we",
    "being",
    "without",
    "them",
    "does",
    "then",
    "of",
    "to",
    "in",
}

FRENCH_STOPWORDS = {
    "de",
    "la",
    "et",
    "des",
    "les",
    "le",
    "à",
    "du",
    "en",
    "pour",
    "dans",
    "par",
    "a",
    "au",
    "sur",
    "une",
    "un",
    "que",
    "est",
    "qui",
    "plus",
    "sont",
    "aux",
    "ou",
    "ont",
    "ce",
    "il",
    "avec",
    "pas",
    "se",
    "ces",
    "ne",
    "été",
    "d'un",
    "être",
    "d'une",
    "leur",
    "cette",
    "entre",
    "comme",
    "mais",
    "leurs",
    "si",
    "peut",
    "ainsi",
    "autres",
    "aussi",
    "son",
    "dont",
    "moins",
    "y",
    "d'autres",
    "sera",
    "tous",
    "même",
    "seront",
    "tout",
    "sans",
    "sous",
    "chaque",
    "toutes",
    "très",
    "ils",
    "elles",
    "donc",
    "vers",
    "depuis",
    "cet",
    "après",
    "ceux",
    "avoir",
    "lorsque",
    "alors",
}


def stop_word_removal(tokens, language):
    """
    Remove common filler words after tokenization.

    So here basically stopwords are words that show up constantly but usually do
    not carry the main policy meaning by themselves. English and French have
    different stopword lists, so I choose the list from the language.

    Why:
    For summarization, I want the algorithms to compare sentences by meaningful
    policy content, not by words like "the", "and", "de", "la", and "pour".
    Stopword removal helps similarity and coverage calculations focus on words
    that describe the actual topic. I keep English and French lists separate
    because common filler words are different across languages.

    What I give this function:
    A token list and the language label for that document.

    What this function gives back:
    A filtered token list with common English or French stopwords removed.
    """

    language = language.lower()

    if language in {"en", "english"}:
        stopwords = ENGLISH_STOPWORDS
    elif language in {"fr", "french"}:
        stopwords = FRENCH_STOPWORDS
    else:
        raise ValueError("language must be 'en', 'english', 'fr', or 'french'")

    filtered_tokens = []

    for token in tokens:
        if token.lower() in stopwords:
            continue

        filtered_tokens.append(token)

    return filtered_tokens


def load_spacy_model(language):
    """
    Load the correct spaCy model once and reuse it.

    So here basically I do not want to reload spaCy for every single document
    because that would waste runtime. The first time a language is needed, the
    model is loaded and saved in SPACY_MODELS.

    Why:
    This project is partly about runtime and memory as document size increases.
    Preprocessing should not add unnecessary repeated model-loading cost. Loading
    each spaCy model once keeps this file more efficient, especially when I run
    all short, medium, long, and very long documents.

    What I give this function:
    The document language.

    What this function gives back:
    The loaded spaCy model for that language. If the model is already loaded, I
    return the cached version instead of loading it again.
    """

    language = language.lower()

    if language in {"en", "english"}:
        model_name = "en_core_web_sm"
    elif language in {"fr", "french"}:
        model_name = "fr_core_news_sm"
    else:
        raise ValueError("language must be 'en', 'english', 'fr', or 'french'")

    if model_name in SPACY_MODELS:
        return SPACY_MODELS[model_name]

    try:
        import spacy
    except ImportError as error:
        raise ImportError(
            "spaCy is not installed yet. Install it with: "
            "python3 -m pip install spacy"
        ) from error

    try:
        nlp = spacy.load(model_name, disable=["parser", "ner"])
    except OSError as error:
        raise OSError(
            f"spaCy model '{model_name}' is not installed yet. Install it with: "
            f"python3 -m spacy download {model_name}"
        ) from error

    SPACY_MODELS[model_name] = nlp

    return nlp


def spacy_lemmatization(tokens, language):
    """
    Lemmatize tokens using spaCy.

    So here basically lemmatization means reducing a word to its dictionary
    version. This is important for policy documents because the same idea can
    appear in different grammatical forms.

    Example:
    invest, invests, invested, investing, investments

    spaCy helps group those forms so the later summarization algorithms compare
    content more fairly.

    Why spaCy:
    My data is policy documentation, and policy documentation repeats the same
    ideas in different grammatical forms. For example, a document might say
    "invest", "invests", "invested", "investing", and "investments". If I leave
    all of those as unrelated strings, then sentence similarity and coverage can
    become weaker than they should be. spaCy gives me language-aware
    lemmatization, so English and French are processed with grammar rules made
    for each language instead of one generic shortcut.

    Why this matters for the algorithms:
    - TextRank uses sentence similarity, so better word normalization can create
      better edges between related sentences.
    - Greedy submodular rewards coverage and penalizes redundancy, so related
      forms of a word should point to the same concept.
    - Lazy greedy uses the same objective as greedy, so it benefits from the same
      cleaner representation while reducing repeated gain calculations later.

    What I give this function:
    A cleaned token list and the document language.

    What this function gives back:
    A list of lemmas, meaning dictionary-like word forms. This makes later word
    counts and similarity checks less sensitive to grammar variations.
    """

    if not tokens:
        return []

    try:
        from spacy.tokens import Doc
    except ImportError as error:
        raise ImportError(
            "spaCy is not installed yet. Install it with: "
            "python3 -m pip install spacy"
        ) from error

    nlp = load_spacy_model(language)
    doc = Doc(nlp.vocab, words=tokens)
    doc = nlp(doc)

    lemmas = []

    for token in doc:
        lemma = token.lemma_.strip().lower()

        if not lemma:
            lemma = token.text.lower()

        lemmas.append(lemma)

    return lemmas


def clean_lemmas_after_spacy(lemmas, language):
    """
    Clean the lemma list one last time after spaCy.

    So here basically spaCy is very helpful, but I still want to make sure the
    final output has the same rules as the token output: no punctuation, no
    numbers, no junk tokens, and no stopwords.

    Why:
    Lemmatization can sometimes create forms that still need normal cleanup. I
    run the final checks so the preprocessed output stays consistent and easy to
    use in later counting, similarity, and MapReduce-style steps.

    What I give this function:
    The raw lemma list from spaCy and the document language.

    What this function gives back:
    A final cleaned lemma list after normalization, token cleanup, and stopword
    removal.
    """

    cleaned_lemmas = []

    for lemma in lemmas:
        lemma = normalize_text(lemma)
        lemma_tokens = unicode_aware_regex(lemma)

        for lemma_token in lemma_tokens:
            cleaned_lemmas.append(lemma_token)

    cleaned_lemmas = remove_junk_tokens(cleaned_lemmas)
    cleaned_lemmas = stop_word_removal(cleaned_lemmas, language)

    return cleaned_lemmas


def count_after_lemmatization(lemmas, top_n=20):
    """
    Count the final tokens after lemmatization.

    So here basically this is the inspection step. If the most common words are
    still page labels or document codes, then I know my preprocessing is not
    clean enough yet.

    Why:
    I do not want preprocessing to be a black box. These counts help me inspect
    whether the final tokens look like policy concepts or leftover formatting
    junk. They also give me useful numbers for the report, especially when I
    compare short, medium, long, and very long documents.

    What I give this function:
    The final lemma list and how many top words I want to inspect.

    What this function gives back:
    A dictionary with total token count, unique token count, most common lemmas,
    and the full Counter object for deeper inspection.
    """

    word_counts = Counter(lemmas)

    return {
        "total_tokens": len(lemmas),
        "unique_tokens": len(word_counts),
        "most_common": word_counts.most_common(top_n),
        "word_counts": word_counts,
    }


def build_preprocessing_quality_checks(clean_text, sentences):
    """
    Build QA numbers so I can verify that junk is really disappearing.

    So here basically I am giving myself a quick warning system. If the cleaned
    sentence files still contain plus signs, page markers, annex lines, or very
    long candidates, I can see the problem in the report instead of discovering
    it only after a bad summary.

    What I give this function:
    The cleaned document text and the final sentence candidate list.

    What this function gives back:
    A dictionary of quality checks that gets saved into the preprocessing
    report JSON.
    """

    sentence_word_counts = [
        len(unicode_aware_regex(sentence))
        for sentence in sentences
    ]

    if sentence_word_counts:
        average_sentence_words = sum(sentence_word_counts) / len(sentence_word_counts)
        max_sentence_words = max(sentence_word_counts)
    else:
        average_sentence_words = 0
        max_sentence_words = 0

    sentence_text = "\n".join(sentences)

    return {
        "plus_symbol_artifacts": clean_text.count("+") + sentence_text.count("+"),
        "bang_symbol_artifacts": len(re.findall(r"\w!\w|!{2,}", clean_text + sentence_text)),
        "pipe_header_sentences": sum(1 for sentence in sentences if "|" in sentence),
        "table_of_contents_like_sentences": sum(
            1 for sentence in sentences if is_toc_like_sentence(sentence)
        ),
        "page_marker_sentences": sum(
            1
            for sentence in sentences
            if re.search(r"\bpage\s+\d+\b|-\s*\d{1,4}\s*-", sentence, re.IGNORECASE)
        ),
        "annex_or_table_like_sentences": sum(
            1 for sentence in sentences if is_annex_or_table_sentence(sentence)
        ),
        "too_long_sentences_over_limit": sum(
            1 for count in sentence_word_counts if count > MAX_SENTENCE_WORDS
        ),
        "average_sentence_words": round(average_sentence_words, 2),
        "max_sentence_words": max_sentence_words,
    }


def save_preprocessing_outputs(paths, raw_text, clean_text, sentences, tokens, lemmas, counts):
    """
    Save every useful preprocessing output.

    So here basically I save more than one file because the later algorithms
    need different views of the same document:
    - converted text lets me inspect the raw PDF extraction
    - clean text is the cleaned document
    - clean sentences are useful for extractive summarization
    - lemma output is useful for counting and MapReduce-style steps
    - report JSON gives me quick inspection numbers

    Why the output is organized this way:
    I do not want to mix every stage into one file because each stage answers a
    different project need.

    Data/Converted_Text is for checking whether PyMuPDF extracted the PDF
    correctly.

    Data/Clean_Text is for reading the cleaned document as normal text.

    Data/Clean_Sentences is for the extractive algorithms because TextRank,
    greedy submodular, and lazy greedy select sentence candidates.

    Data/Preprocessed is for the word-level representation after tokenization,
    stopword removal, and lemmatization. This version is better for word counts,
    similarity features, coverage features, redundancy checks, and later
    MapReduce-style work.

    Data/Preprocessing_Reports is for inspection. The report tells me how many
    characters, sentences, tokens, and unique lemmas survived preprocessing.
    That helps me explain the data preparation in the final report.

    What I give this function:
    The path dictionary and every major output from preprocessing one document.

    What this function gives back:
    Nothing. Its job is to write the clean text, clean sentences, lemma file,
    and report JSON to the correct folders.
    """

    paths["clean_text_path"].write_text(clean_text, encoding="utf-8")
    paths["clean_sentence_path"].write_text("\n".join(sentences), encoding="utf-8")
    paths["preprocessed_path"].write_text("\n".join(lemmas), encoding="utf-8")

    quality_checks = build_preprocessing_quality_checks(clean_text, sentences)

    report = {
        "input_file": str(paths["input_path"]),
        "source": paths["source"],
        "language": paths["language"],
        "document_size_group": paths["document_size"],
        "converted_text_file": str(paths["converted_text_path"]),
        "clean_text_file": str(paths["clean_text_path"]),
        "clean_sentence_file": str(paths["clean_sentence_path"]),
        "preprocessed_lemma_file": str(paths["preprocessed_path"]),
        "raw_character_count": len(raw_text),
        "clean_character_count": len(clean_text),
        "sentence_count": len(sentences),
        "tokens_after_cleaning": len(tokens),
        "tokens_after_lemmatization": counts["total_tokens"],
        "unique_lemmas": counts["unique_tokens"],
        "sentence_quality_checks": quality_checks,
        "most_common_lemmas": [
            [word, amount] for word, amount in counts["most_common"]
        ],
    }

    paths["report_path"].write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def preprocess_one_document(paths):
    """
    Run the full preprocessing pipeline for one document.

    So here basically this function is the mini boss for one file. It calls the
    stages in the same order I described in the project notes.

    Why the order matters:
    I convert first because PDFs are not directly useful for the algorithms.
    Then I remove PDF junk before normalization so repeated headers do not
    survive into the clean text. Then I save sentence units before heavy token
    cleanup because extractive summarization needs readable sentences. After
    that I tokenize, remove stopwords, lemmatize, and count so I have a clean
    word-level representation for scoring and inspection.

    What I give this function:
    The path dictionary for one document.

    What this function gives back:
    A compact result dictionary with the important output paths and token counts.
    This lets the boss function report what happened without rereading every
    output file.
    """

    print(f"Reading the raw document: {paths['input_path'].name}")
    raw_text = read_document_as_text(paths)

    print("Step 1: removing PDF junk...")
    clean_text = remove_pdf_junk(raw_text)

    print("Step 2: normalizing text...")
    clean_text = normalize_text(clean_text)

    print("Step 3: saving clean sentence units for summarization...")
    sentences = split_text_into_sentences(clean_text)

    print("Step 4: tokenizing with Unicode-aware regex...")
    tokens = unicode_aware_regex(clean_text)

    print("Step 5: removing punctuation, numbers, and junk tokens...")
    tokens = remove_junk_tokens(tokens)

    print("Step 6: removing stopwords...")
    tokens = stop_word_removal(tokens, paths["language"])

    print("Step 7: lemmatizing with spaCy...")
    lemmas = spacy_lemmatization(tokens, paths["language"])

    print("Step 8: cleaning lemmas after spaCy...")
    lemmas = clean_lemmas_after_spacy(lemmas, paths["language"])

    print("Step 9: counting final lemmas...")
    counts = count_after_lemmatization(lemmas)

    save_preprocessing_outputs(
        paths=paths,
        raw_text=raw_text,
        clean_text=clean_text,
        sentences=sentences,
        tokens=tokens,
        lemmas=lemmas,
        counts=counts,
    )

    return {
        "input_path": paths["input_path"],
        "clean_sentence_path": paths["clean_sentence_path"],
        "preprocessed_path": paths["preprocessed_path"],
        "report_path": paths["report_path"],
        "counts": counts,
    }


def the_boss():
    """
    Run the full preprocessing pipeline from start to finish.

    So here basically this is the boss function because it is in charge of
    calling all the smaller functions in the right order.

    Why I wrote it this way:
    Each helper function has one intuitive job, so a beginner can follow the
    pipeline sequentially. This also makes the final report easier to explain:
    I can point to each stage and say exactly why it exists for the bilingual
    corpus and the three summarization algorithms.

    The order is:
    1. find all documents
    2. convert PDFs to text
    3. remove PDF junk
    4. normalize text
    5. split into clean sentences for extractive summarization
    6. tokenize with Unicode-aware regex
    7. remove junk tokens and stopwords
    8. lemmatize with spaCy
    9. count final lemmas
    10. save the output files and inspection report

    What I give this function:
    Nothing directly. It uses the project folder constants and processes every
    document it can find.

    What this function gives back:
    A list of preprocessing result dictionaries, one for each document that
    finished successfully.
    """

    all_paths = path_handler()
    results = []

    print(f"\nI found {len(all_paths)} document(s) to preprocess.\n")

    for index, paths in enumerate(all_paths, start=1):
        print(f"[{index}/{len(all_paths)}] Now processing: {paths['input_path'].name}")

        try:
            result = preprocess_one_document(paths)
            results.append(result)

            counts = result["counts"]

            print(f"Saved clean sentences to: {result['clean_sentence_path']}")
            print(f"Saved final lemmas to: {result['preprocessed_path']}")
            print(f"Saved inspection report to: {result['report_path']}")
            print(f"Total final tokens: {counts['total_tokens']}")
            print(f"Unique final tokens: {counts['unique_tokens']}")
            print(f"Most common final tokens: {counts['most_common']}\n")

        except Exception as error:
            print(f"Skipped {paths['input_path'].name} because of this error: {error}\n")

    print(f"Finished preprocessing {len(results)} document(s).")

    return results


if __name__ == "__main__":
    the_boss()
