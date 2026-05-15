"""
TextRank baseline for Phase 1 of my CUS 715 text summarization project.

TextRank is a graph-based text ranking model. In this project, each sentence is
a vertex, which basically means each sentence becomes one node in a graph. If
two sentences talk about similar ideas, there is a weighted edge between them.
The stronger the similarity, the stronger the edge.

The basic idea is "voting". When one sentence has thematic overlap with another
sentence, it casts a kind of vote for that sentence. A sentence becomes important
when many other important sentences are connected to it. This is why TextRank is
similar to PageRank, except instead of ranking web pages, I am ranking policy
sentences.

For this project, the full comparison will eventually be:
1. TextRank
2. greedy submodular summarization
3. lazy greedy summarization

But this file is only Phase 1. I am only building a clean TextRank baseline
right now. The reason I want this baseline first is that it gives me a simple
graph-based reference point before I compare it with the optimization-based
greedy and lazy greedy algorithms.

The exact TextRank flow in this file is:

cleaned sentences
-> TF-IDF sentence vectors
-> cosine similarity matrix
-> weighted sentence graph
-> PageRank/TextRank sentence scores
-> top-k extractive summary
_____________________________________________________________________________________
Grosso modo pseudocode:
Input:
    S = cleaned sentence candidates from Data/Clean_Sentences
    top_k = number of sentences I want in the summary

1. Let each sentence in S become one graph vertex.
2. Create a graph G = (V, E), where:
   - V is the set of sentence vertices.
   - E is the set of edges between sentences that are similar.
3. Normalize each sentence only for scoring, so PDF junk and boilerplate do not
   control the similarity numbers.
4. Convert the sentences into TF-IDF vectors.
5. Compare every sentence pair with cosine similarity.
6. If two sentences have similarity greater than 0, add an edge between their
   vertices and store the similarity as the edge weight.
7. Run PageRank on G.
8. Sort sentences from highest TextRank score to lowest TextRank score.
9. Choose the top_k highest-ranked sentences.
10. Print the final summary in original document order so it reads naturally.

Plain English version:
TextRank asks, "Which sentences are supported by other important sentences?"
The graph lets sentences vote for each other. If many important sentences point
toward the same idea, that sentence receives a higher score.

Runtime and computation cost:
Let:
    n = number of sentence candidates, which is also |V|
    d = number of TF-IDF vocabulary features
    w = total number of word tokens across the document
    e = number of nonzero similarity edges in E
    p = number of PageRank iterations

Cost trace:
1. Loading sentences costs about O(n).
2. Building TF-IDF costs about O(w), because I scan the document words.
3. Building the full similarity matrix is the expensive part. In simple terms,
   I compare sentence pairs, so the cost grows like O(n^2 * d).
4. Building the graph checks the matrix, so it costs O(n^2).
5. PageRank costs about O(p * (n + e)), because each iteration passes scores
   across the graph edges.
6. Sorting the sentence scores costs O(n log n).

Overall:
The dominant cost is usually the sentence-pair similarity matrix, so TextRank
is roughly quadratic in the number of sentences. Grosso modo, if the number of
sentences doubles, the pairwise matrix can become about four times larger.

Memory:
The TF-IDF matrix stores the sentence-word representation. The similarity matrix
stores n x n sentence similarities, so memory is O(n^2). The graph stores O(n+e)
nodes and edges. For long documents, the n x n matrix is the main memory issue.

Best case:
If n is 0 or 1, there is no real graph to rank. The code returns immediately or
nearly immediately, so runtime and memory are tiny.

Worst case:
If the document is very long and many sentences are similar to many other
sentences, the graph can become dense. Then e is close to n(n-1)/2, PageRank has
many edges to update, and the n x n similarity matrix becomes expensive in both
runtime and memory.

Input type analysis:
- Size difference:
  Short documents have small n, so TextRank is usually fast. Medium documents
  are still manageable. Long and very long documents create the real scaling
  test because n^2 grows quickly.
- Language difference:
  English and French use the same algorithm and the same big-O complexity. The
  language can still change real runtime because French accents, apostrophes,
  vocabulary size, and sentence splitting can change d, n, and e. So language
  does not change the formula, but it can change the actual numbers in the run.
______________________________________________________________________________________________
Why this design matches the nature of my documents:
My corpus is English and French UN/public policy documentation. These documents
are source-grounded, formal, and often repetitive. That makes extractive
summarization a good first approach because the final summary keeps real
sentences from the original document instead of generating new wording.

My preprocessing pipeline already removes PDF junk and creates cleaned sentence
candidates. So this file does not try to redo all the PDF cleanup. Instead, it
reads the actual files under:

Data/Clean_Sentences/English/
Data/Clean_Sentences/French/

The output is organized by language and document size because my final report
needs to compare short, medium, long, and very long documents in both English
and French.

Important note:
The project file lives at Algorithms/TextRank/textrank.py, so from this current
repo layout I run it with:

python3 Algorithms/TextRank/textrank.py




ompact language and size overview:
  Language  Size          Docs   Sentences    Runtime(s)    Max Memory   Avg Density     Avg Sim
  ----------------------------------------------------------------------------------------------
  English   Short            2          21      0.009411     212.61 KB      0.987179    0.168962
  English   Medium           2         143      0.030357       2.59 MB      0.940294    0.128393
  English   Long             2         253      0.049602      10.60 MB      0.977411    0.115094
  English   Very Long        2       1,032      0.599487     105.65 MB      0.958453    0.075006
  French    Short            2          21      0.005262      70.71 KB      0.982143    0.146084
  French    Medium           2         165      0.023564       2.77 MB      0.935772    0.108326
  French    Long             2         380      0.101973      11.67 MB      0.977220    0.093323
  French    Very Long        2       1,821      2.254062     483.80 MB      0.937323    0.064629
These TextRank results show that graph-based summarization becomes significantly more expensive as document 
size increases. The main bottleneck is the dense sentence similarity graph: each sentence is compared with every 
other sentence, creating an n x n matrix. The very long French group produced the largest number of sentence 
candidates, so it had the highest runtime and memory usage. Graph density remained high across all groups, 
meaning the policy documents create highly connected sentence graphs. However, average similarity decreased 
for longer documents, suggesting that long policy documents cover more diverse topics even though their formal 
vocabulary still creates many weak connections. 
"""

import re
import time
import tracemalloc
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_SENTENCE_FOLDER = PROJECT_ROOT / "Data" / "Clean_Sentences"

LANGUAGE_ORDER = ["English", "French"]
SIZE_ORDER = ["short", "medium", "long", "very_long"]
SIZE_LABELS = {
    "short": "Short",
    "medium": "Medium",
    "long": "Long",
    "very_long": "Very Long",
}

DEFAULT_TOP_K = 3
MAX_SENTENCES_TO_DISPLAY = 10
MAX_MATRIX_PREVIEW_SIZE = 8
MAX_SCORES_TO_DISPLAY = 10
MAX_SUMMARY_SENTENCE_LENGTH = 400
UNICODE_TOKEN_PATTERN = r"(?u)\b[^\W\d_]+(?:['-][^\W\d_]+)*\b"

DOMAIN_BOILERPLATE_PHRASES = [
    "conference of the parties serving as the meeting of the parties",
    "conference of the parties",
    "serving as the meeting of the parties",
    "in accordance with",
    "pursuant to",
    "under this protocol",
    "under this agreement",
    "la conférence des parties agissant comme réunion des parties",
    "conférence des parties",
    "agissant comme réunion des parties",
    "conformément à",
    "en application de",
    "au titre du présent protocole",
    "au titre du présent accord",
]


def split_sentences(text):
    """
    Split a small piece of text into readable sentence candidates.

    So here basically I am creating the sentence list that TextRank will rank.
    In my real project, these sentences should usually come from the preprocessing
    pipeline because that pipeline already handles PDF cleanup for UN documents.

    Why:
    TextRank does not rank random words. It ranks sentences. Each sentence later
    becomes one graph node.

    What I give this function:
    A plain text string, usually for a small demo or fallback case.

    What this function gives back:
    A list of readable sentence candidates. In the full project, I usually use
    the preprocessing pipeline instead, but this function keeps TextRank usable
    even when I want to test it on a small text sample.
    """

    if text is None or not text.strip():
        return []

    text = re.sub(r"\s+", " ", text).strip()
    possible_sentences = re.split(r"(?<=[.!?])\s+", text)
    clean_sentences = []

    for sentence in possible_sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        has_at_least_one_letter = re.search(r"[^\W\d_]", sentence, flags=re.UNICODE)

        if not has_at_least_one_letter:
            continue

        clean_sentences.append(sentence)

    return clean_sentences


def normalize_sentence_for_scoring(sentence):
    """
    Make a scoring-only version of a sentence while keeping display text intact.

    So here basically I remove leftover formatting noise before TF-IDF scoring,
    but I do not change the sentence that will be printed in the final summary.

    What I give this function:
    One readable sentence from the cleaned sentence file.

    What this function gives back:
    A simplified version of that sentence for similarity scoring. This helps
    TextRank compare meaning instead of accidentally comparing page markers,
    headers, or repeated UN boilerplate.
    """

    sentence = sentence.lower()
    sentence = sentence.replace("+", " ")
    sentence = sentence.replace("!", " ")
    sentence = re.sub(r"\|\s*[^|]{3,160}\s*\|", " ", sentence)
    sentence = re.sub(r"\s*-\s*\d{1,4}\s*-\s*", " ", sentence)
    sentence = re.sub(r"\bpage\s+\d+(\s+of\s+\d+)?\b", " ", sentence)

    for phrase in DOMAIN_BOILERPLATE_PHRASES:
        sentence = sentence.replace(phrase, " ")

    sentence = re.sub(r"\s+", " ", sentence)

    return sentence.strip()


def build_similarity_matrix(sentences):
    """
    Build a sentence-to-sentence similarity matrix using TF-IDF and cosine similarity.

    So here basically each sentence is converted into a TF-IDF vector. TF-IDF is
    useful for this baseline because it gives higher value to words that help
    distinguish a sentence and lower value to words that appear everywhere.

    Why this matters for TextRank:
    TextRank needs edge weights. The cosine similarity score becomes the edge
    weight between two sentence nodes. If two policy sentences share important
    climate, flood, or resilience vocabulary, their edge should be stronger.

    Why the tokenizer is Unicode-aware:
    My corpus is English and French. A basic English-only tokenizer can damage
    accented French words. This token pattern keeps words like "climatique",
    "côtières", "énergies", and "communautés" intact.

    What I give this function:
    A list of cleaned sentence candidates.

    What this function gives back:
    A square matrix where each cell [i, j] is the similarity between sentence i
    and sentence j. This matrix becomes the weighted edge evidence for the
    TextRank graph.
    """

    sentence_count = len(sentences)

    if sentence_count == 0:
        return np.zeros((0, 0))

    if sentence_count == 1:
        return np.zeros((1, 1))

    scoring_sentences = [
        normalize_sentence_for_scoring(sentence)
        for sentence in sentences
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents=None,
        token_pattern=UNICODE_TOKEN_PATTERN,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(scoring_sentences)
    except ValueError:
        # This can happen if every sentence is empty after tokenization.
        # Instead of crashing, I return a zero matrix and let TextRank handle it.
        return np.zeros((sentence_count, sentence_count))

    similarity_matrix = cosine_similarity(tfidf_matrix)

    # A sentence is always perfectly similar to itself, but self-votes are not
    # useful for TextRank. So I remove the diagonal.
    np.fill_diagonal(similarity_matrix, 0.0)

    return similarity_matrix


def compute_graph_metrics(similarity_matrix):
    """
    Compute simple graph inspection metrics from the similarity matrix.

    So here basically I want to understand what kind of graph TextRank is seeing.
    If the graph is too dense, almost every sentence is connected to every other
    sentence. If it is too sparse, many sentences are isolated.

    Why:
    This matters for my final project because graph structure affects runtime,
    memory, and summary quality. TextRank depends heavily on the sentence graph,
    so these metrics help me inspect the baseline before comparing it later with
    greedy submodular and lazy greedy.

    What I give this function:
    The similarity matrix produced from the sentence list.

    What this function gives back:
    A dictionary with sentence count, possible edges, nonzero edges, density,
    and average nonzero similarity. These numbers help me explain why a long
    document may be slower or more memory-heavy.
    """

    sentence_count = similarity_matrix.shape[0]

    if sentence_count < 2:
        return {
            "sentence_count": sentence_count,
            "possible_edges": 0,
            "nonzero_edges": 0,
            "graph_density": 0.0,
            "average_nonzero_similarity": 0.0,
        }

    upper_triangle = np.triu(similarity_matrix, k=1)
    nonzero_similarities = upper_triangle[upper_triangle > 0]

    possible_edges = sentence_count * (sentence_count - 1) // 2
    nonzero_edges = len(nonzero_similarities)

    if possible_edges == 0:
        graph_density = 0.0
    else:
        graph_density = nonzero_edges / possible_edges

    if nonzero_edges == 0:
        average_nonzero_similarity = 0.0
    else:
        average_nonzero_similarity = float(np.mean(nonzero_similarities))

    return {
        "sentence_count": sentence_count,
        "possible_edges": possible_edges,
        "nonzero_edges": nonzero_edges,
        "graph_density": graph_density,
        "average_nonzero_similarity": average_nonzero_similarity,
    }


def build_weighted_sentence_graph(similarity_matrix):
    """
    Convert the similarity matrix into a weighted NetworkX graph.

    So here basically every sentence ID becomes a graph node. Then every
    nonzero similarity score becomes a weighted edge between two sentence nodes.

    Why I build it manually:
    My real documents include long and very long policy files. A manual graph
    build lets me add only nonzero weighted edges, which keeps the graph more
    understandable and avoids adding useless zero-similarity edges.

    What I give this function:
    The sentence similarity matrix.

    What this function gives back:
    A NetworkX graph where sentence IDs are nodes and nonzero similarities are
    weighted edges. This is the actual graph that PageRank/TextRank reads.
    """

    sentence_count = similarity_matrix.shape[0]
    sentence_graph = nx.Graph()

    for sentence_id in range(sentence_count):
        sentence_graph.add_node(sentence_id)

    for first_id in range(sentence_count):
        for second_id in range(first_id + 1, sentence_count):
            similarity = similarity_matrix[first_id, second_id]

            if similarity > 0:
                sentence_graph.add_edge(
                    first_id,
                    second_id,
                    weight=float(similarity),
                )

    return sentence_graph


def run_textrank(sentences, top_k=3):
    """
    Run TextRank on a list of sentence candidates.

    So here basically this is the main algorithm function:
    1. build the similarity matrix
    2. turn that matrix into a weighted graph
    3. run PageRank on the graph
    4. select the top-k ranked sentences
    5. return the selected sentences as an extractive summary

    Why:
    This matches the Phase 1 goal exactly:
    sentences -> TF-IDF vectors -> cosine similarity matrix -> graph ->
    PageRank scores -> extractive summary.

    What I give this function:
    A list of sentence candidates and the number of summary sentences I want.

    What this function gives back:
    A result dictionary containing the similarity matrix, TextRank scores,
    selected sentence IDs, readable summary sentences, and graph metrics. This
    is the main TextRank output I compare against greedy and lazy greedy.
    """

    sentence_count = len(sentences)
    similarity_matrix = build_similarity_matrix(sentences)
    graph_metrics = compute_graph_metrics(similarity_matrix)

    if sentence_count == 0:
        return {
            "similarity_matrix": similarity_matrix,
            "textrank_scores": {},
            "selected_sentence_ids": [],
            "summary_sentence_ids": [],
            "summary_sentences": [],
            "graph_metrics": graph_metrics,
        }

    if sentence_count == 1:
        return {
            "similarity_matrix": similarity_matrix,
            "textrank_scores": {0: 1.0},
            "selected_sentence_ids": [0],
            "summary_sentence_ids": [0],
            "summary_sentences": [sentences[0]],
            "graph_metrics": graph_metrics,
        }

    sentence_graph = build_weighted_sentence_graph(similarity_matrix)

    try:
        textrank_scores = nx.pagerank(
            sentence_graph,
            alpha=0.85,
            weight="weight",
            max_iter=100,
            tol=1e-6,
        )
    except nx.PowerIterationFailedConvergence:
        # If PageRank ever fails to converge, I still want the experiment to
        # finish. A uniform fallback means every sentence is treated as equally
        # important instead of losing the whole document run.
        textrank_scores = {}

        for sentence_id in range(sentence_count):
            textrank_scores[sentence_id] = 1.0 / sentence_count

    ranked_sentence_ids = sorted(
        textrank_scores,
        key=lambda sentence_id: (-textrank_scores[sentence_id], sentence_id),
    )

    selected_sentence_ids = ranked_sentence_ids[: min(top_k, sentence_count)]

    # I select by rank, but I print the final summary in original document order
    # because extractive summaries are usually easier to read that way.
    summary_sentence_ids = sorted(selected_sentence_ids)
    summary_sentences = []

    for sentence_id in summary_sentence_ids:
        summary_sentences.append(sentences[sentence_id])

    return {
        "similarity_matrix": similarity_matrix,
        "textrank_scores": textrank_scores,
        "selected_sentence_ids": selected_sentence_ids,
        "summary_sentence_ids": summary_sentence_ids,
        "summary_sentences": summary_sentences,
        "graph_metrics": graph_metrics,
    }


def display_sentence_id(sentence_id):
    """
    Convert Python's zero-based sentence ID into a friendlier display ID.

    Python starts counting at 0, but when I inspect terminal output, sentence 1,
    sentence 2, sentence 3 is easier to read.

    What I give this function:
    A Python sentence index.

    What this function gives back:
    A human-facing sentence number. This only changes how the ID is displayed;
    it does not change the actual algorithm indexing.
    """

    return sentence_id + 1


def guess_document_size_from_name(file_name):
    """
    Guess the project size group from the cleaned sentence file name.

    So here basically I use the same short, medium, long, and very long labels
    from my project document. This matters because the whole experiment is about
    how the algorithms scale as the number of sentences grows.

    What I give this function:
    A cleaned sentence file name.

    What this function gives back:
    The size group label that lets me organize the experiment results by short,
    medium, long, and very long documents.
    """

    file_name = file_name.lower()

    if "verylong" in file_name or "very_long" in file_name:
        return "very_long"

    if "medium" in file_name:
        return "medium"

    if "long" in file_name:
        return "long"

    if "short" in file_name:
        return "short"

    return "unknown"


def find_actual_sentence_files():
    """
    Find all cleaned sentence files produced by my preprocessing pipeline.

    So here basically TextRank is now using my actual data instead of toy text.
    I read from Data/Clean_Sentences because those files preserve readable
    sentence candidates, which is exactly what an extractive summarizer needs.

    What I give this function:
    Nothing directly. It reads from the project folder constants.

    What this function gives back:
    A nested dictionary grouped by language and document size, so the experiment
    runs in the same organized structure as the final report.
    """

    grouped_files = {}

    for language in LANGUAGE_ORDER:
        grouped_files[language] = {}

        for size_group in SIZE_ORDER:
            grouped_files[language][size_group] = []

        language_folder = CLEAN_SENTENCE_FOLDER / language

        if not language_folder.exists():
            continue

        for sentence_file in sorted(language_folder.glob("*_sentences.txt")):
            size_group = guess_document_size_from_name(sentence_file.name)

            if size_group not in grouped_files[language]:
                grouped_files[language][size_group] = []

            grouped_files[language][size_group].append(sentence_file)

    return grouped_files


def load_sentences_from_file(sentence_file):
    """
    Load cleaned sentence candidates from one preprocessing output file.

    So here basically each line is one candidate sentence. I keep the original
    readable sentence text because TextRank should output real sentences from
    the document, not only token lists.

    What I give this function:
    One *_sentences.txt path from Data/Clean_Sentences.

    What this function gives back:
    A list of non-empty sentence strings that TextRank can turn into graph
    nodes.
    """

    sentences = []

    for line in sentence_file.read_text(encoding="utf-8", errors="replace").splitlines():
        sentence = line.strip()

        if not sentence:
            continue

        sentences.append(sentence)

    return sentences


def shorten_sentence(sentence, max_length=MAX_SUMMARY_SENTENCE_LENGTH):
    """
    Shorten very long sentences only for terminal display.

    The actual algorithm still uses the full sentence. This function only keeps
    the printed output organized when a UN policy sentence is extremely long.

    What I give this function:
    One sentence and a maximum display length.

    What this function gives back:
    A display-safe version of the sentence. This is only for readability, not
    for scoring.
    """

    if len(sentence) <= max_length:
        return sentence

    return sentence[: max_length - 3].rstrip() + "..."


def print_input_sentences(sentences, max_sentences=MAX_SENTENCES_TO_DISPLAY):
    """
    Print sentence IDs in a readable way.

    For short documents I can print every sentence. For long and very long
    documents, printing thousands of sentences would bury the useful results, so
    I print a preview and keep the full sentence count in the metrics.

    What I give this function:
    The sentence list and a limit on how many sentences to display.

    What this function gives back:
    Nothing. It prints a readable preview so I can inspect the inputs before I
    trust the TextRank output.
    """

    print("Input sentences:")

    if not sentences:
        print("  No sentences were found.")
        return

    if len(sentences) <= max_sentences:
        sentence_ids_to_show = list(range(len(sentences)))
    else:
        first_ids = list(range(max_sentences - 2))
        last_ids = list(range(len(sentences) - 2, len(sentences)))
        sentence_ids_to_show = first_ids + last_ids

    for sentence_id in sentence_ids_to_show:
        sentence = shorten_sentence(sentences[sentence_id])
        print(f"  S{display_sentence_id(sentence_id)}: {sentence}")

        if (
            len(sentences) > max_sentences
            and sentence_id == sentence_ids_to_show[max_sentences - 3]
        ):
            hidden_count = len(sentences) - len(sentence_ids_to_show)
            print(f"  ... {hidden_count} sentence(s) hidden from display ...")


def print_similarity_matrix(similarity_matrix, max_preview_size=MAX_MATRIX_PREVIEW_SIZE):
    """
    Print the similarity matrix in a compact readable format.

    For real very long documents, the full matrix can have millions of values.
    I still compute the full matrix, but I only print a top-left preview so the
    terminal output stays useful.

    What I give this function:
    The full similarity matrix and the preview size.

    What this function gives back:
    Nothing. It prints the matrix shape and a small preview, which is enough to
    verify the graph input without dumping thousands of numbers.
    """

    print("\nSimilarity matrix:")

    if similarity_matrix.size == 0:
        print("  []")
        return

    row_count, column_count = similarity_matrix.shape
    print(f"  Shape: {row_count} x {column_count}")

    preview_size = min(max_preview_size, row_count, column_count)
    matrix_preview = similarity_matrix[:preview_size, :preview_size]

    print(f"  Top-left {preview_size} x {preview_size} preview:")
    print(np.array2string(matrix_preview, precision=3, suppress_small=True))

    if row_count > preview_size or column_count > preview_size:
        print("  Full matrix was computed but not fully printed because it is large.")


def print_textrank_scores(textrank_scores, max_scores=MAX_SCORES_TO_DISPLAY):
    """
    Print TextRank scores from highest to lowest.

    For long documents I print the highest-ranked scores because those are the
    sentences that matter most for the extracted summary.

    What I give this function:
    The PageRank/TextRank score dictionary and a display limit.

    What this function gives back:
    Nothing. It prints the top scores so I can see which sentence nodes the
    graph considered most important.
    """

    print("\nTextRank scores:")

    if not textrank_scores:
        print("  No scores because there were no sentences.")
        return

    ranked_sentence_ids = sorted(
        textrank_scores,
        key=lambda sentence_id: (-textrank_scores[sentence_id], sentence_id),
    )

    for sentence_id in ranked_sentence_ids[:max_scores]:
        score = textrank_scores[sentence_id]
        print(f"  S{display_sentence_id(sentence_id)}: {score:.6f}")

    if len(ranked_sentence_ids) > max_scores:
        hidden_count = len(ranked_sentence_ids) - max_scores
        print(f"  ... {hidden_count} lower-ranked score(s) hidden from display ...")


def print_graph_metrics(graph_metrics):
    """
    Print graph metrics for inspection.

    What I give this function:
    The graph metrics dictionary from compute_graph_metrics.

    What this function gives back:
    Nothing. It prints the graph size, density, and average similarity so the
    runtime and memory behavior have context.
    """

    print("\nGraph metrics:")
    print(f"  Sentence count: {graph_metrics['sentence_count']:,}")
    print(f"  Possible edges: {graph_metrics['possible_edges']:,}")
    print(f"  Nonzero edges: {graph_metrics['nonzero_edges']:,}")
    print(f"  Graph density: {graph_metrics['graph_density']:.6f}")
    print(
        "  Average nonzero similarity: "
        f"{graph_metrics['average_nonzero_similarity']:.6f}"
    )


def print_summary_results(result):
    """
    Print selected sentence IDs and the final extractive summary.

    What I give this function:
    The result dictionary returned by run_textrank.

    What this function gives back:
    Nothing. It prints both the TextRank ranking order and the final source
    order because a summary is easier to read when the selected sentences follow
    the original document flow.
    """

    selected_ids = [
        display_sentence_id(sentence_id)
        for sentence_id in result["selected_sentence_ids"]
    ]
    summary_ids = [
        display_sentence_id(sentence_id)
        for sentence_id in result["summary_sentence_ids"]
    ]

    print(f"\nSelected sentence IDs by TextRank score: {selected_ids}")
    print(f"Summary sentence IDs in original order: {summary_ids}")

    print("\nFinal extractive summary:")

    if not result["summary_sentences"]:
        print("  Empty summary.")
        return

    for sentence in result["summary_sentences"]:
        print(f"  {shorten_sentence(sentence)}")


def format_memory(amount_in_bytes):
    """
    Format memory in a readable unit for terminal output.

    What I give this function:
    A memory measurement in bytes from tracemalloc.

    What this function gives back:
    A KB or MB string. This makes the memory result understandable in the final
    report instead of showing a raw byte number.
    """

    amount_in_kb = amount_in_bytes / 1024

    if amount_in_kb < 1024:
        return f"{amount_in_kb:.2f} KB"

    amount_in_mb = amount_in_kb / 1024
    return f"{amount_in_mb:.2f} MB"


def print_runtime_and_memory(runtime, peak_memory):
    """
    Print runtime and peak memory for one document.

    What I give this function:
    The elapsed runtime and peak memory for a document run.

    What this function gives back:
    Nothing. It prints the two main scalability measurements for the TextRank
    baseline.
    """

    print("\nRuntime and memory:")
    print(f"  Runtime: {runtime:.6f} seconds")
    print(f"  Peak memory: {format_memory(peak_memory)}")


def run_actual_document(language, size_group, sentence_file, top_k=DEFAULT_TOP_K):
    """
    Run TextRank on one actual cleaned sentence file.

    So here basically this is the real project version of the demo. Instead of
    toy text, it reads one cleaned sentence file, ranks the real policy
    sentences, prints the summary, and records runtime/memory/graph stats.

    What I give this function:
    The language, size group, sentence file path, and summary length.

    What this function gives back:
    A compact result dictionary for the final grouped comparison. The function
    also prints the detailed run so I can inspect the graph, scores, summary,
    runtime, and memory for that document.
    """

    print("\n" + "-" * 78)
    print(
        f"{language.upper()} | {SIZE_LABELS.get(size_group, size_group).upper()} "
        f"| {sentence_file.name}"
    )
    print("-" * 78)

    tracemalloc.start()
    start_time = time.perf_counter()

    sentences = load_sentences_from_file(sentence_file)
    result = run_textrank(sentences, top_k=top_k)

    runtime = time.perf_counter() - start_time
    _current_memory, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print_input_sentences(sentences)
    print_similarity_matrix(result["similarity_matrix"])
    print_textrank_scores(result["textrank_scores"])
    print_summary_results(result)
    print_runtime_and_memory(runtime, peak_memory)
    print_graph_metrics(result["graph_metrics"])

    compact_result = {
        "language": language,
        "size_group": size_group,
        "file_name": sentence_file.name,
        "sentence_count": len(sentences),
        "runtime": runtime,
        "peak_memory": peak_memory,
        "selected_sentence_ids": result["selected_sentence_ids"],
        "summary_sentence_ids": result["summary_sentence_ids"],
        "graph_metrics": result["graph_metrics"],
    }

    return compact_result


def print_group_summary(language, size_group, document_results):
    """
    Print one compact summary for a language and size group.

    Why:
    My report needs to compare behavior as input size grows. This gives me a
    quick grouped view after the per-document details.

    What I give this function:
    The language, document size group, and all document results in that group.

    What this function gives back:
    Nothing. It prints averages and totals so I can compare the short, medium,
    long, and very long groups without rereading every individual run.
    """

    print("\n" + "." * 78)
    print(f"GROUP SUMMARY: {language.upper()} | {SIZE_LABELS[size_group].upper()}")
    print("." * 78)

    if not document_results:
        print("  No documents found for this group.")
        return

    sentence_counts = [result["sentence_count"] for result in document_results]
    runtimes = [result["runtime"] for result in document_results]
    peak_memories = [result["peak_memory"] for result in document_results]
    densities = [
        result["graph_metrics"]["graph_density"]
        for result in document_results
    ]
    average_similarities = [
        result["graph_metrics"]["average_nonzero_similarity"]
        for result in document_results
    ]
    nonzero_edges = [
        result["graph_metrics"]["nonzero_edges"]
        for result in document_results
    ]

    print(f"  Documents processed: {len(document_results):,}")
    print(f"  Total sentences: {sum(sentence_counts):,}")
    print(f"  Average sentences/document: {np.mean(sentence_counts):.2f}")
    print(f"  Min sentences: {min(sentence_counts):,}")
    print(f"  Max sentences: {max(sentence_counts):,}")
    print(f"  Total runtime: {sum(runtimes):.6f} seconds")
    print(f"  Average runtime/document: {np.mean(runtimes):.6f} seconds")
    print(f"  Max peak memory: {format_memory(max(peak_memories))}")
    print(f"  Average graph density: {np.mean(densities):.6f}")
    print(f"  Average nonzero similarity: {np.mean(average_similarities):.6f}")
    print(f"  Total nonzero edges: {sum(nonzero_edges):,}")


def print_final_project_summary(all_results):
    """
    Print one final summary across every actual document.

    What I give this function:
    A list of compact result dictionaries from every TextRank run.

    What this function gives back:
    Nothing. It prints the project-level table across languages and sizes,
    which is the main output I use when comparing TextRank against the other
    algorithms.
    """

    print("\n" + "=" * 78)
    print("FINAL TEXT RANK RUN SUMMARY")
    print("=" * 78)

    if not all_results:
        print("No documents were processed.")
        return

    runtimes = [result["runtime"] for result in all_results]
    peak_memories = [result["peak_memory"] for result in all_results]
    sentence_counts = [result["sentence_count"] for result in all_results]

    print(f"Documents processed: {len(all_results):,}")
    print(f"Total sentences ranked: {sum(sentence_counts):,}")
    print(f"Average sentences/document: {np.mean(sentence_counts):.2f}")
    print(f"Total runtime: {sum(runtimes):.6f} seconds")
    print(f"Average runtime/document: {np.mean(runtimes):.6f} seconds")
    print(f"Highest peak memory for one document: {format_memory(max(peak_memories))}")

    print("\nCompact language and size overview:")
    print(
        "  "
        + f"{'Language':<10}"
        + f"{'Size':<12}"
        + f"{'Docs':>6}"
        + f"{'Sentences':>12}"
        + f"{'Runtime(s)':>14}"
        + f"{'Max Memory':>14}"
        + f"{'Avg Density':>14}"
        + f"{'Avg Sim':>12}"
    )
    print("  " + "-" * 94)

    for language in LANGUAGE_ORDER:
        for size_group in SIZE_ORDER:
            group_results = [
                result
                for result in all_results
                if result["language"] == language
                and result["size_group"] == size_group
            ]

            if not group_results:
                continue

            group_sentence_count = sum(
                result["sentence_count"] for result in group_results
            )
            group_runtime = sum(result["runtime"] for result in group_results)
            group_max_memory = max(result["peak_memory"] for result in group_results)
            group_density = np.mean(
                [
                    result["graph_metrics"]["graph_density"]
                    for result in group_results
                ]
            )
            group_similarity = np.mean(
                [
                    result["graph_metrics"]["average_nonzero_similarity"]
                    for result in group_results
                ]
            )

            print(
                "  "
                + f"{language:<10}"
                + f"{SIZE_LABELS[size_group]:<12}"
                + f"{len(group_results):>6,}"
                + f"{group_sentence_count:>12,}"
                + f"{group_runtime:>14.6f}"
                + f"{format_memory(group_max_memory):>14}"
                + f"{group_density:>14.6f}"
                + f"{group_similarity:>12.6f}"
            )


def main():
    """
    Run TextRank on my actual cleaned English and French sentence files.

    The output is organized as:
    English -> Short, Medium, Long, Very Long
    French -> Short, Medium, Long, Very Long

    So here basically I can inspect both languages and every document size group
    in one terminal run. This is exactly the structure I need later when I
    compare TextRank against greedy submodular and lazy greedy.

    What I give this function:
    Nothing directly. It uses the constants at the top of the file.

    What this function gives back:
    Nothing. This is the script entry point that runs the full TextRank baseline
    experiment and prints the results.
    """

    grouped_files = find_actual_sentence_files()
    all_results = []

    print("\n" + "=" * 78)
    print("TEXT RANK BASELINE ON ACTUAL CLEANED DATA")
    print("=" * 78)
    print(f"Clean sentence folder: {CLEAN_SENTENCE_FOLDER}")
    print(f"Summary budget top_k: {DEFAULT_TOP_K}")
    print(
        "Note: large matrices are fully computed, but only a small preview is "
        "printed so the terminal stays readable."
    )

    for language in LANGUAGE_ORDER:
        print("\n" + "#" * 78)
        print(f"LANGUAGE: {language.upper()}")
        print("#" * 78)

        for size_group in SIZE_ORDER:
            print("\n" + "=" * 78)
            print(f"{language.upper()} DOCUMENT SIZE: {SIZE_LABELS[size_group].upper()}")
            print("=" * 78)

            document_results = []
            sentence_files = grouped_files.get(language, {}).get(size_group, [])

            if not sentence_files:
                print("No cleaned sentence files found for this group.")

            for sentence_file in sentence_files:
                document_result = run_actual_document(
                    language=language,
                    size_group=size_group,
                    sentence_file=sentence_file,
                    top_k=DEFAULT_TOP_K,
                )
                document_results.append(document_result)
                all_results.append(document_result)

            print_group_summary(language, size_group, document_results)

    print_final_project_summary(all_results)


if __name__ == "__main__":
    main()
