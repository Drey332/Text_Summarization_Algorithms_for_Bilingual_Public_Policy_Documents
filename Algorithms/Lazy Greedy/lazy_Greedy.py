"""
Lazy greedy submodular summarization for Phase 3 of my CUS 715 text
summarization project.

This file is the accelerated version of my greedy submodular summarizer. It
uses the same objective as the regular greedy algorithm:

1. Coverage:
   Pick sentences that cover many other sentences in the document.

2. Topic diversity:
   Avoid selecting every sentence from the same rough topic cluster.

3. Section diversity:
   Avoid selecting every sentence from the same region of a long UN document.

The difference is not the summary objective. The difference is the way I search
for the next best sentence.

Regular greedy recomputes the marginal gain of every remaining sentence at
every summary step. Lazy greedy uses the submodular diminishing-returns property
to avoid some of that repeated work. Since a sentence's marginal gain can only
stay the same or go down as the summary grows, an old gain score is an upper
bound. In plain English, if a sentence could not beat the current best sentence
even using its old optimistic score, then I do not need to recompute it yet.

The exact flow in this file is:

cleaned sentences
-> normalized scoring sentences
-> TF-IDF sentence vectors
-> cosine similarity matrix
-> topic and section labels
-> initial marginal gains for every sentence
-> max-heap priority queue of optimistic gains
-> lazy greedy selection under a sentence budget
-> extractive summary in original document order

Grosso modo pseudocode:
Input:
    S = cleaned sentence candidates from Data/Clean_Sentences
    k = summary sentence budget, which is 3 by default in this file

1. Build the same scoring representation used by regular greedy.
2. Start with an empty summary S_selected = {}.
3. Compute the initial marginal gain for every sentence.
4. Put every sentence into a max-priority queue using that gain.
5. While the summary has fewer than k sentences:
   - Pop the sentence with the highest cached gain.
   - If its cached gain was computed for the current summary state, select it.
   - Otherwise recompute its real current gain.
   - If the recomputed gain is still at least as good as the next cached gain,
     select it.
   - If another sentence could still beat it, push it back with the updated
     gain and keep checking.
6. Return the selected sentences in original document order.

Plain English version:
Lazy greedy says, "Before I recalculate everything, can I prove that this old
score is still enough?" If yes, I select the sentence. If no, I only recompute
the sentence that currently looks most promising. This is why lazy greedy should
usually be faster than regular greedy on long documents while preserving the
same greedy logic.

Runtime and computation cost:
Let:
    n = number of sentence candidates
    d = number of TF-IDF vocabulary features
    w = total number of word tokens across the document
    k = summary sentence budget
    c = number of topic clusters, capped at 8 in this file
    q = number of KMeans iterations
    r = number of gain recomputations after the initial heap is built

Cost trace:
1. Loading sentences costs O(n).
2. Building TF-IDF costs about O(w).
3. Building the full similarity matrix costs about O(n^2 * d).
4. Computing sentence centrality costs O(n^2).
5. KMeans topic clustering costs about O(q * n * c * d).
6. Initial gain setup costs O(n^2), because I compute one length-n coverage
   gain for each of the n sentences.
7. Heap operations cost about O((n + r) log n).
8. Lazy recomputations cost O(r * n), because each recomputed gain compares a
   coverage vector of length n.

Overall:
The similarity matrix still makes memory and setup roughly quadratic in n.
The improvement is in the selection phase. Regular greedy selection costs about
O(k * n^2), while lazy greedy selection costs about O(n^2 + r * n + (n+r)log n).
When r is much smaller than k*n, lazy greedy saves time.

Best case:
If the cached upper bounds stay useful, lazy greedy recomputes very few gains.
Then after the initial setup, each summary step may only need one or a few heap
checks.

Worst case:
If many cached gains become stale and the heap order keeps changing, lazy greedy
may recompute many candidates. In the worst case it can approach regular greedy
selection cost, but it should not change the selected-sentence logic.

Input type analysis:
- Size difference:
  Short documents may not show a big lazy-greedy advantage because there are
  not many candidates to skip. Long and very long documents are where lazy
  greedy matters because it can avoid many repeated gain calculations.
- Language difference:
  English and French use the same algorithmic structure. The language can still
  change the real runtime because preprocessing may produce different sentence
  counts, vocabulary sizes, and similarity patterns.
- Comparison purpose:
  TextRank tests graph ranking. Regular greedy tests submodular selection.
  Lazy greedy tests whether the same submodular selection can be made faster by
  using the diminishing-returns property.

Important note:
This file reads from the same cleaned sentence folder as TextRank and regular
greedy:

Data/Clean_Sentences/English/
Data/Clean_Sentences/French/

To run this file:

exit
ouput: 
Language  Size          Docs   Sentences    Runtime(s)    Max Memory     Avg Obj   Gain Calcs    Recomp
  -------------------------------------------------------------------------------------------------------
  English   Short            2          21      0.134257     461.72 KB    6.630779           46        25
  English   Medium           2         143      0.127043     422.03 KB   21.121410          301       158
  English   Long             2         253      0.119190     975.71 KB   33.379063          533       280
  English   Very Long        2       1,032      0.231270       7.53 MB   97.871970        2,091     1,059
  French    Short            2          21      0.034161      76.78 KB    6.332011           46        25
  French    Medium           2         165      0.080831     542.65 KB   21.668612          336       171
  French    Long             2         380      0.105901       1.09 MB   42.787961          778       398
  French    Very Long        2       1,821      0.349116      33.17 MB  140.764414        3,655     1,834

  These results show that lazy greedy preserves the same submodular objective as regular greedy while reducing 
  repeated marginal-gain calculations. The largest savings appear in the long and very long document groups, 
  where there are many sentence candidates. Runtime and memory are still mainly controlled by input size, 
  especially the number of cleaned sentences, because the algorithm still builds an n x n similarity matrix. 
  Language does not change the algorithmic complexity, but the French very long group has more sentence candidates, 
  which explains its higher memory and runtime.







"""

import heapq
import re
import time
import tracemalloc
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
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

DEFAULT_SUMMARY_SENTENCE_BUDGET = 3
MAX_SENTENCES_TO_DISPLAY = 10
MAX_SELECTION_STEPS_TO_DISPLAY = 10
MAX_SUMMARY_SENTENCE_LENGTH = 400
MAX_TOPIC_CLUSTERS = 8
MAX_SECTION_GROUPS = 5
UNICODE_TOKEN_PATTERN = r"(?u)\b[^\W\d_]+(?:['-][^\W\d_]+)*\b"

# I keep the same weights as the regular greedy file so the comparison is fair.
COVERAGE_WEIGHT = 1.0
TOPIC_DIVERSITY_WEIGHT = 0.35
SECTION_DIVERSITY_WEIGHT = 0.20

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


def normalize_sentence_for_scoring(sentence):
    """
    Create the scoring version of a sentence.

    So here basically I keep two versions of each sentence:
    - the readable original cleaned sentence for final summary output
    - this normalized sentence for TF-IDF scoring

    What I give this function:
    One readable sentence from the cleaned sentence file.

    What this function gives back:
    A lowercased and simplified sentence for similarity scoring only.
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


def load_sentences_from_file(sentence_file):
    """
    Load candidate sentences from one preprocessing output file.

    What I give this function:
    A path to one *_sentences.txt file.

    What this function gives back:
    A list where each item is one readable sentence candidate. Empty lines are
    skipped because they are not useful summary candidates.
    """

    sentences = []

    for line in sentence_file.read_text(encoding="utf-8", errors="replace").splitlines():
        sentence = line.strip()

        if not sentence:
            continue

        sentences.append(sentence)

    return sentences


def build_tfidf_sentence_matrix(sentences):
    """
    Convert sentences into TF-IDF vectors.

    What I give this function:
    The readable sentence candidates.

    What this function gives back:
    A TF-IDF matrix where each row is one sentence. If no usable tokens remain,
    I return None so the algorithm can finish gracefully.
    """

    sentence_count = len(sentences)

    if sentence_count == 0:
        return None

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
        return vectorizer.fit_transform(scoring_sentences)
    except ValueError:
        return None


def build_similarity_matrix(tfidf_matrix, sentence_count):
    """
    Build the sentence similarity matrix used by the coverage term.

    What I give this function:
    The TF-IDF matrix and the number of sentence candidates.

    What this function gives back:
    An n x n matrix where each value says how much two sentences overlap. The
    diagonal stays as 1 because a selected sentence should fully cover itself.
    """

    if sentence_count == 0:
        return np.zeros((0, 0))

    if tfidf_matrix is None:
        return np.zeros((sentence_count, sentence_count))

    if sentence_count == 1:
        return np.ones((1, 1))

    return cosine_similarity(tfidf_matrix)


def compute_sentence_centrality(similarity_matrix):
    """
    Estimate how much each sentence connects to the document.

    What I give this function:
    The sentence similarity matrix.

    What this function gives back:
    One centrality score per sentence. I use this as the mass for topic and
    section diversity rewards.
    """

    sentence_count = similarity_matrix.shape[0]

    if sentence_count == 0:
        return np.array([])

    centrality = np.mean(similarity_matrix, axis=1)
    max_centrality = np.max(centrality)

    if max_centrality == 0:
        return np.ones(sentence_count)

    return centrality / max_centrality


def choose_topic_count(sentence_count):
    """
    Pick a small number of topic clusters for the document.

    What I give this function:
    The number of sentence candidates.

    What this function gives back:
    A practical KMeans cluster count, capped so topic modeling does not become
    the main project.
    """

    if sentence_count < 4:
        return 1

    rough_count = int(np.sqrt(sentence_count))
    return min(MAX_TOPIC_CLUSTERS, max(2, rough_count), sentence_count)


def build_topic_labels(tfidf_matrix, sentence_count):
    """
    Assign each sentence to a rough topic cluster.

    What I give this function:
    The TF-IDF matrix and the number of sentences.

    What this function gives back:
    One topic label per sentence. If clustering fails, I use one topic so the
    summarizer still works.
    """

    topic_count = choose_topic_count(sentence_count)

    if sentence_count == 0:
        return np.array([], dtype=int)

    if topic_count == 1 or tfidf_matrix is None:
        return np.zeros(sentence_count, dtype=int)

    try:
        clusterer = KMeans(
            n_clusters=topic_count,
            random_state=0,
            n_init=10,
        )
        return clusterer.fit_predict(tfidf_matrix)
    except Exception:
        return np.zeros(sentence_count, dtype=int)


def build_section_labels(sentence_count):
    """
    Assign each sentence to a document section by position.

    What I give this function:
    The number of sentences in the document.

    What this function gives back:
    A section label for each sentence. This gives the objective a simple way to
    reward beginning, middle, and end coverage.
    """

    if sentence_count == 0:
        return np.array([], dtype=int)

    section_count = min(MAX_SECTION_GROUPS, sentence_count)
    sentence_positions = np.arange(sentence_count)
    section_labels = np.floor(sentence_positions * section_count / sentence_count)

    return section_labels.astype(int)


def compute_current_objective_value(
    coverage_values,
    topic_masses,
    section_masses,
):
    """
    Compute the current submodular objective value.

    What I give this function:
    The current coverage, topic, and section state of the selected summary.

    What this function gives back:
    A dictionary with the total value and the three separate pieces. I keep the
    pieces separate because they help explain why a summary was selected.
    """

    coverage_value = float(np.sum(coverage_values))
    topic_value = float(np.sum(np.sqrt(topic_masses)))
    section_value = float(np.sum(np.sqrt(section_masses)))

    total_value = (
        COVERAGE_WEIGHT * coverage_value
        + TOPIC_DIVERSITY_WEIGHT * topic_value
        + SECTION_DIVERSITY_WEIGHT * section_value
    )

    return {
        "total_value": total_value,
        "coverage_value": coverage_value,
        "topic_diversity_value": topic_value,
        "section_diversity_value": section_value,
    }


def compute_candidate_gain(
    candidate_id,
    similarity_matrix,
    coverage_values,
    topic_labels,
    section_labels,
    topic_masses,
    section_masses,
    sentence_centrality,
):
    """
    Compute the marginal gain of adding one candidate sentence.

    What I give this function:
    One candidate ID plus the current summary state.

    What this function gives back:
    A dictionary showing total gain and the coverage/topic/section pieces.
    This is the value lazy greedy tries not to recompute unless it has to.
    """

    candidate_coverage = similarity_matrix[candidate_id]

    # Coverage uses best similarity so far. Once an idea is already covered, a
    # repeated sentence gives less new value.
    new_coverage_values = np.maximum(coverage_values, candidate_coverage)
    coverage_gain = float(np.sum(new_coverage_values - coverage_values))

    topic_id = topic_labels[candidate_id]
    section_id = section_labels[candidate_id]
    candidate_mass = max(float(sentence_centrality[candidate_id]), 0.000001)

    # Square roots create diminishing returns for repeated topics and sections.
    topic_gain = float(
        np.sqrt(topic_masses[topic_id] + candidate_mass)
        - np.sqrt(topic_masses[topic_id])
    )
    section_gain = float(
        np.sqrt(section_masses[section_id] + candidate_mass)
        - np.sqrt(section_masses[section_id])
    )

    total_gain = (
        COVERAGE_WEIGHT * coverage_gain
        + TOPIC_DIVERSITY_WEIGHT * topic_gain
        + SECTION_DIVERSITY_WEIGHT * section_gain
    )

    return {
        "candidate_id": candidate_id,
        "total_gain": total_gain,
        "coverage_gain": coverage_gain,
        "topic_gain": topic_gain,
        "section_gain": section_gain,
        "topic_id": int(topic_id),
        "section_id": int(section_id),
    }


def build_initial_gain_heap(
    sentence_count,
    similarity_matrix,
    coverage_values,
    topic_labels,
    section_labels,
    topic_masses,
    section_masses,
    sentence_centrality,
):
    """
    Build the first lazy-greedy priority queue.

    What I give this function:
    The empty-summary state and all sentence scoring structures.

    What this function gives back:
    A heap of cached gains and the number of gain computations used to build it.
    Python has a min-heap, so I store negative gains to behave like a max-heap.
    """

    gain_heap = []
    gain_computation_count = 0

    for candidate_id in range(sentence_count):
        candidate_gain = compute_candidate_gain(
            candidate_id=candidate_id,
            similarity_matrix=similarity_matrix,
            coverage_values=coverage_values,
            topic_labels=topic_labels,
            section_labels=section_labels,
            topic_masses=topic_masses,
            section_masses=section_masses,
            sentence_centrality=sentence_centrality,
        )
        gain_computation_count += 1

        heapq.heappush(
            gain_heap,
            (
                -candidate_gain["total_gain"],
                candidate_id,
                0,
                candidate_gain,
            ),
        )

    return gain_heap, gain_computation_count


def candidate_is_still_best(candidate_gain, candidate_id, gain_heap):
    """
    Decide whether a recomputed candidate can be selected now.

    What I give this function:
    The current candidate's real gain and the remaining heap.

    What this function gives back:
    True when no remaining cached upper bound can beat this candidate. This is
    the lazy-greedy shortcut that avoids recomputing every other sentence.
    """

    if not gain_heap:
        return True

    next_best_cached_gain = -gain_heap[0][0]
    next_best_candidate_id = gain_heap[0][1]

    if candidate_gain["total_gain"] > next_best_cached_gain:
        return True

    same_gain = np.isclose(
        candidate_gain["total_gain"],
        next_best_cached_gain,
        rtol=1e-12,
        atol=1e-12,
    )

    return same_gain and candidate_id <= next_best_candidate_id


def choose_best_candidate_lazy(
    gain_heap,
    selected_count,
    similarity_matrix,
    coverage_values,
    topic_labels,
    section_labels,
    topic_masses,
    section_masses,
    sentence_centrality,
):
    """
    Choose the next sentence using lazy greedy.

    What I give this function:
    The heap of cached gains, the number of selected sentences, and the current
    objective state.

    What this function gives back:
    The best candidate plus statistics about how much lazy greedy had to
    recompute before it could safely select that candidate.
    """

    heap_pop_count = 0
    lazy_skip_count = 0
    recomputation_count = 0

    while gain_heap:
        cached_negative_gain, candidate_id, last_updated_count, candidate_gain = (
            heapq.heappop(gain_heap)
        )
        cached_gain = -cached_negative_gain
        heap_pop_count += 1

        if last_updated_count == selected_count:
            current_gain = candidate_gain
        else:
            current_gain = compute_candidate_gain(
                candidate_id=candidate_id,
                similarity_matrix=similarity_matrix,
                coverage_values=coverage_values,
                topic_labels=topic_labels,
                section_labels=section_labels,
                topic_masses=topic_masses,
                section_masses=section_masses,
                sentence_centrality=sentence_centrality,
            )
            recomputation_count += 1

        if candidate_is_still_best(current_gain, candidate_id, gain_heap):
            current_gain["cached_upper_bound_before_recompute"] = cached_gain
            current_gain["lazy_heap_pops_before_selection"] = heap_pop_count
            current_gain["lazy_skips_before_selection"] = lazy_skip_count
            current_gain["lazy_recomputations_before_selection"] = recomputation_count
            return current_gain, {
                "heap_pop_count": heap_pop_count,
                "lazy_skip_count": lazy_skip_count,
                "recomputation_count": recomputation_count,
            }

        # The candidate's real gain fell below another cached upper bound, so I
        # push it back with the new score and keep checking the heap.
        lazy_skip_count += 1
        heapq.heappush(
            gain_heap,
            (
                -current_gain["total_gain"],
                candidate_id,
                selected_count,
                current_gain,
            ),
        )

    return None, {
        "heap_pop_count": heap_pop_count,
        "lazy_skip_count": lazy_skip_count,
        "recomputation_count": recomputation_count,
    }


def run_lazy_greedy_submodular(
    sentences,
    summary_budget=DEFAULT_SUMMARY_SENTENCE_BUDGET,
):
    """
    Run lazy greedy submodular summarization on one document.

    What I give this function:
    A list of cleaned sentence candidates and a summary sentence budget.

    What this function gives back:
    A result dictionary with the selected sentences, objective value, lazy
    selection trace, and gain-computation statistics.
    """

    sentence_count = len(sentences)

    if sentence_count == 0:
        return {
            "selected_sentence_ids": [],
            "summary_sentence_ids": [],
            "summary_sentences": [],
            "selection_steps": [],
            "similarity_matrix": np.zeros((0, 0)),
            "objective_value": compute_current_objective_value(
                np.array([]),
                np.array([]),
                np.array([]),
            ),
            "topic_count": 0,
            "section_count": 0,
            "lazy_stats": {
                "initial_gain_computation_count": 0,
                "lazy_recomputation_count": 0,
                "total_gain_computation_count": 0,
                "heap_pop_count": 0,
                "lazy_skip_count": 0,
            },
        }

    tfidf_matrix = build_tfidf_sentence_matrix(sentences)
    similarity_matrix = build_similarity_matrix(tfidf_matrix, sentence_count)
    sentence_centrality = compute_sentence_centrality(similarity_matrix)
    topic_labels = build_topic_labels(tfidf_matrix, sentence_count)
    section_labels = build_section_labels(sentence_count)

    topic_count = int(np.max(topic_labels)) + 1 if len(topic_labels) else 0
    section_count = int(np.max(section_labels)) + 1 if len(section_labels) else 0

    coverage_values = np.zeros(sentence_count)
    topic_masses = np.zeros(topic_count)
    section_masses = np.zeros(section_count)

    gain_heap, initial_gain_computation_count = build_initial_gain_heap(
        sentence_count=sentence_count,
        similarity_matrix=similarity_matrix,
        coverage_values=coverage_values,
        topic_labels=topic_labels,
        section_labels=section_labels,
        topic_masses=topic_masses,
        section_masses=section_masses,
        sentence_centrality=sentence_centrality,
    )

    selected_sentence_ids = []
    selection_steps = []
    max_steps = min(summary_budget, sentence_count)

    heap_pop_count = 0
    lazy_skip_count = 0
    lazy_recomputation_count = 0

    for step_number in range(1, max_steps + 1):
        best_gain, step_stats = choose_best_candidate_lazy(
            gain_heap=gain_heap,
            selected_count=len(selected_sentence_ids),
            similarity_matrix=similarity_matrix,
            coverage_values=coverage_values,
            topic_labels=topic_labels,
            section_labels=section_labels,
            topic_masses=topic_masses,
            section_masses=section_masses,
            sentence_centrality=sentence_centrality,
        )

        heap_pop_count += step_stats["heap_pop_count"]
        lazy_skip_count += step_stats["lazy_skip_count"]
        lazy_recomputation_count += step_stats["recomputation_count"]

        if best_gain is None:
            break

        candidate_id = best_gain["candidate_id"]
        selected_sentence_ids.append(candidate_id)

        coverage_values = np.maximum(coverage_values, similarity_matrix[candidate_id])
        candidate_mass = max(float(sentence_centrality[candidate_id]), 0.000001)
        topic_masses[topic_labels[candidate_id]] += candidate_mass
        section_masses[section_labels[candidate_id]] += candidate_mass

        current_objective = compute_current_objective_value(
            coverage_values,
            topic_masses,
            section_masses,
        )

        best_gain["step_number"] = step_number
        best_gain["objective_after_selection"] = current_objective["total_value"]
        selection_steps.append(best_gain)

    summary_sentence_ids = sorted(selected_sentence_ids)
    summary_sentences = [
        sentences[sentence_id]
        for sentence_id in summary_sentence_ids
    ]

    objective_value = compute_current_objective_value(
        coverage_values,
        topic_masses,
        section_masses,
    )

    lazy_stats = {
        "initial_gain_computation_count": initial_gain_computation_count,
        "lazy_recomputation_count": lazy_recomputation_count,
        "total_gain_computation_count": (
            initial_gain_computation_count + lazy_recomputation_count
        ),
        "heap_pop_count": heap_pop_count,
        "lazy_skip_count": lazy_skip_count,
    }

    return {
        "selected_sentence_ids": selected_sentence_ids,
        "summary_sentence_ids": summary_sentence_ids,
        "summary_sentences": summary_sentences,
        "selection_steps": selection_steps,
        "similarity_matrix": similarity_matrix,
        "objective_value": objective_value,
        "topic_count": topic_count,
        "section_count": section_count,
        "lazy_stats": lazy_stats,
    }


def display_sentence_id(sentence_id):
    """
    Convert Python's zero-based sentence ID into a friendlier display ID.

    What I give this function:
    A Python sentence index.

    What this function gives back:
    A human-facing sentence number for terminal output.
    """

    return sentence_id + 1


def guess_document_size_from_name(file_name):
    """
    Guess the project size group from the cleaned sentence file name.

    What I give this function:
    A file name from the cleaned sentence folder.

    What this function gives back:
    short, medium, long, very_long, or unknown.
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

    What I give this function:
    Nothing directly. It uses the project folder constants.

    What this function gives back:
    A nested dictionary grouped by language and document size.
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


def shorten_sentence(sentence, max_length=MAX_SUMMARY_SENTENCE_LENGTH):
    """
    Shorten long sentences only for terminal display.

    What I give this function:
    One sentence and a maximum display length.

    What this function gives back:
    A display-safe sentence preview. The algorithm still uses the full sentence.
    """

    if len(sentence) <= max_length:
        return sentence

    return sentence[: max_length - 3].rstrip() + "..."


def print_input_sentences(sentences, max_sentences=MAX_SENTENCES_TO_DISPLAY):
    """
    Print a readable preview of the input sentence candidates.

    What I give this function:
    The sentence list and a display limit.

    What this function gives back:
    Nothing. It prints enough input text for inspection without flooding the
    terminal for very long documents.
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


def print_objective_settings(result):
    """
    Print the setup of the submodular objective for this document.

    What I give this function:
    The lazy greedy result dictionary.

    What this function gives back:
    Nothing. It prints the weights and structure counts used by the objective.
    """

    print("\nSubmodular objective setup:")
    print(f"  Coverage weight: {COVERAGE_WEIGHT:.2f}")
    print(f"  Topic diversity weight: {TOPIC_DIVERSITY_WEIGHT:.2f}")
    print(f"  Section diversity weight: {SECTION_DIVERSITY_WEIGHT:.2f}")
    print(f"  Topic clusters: {result['topic_count']}")
    print(f"  Section groups: {result['section_count']}")


def print_selection_steps(result, max_steps=MAX_SELECTION_STEPS_TO_DISPLAY):
    """
    Print how lazy greedy built the summary.

    What I give this function:
    The result dictionary and a display limit.

    What this function gives back:
    Nothing. It prints the selected sentences plus lazy-greedy bookkeeping so I
    can show how many recomputations were needed.
    """

    print("\nLazy greedy selection steps:")

    if not result["selection_steps"]:
        print("  No selection steps were made.")
        return

    for step in result["selection_steps"][:max_steps]:
        display_id = display_sentence_id(step["candidate_id"])
        print(
            "  "
            + f"Step {step['step_number']}: "
            + f"S{display_id} "
            + f"gain={step['total_gain']:.6f} "
            + f"coverage={step['coverage_gain']:.6f} "
            + f"topic={step['topic_gain']:.6f} "
            + f"section={step['section_gain']:.6f} "
            + f"recomputed={step['lazy_recomputations_before_selection']} "
            + f"skips={step['lazy_skips_before_selection']}"
        )

    if len(result["selection_steps"]) > max_steps:
        hidden_count = len(result["selection_steps"]) - max_steps
        print(f"  ... {hidden_count} selection step(s) hidden from display ...")


def print_lazy_stats(result):
    """
    Print the lazy greedy gain-computation counts.

    What I give this function:
    The result dictionary from one lazy greedy run.

    What this function gives back:
    Nothing. It prints how many gain computations were initial setup and how
    many were later recomputations.
    """

    stats = result["lazy_stats"]

    print("\nLazy greedy computation trace:")
    print(f"  Initial gain computations: {stats['initial_gain_computation_count']:,}")
    print(f"  Lazy recomputations: {stats['lazy_recomputation_count']:,}")
    print(f"  Total gain computations: {stats['total_gain_computation_count']:,}")
    print(f"  Heap pops: {stats['heap_pop_count']:,}")
    print(f"  Lazy skips/requeues: {stats['lazy_skip_count']:,}")


def print_objective_value(result):
    """
    Print the final objective value after lazy greedy selection.

    What I give this function:
    The result dictionary from one document run.

    What this function gives back:
    Nothing. It prints the final objective and its three parts.
    """

    value = result["objective_value"]

    print("\nFinal objective value:")
    print(f"  Total value: {value['total_value']:.6f}")
    print(f"  Coverage value: {value['coverage_value']:.6f}")
    print(f"  Topic diversity value: {value['topic_diversity_value']:.6f}")
    print(f"  Section diversity value: {value['section_diversity_value']:.6f}")


def print_summary_results(result):
    """
    Print selected sentence IDs and final summary.

    What I give this function:
    The lazy greedy result dictionary.

    What this function gives back:
    Nothing. It prints selection order and readable source order.
    """

    selected_ids = [
        display_sentence_id(sentence_id)
        for sentence_id in result["selected_sentence_ids"]
    ]
    summary_ids = [
        display_sentence_id(sentence_id)
        for sentence_id in result["summary_sentence_ids"]
    ]

    print(f"\nSelected sentence IDs by lazy greedy gain: {selected_ids}")
    print(f"Summary sentence IDs in original order: {summary_ids}")

    print("\nFinal extractive summary:")

    if not result["summary_sentences"]:
        print("  Empty summary.")
        return

    for sentence in result["summary_sentences"]:
        print(f"  {shorten_sentence(sentence)}")


def format_memory(amount_in_bytes):
    """
    Format memory in a readable unit.

    What I give this function:
    A memory amount in bytes.

    What this function gives back:
    A readable KB or MB string for the terminal.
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
    Runtime in seconds and peak memory in bytes.

    What this function gives back:
    Nothing. It prints the scalability numbers for this algorithm.
    """

    print("\nRuntime and memory:")
    print(f"  Runtime: {runtime:.6f} seconds")
    print(f"  Peak memory: {format_memory(peak_memory)}")


def run_actual_document(
    language,
    size_group,
    sentence_file,
    summary_budget=DEFAULT_SUMMARY_SENTENCE_BUDGET,
):
    """
    Run lazy greedy submodular summarization on one cleaned sentence file.

    What I give this function:
    The language, size group, sentence file path, and summary budget.

    What this function gives back:
    A compact result dictionary for group and final summaries.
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
    result = run_lazy_greedy_submodular(
        sentences=sentences,
        summary_budget=summary_budget,
    )

    runtime = time.perf_counter() - start_time
    _current_memory, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print_input_sentences(sentences)
    print_objective_settings(result)
    print_selection_steps(result)
    print_summary_results(result)
    print_objective_value(result)
    print_lazy_stats(result)
    print_runtime_and_memory(runtime, peak_memory)

    compact_result = {
        "language": language,
        "size_group": size_group,
        "file_name": sentence_file.name,
        "sentence_count": len(sentences),
        "summary_budget": summary_budget,
        "runtime": runtime,
        "peak_memory": peak_memory,
        "selected_sentence_ids": result["selected_sentence_ids"],
        "summary_sentence_ids": result["summary_sentence_ids"],
        "objective_value": result["objective_value"],
        "topic_count": result["topic_count"],
        "section_count": result["section_count"],
        "lazy_stats": result["lazy_stats"],
    }

    return compact_result


def print_group_summary(language, size_group, document_results):
    """
    Print one compact summary for a language and size group.

    What I give this function:
    A language, a size group, and all results in that group.

    What this function gives back:
    Nothing. It prints group-level runtime, memory, objective, and lazy
    computation totals.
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
    objective_values = [
        result["objective_value"]["total_value"]
        for result in document_results
    ]
    gain_computations = [
        result["lazy_stats"]["total_gain_computation_count"]
        for result in document_results
    ]
    recomputations = [
        result["lazy_stats"]["lazy_recomputation_count"]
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
    print(f"  Average objective value: {np.mean(objective_values):.6f}")
    print(f"  Total gain computations: {sum(gain_computations):,}")
    print(f"  Total lazy recomputations: {sum(recomputations):,}")


def print_final_project_summary(all_results):
    """
    Print one final summary across every actual document.

    What I give this function:
    The compact results from all lazy greedy document runs.

    What this function gives back:
    Nothing. It prints the final table I can compare with TextRank and regular
    greedy in the report.
    """

    print("\n" + "=" * 78)
    print("FINAL LAZY GREEDY SUBMODULAR RUN SUMMARY")
    print("=" * 78)

    if not all_results:
        print("No documents were processed.")
        return

    runtimes = [result["runtime"] for result in all_results]
    peak_memories = [result["peak_memory"] for result in all_results]
    sentence_counts = [result["sentence_count"] for result in all_results]
    gain_computations = [
        result["lazy_stats"]["total_gain_computation_count"]
        for result in all_results
    ]
    recomputations = [
        result["lazy_stats"]["lazy_recomputation_count"]
        for result in all_results
    ]

    print(f"Documents processed: {len(all_results):,}")
    print(f"Total sentences considered: {sum(sentence_counts):,}")
    print(f"Average sentences/document: {np.mean(sentence_counts):.2f}")
    print(f"Total runtime: {sum(runtimes):.6f} seconds")
    print(f"Average runtime/document: {np.mean(runtimes):.6f} seconds")
    print(f"Highest peak memory for one document: {format_memory(max(peak_memories))}")
    print(f"Total gain computations: {sum(gain_computations):,}")
    print(f"Total lazy recomputations: {sum(recomputations):,}")

    print("\nCompact language and size overview:")
    print(
        "  "
        + f"{'Language':<10}"
        + f"{'Size':<12}"
        + f"{'Docs':>6}"
        + f"{'Sentences':>12}"
        + f"{'Runtime(s)':>14}"
        + f"{'Max Memory':>14}"
        + f"{'Avg Obj':>12}"
        + f"{'Gain Calcs':>13}"
        + f"{'Recomp':>10}"
    )
    print("  " + "-" * 103)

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
            group_objective = np.mean(
                [
                    result["objective_value"]["total_value"]
                    for result in group_results
                ]
            )
            group_gain_computations = sum(
                result["lazy_stats"]["total_gain_computation_count"]
                for result in group_results
            )
            group_recomputations = sum(
                result["lazy_stats"]["lazy_recomputation_count"]
                for result in group_results
            )

            print(
                "  "
                + f"{language:<10}"
                + f"{SIZE_LABELS[size_group]:<12}"
                + f"{len(group_results):>6,}"
                + f"{group_sentence_count:>12,}"
                + f"{group_runtime:>14.6f}"
                + f"{format_memory(group_max_memory):>14}"
                + f"{group_objective:>12.6f}"
                + f"{group_gain_computations:>13,}"
                + f"{group_recomputations:>10,}"
            )


def main():
    """
    Run lazy greedy submodular summarization on all cleaned sentence files.

    What I give this function:
    Nothing directly. It uses the project constants and default summary budget.

    What this function gives back:
    Nothing. This is the script entry point for the lazy greedy experiment.
    """

    grouped_files = find_actual_sentence_files()
    all_results = []

    print("\n" + "=" * 78)
    print("LAZY GREEDY SUBMODULAR SUMMARIZATION ON ACTUAL CLEANED DATA")
    print("=" * 78)
    print(f"Clean sentence folder: {CLEAN_SENTENCE_FOLDER}")
    print(f"Summary sentence budget: {DEFAULT_SUMMARY_SENTENCE_BUDGET}")
    print(
        "Objective: same coverage plus topic and section diversity as regular "
        "greedy, but with lazy gain recomputation."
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
                    summary_budget=DEFAULT_SUMMARY_SENTENCE_BUDGET,
                )
                document_results.append(document_result)
                all_results.append(document_result)

            print_group_summary(language, size_group, document_results)

    print_final_project_summary(all_results)


if __name__ == "__main__":
    main()
