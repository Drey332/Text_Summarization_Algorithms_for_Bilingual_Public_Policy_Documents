"""
Greedy submodular summarization for Phase 2 of my CUS 715 text summarization
project.

The first algorithm, TextRank, treats summarization as a graph ranking problem.
This second algorithm treats summarization as an optimization problem. Instead
of asking "which sentence is globally important in a graph?", it asks:

Does this sentence add new, non-redundant value to the sentences I have already
picked?

That question is the core reason I am using submodular optimization here.
Submodular optimization is the mathematical way of describing diminishing
returns. In everyday terms, the first sentence about a major topic may add a lot
of value. The second sentence about that same topic can still help, but it
usually adds less new information. By the time the summary already covers that
topic well, another similar sentence should have a much smaller marginal gain.

One important clarification:
This is close to, but not exactly the same as, the economic idea of diminishing
marginal utility. Diminishing marginal utility is about declining consumer
satisfaction. My algorithmic problem is better described by the Law of
Diminishing Marginal Returns. Just as adding a tenth worker to a fixed factory
floor produces less extra output than adding the first worker, adding a tenth
sentence to an extractive summary usually gives less new information once the
thematic space of the document is already saturated.

So here basically I am formulating extractive summarization as submodular
maximization under a summary budget. The budget in this file is a sentence
budget, set to 3 by default so it can be compared directly with my TextRank
baseline.

The objective has three parts:

1. Coverage:
   Reward sentences that cover many other sentences in the document. I measure
   this with TF-IDF cosine similarity. A selected sentence covers an unselected
   sentence when they talk about similar ideas.

2. Topic diversity:
   Reward covering different topic clusters instead of only repeating one
   narrow theme. I use KMeans clusters on the sentence TF-IDF vectors as a
   simple topic approximation.

3. Section diversity:
   Reward selecting from different parts of the document. This matters for long
   UN documents because one article or one section can dominate if I only look
   at repeated vocabulary.

The diminishing returns part happens through max coverage and square roots:
- Coverage uses max similarity, so repeating an already covered idea gives less
  marginal gain.
- Topic and section rewards use sqrt(total mass), so the first sentence in a
  topic or section helps more than the second or third sentence from the same
  place.

This design is motivated by the classical submodular summarization formulation
of Lin and Bilmes and by later structure-aware and topic-aware extractive
summarization work on long documents. The reason I like this formulation is
that it turns summarization into a principled optimization problem instead of a
ranking heuristic alone.

The exact flow in this file is:

cleaned sentences
-> normalized scoring sentences
-> TF-IDF sentence vectors
-> cosine similarity matrix
-> topic and section labels
-> greedy marginal-gain selection under a sentence budget
-> extractive summary in original document order
__________________________________________________________________________________________
Grosso modo pseudocode:
Input:
    S = cleaned sentence candidates from Data/Clean_Sentences
    k = summary sentence budget, which is 3 by default in this file

1. Normalize each sentence for scoring while keeping the readable sentence for
   final output.
2. Convert the scoring sentences into TF-IDF vectors.
3. Build a sentence similarity matrix with cosine similarity.
4. Estimate how central each sentence is by checking how much it connects to
   the rest of the document.
5. Use KMeans to assign sentences to rough topic clusters.
6. Assign each sentence to a rough document section based on position.
7. Start with an empty summary S_selected = {}.
8. While the summary has fewer than k sentences:
   - For every sentence not selected yet, compute its marginal gain.
   - Marginal gain asks: "How much new value would this sentence add right now?"
   - The gain has coverage, topic diversity, and section diversity pieces.
   - Pick the sentence with the largest gain.
   - Update coverage, topic mass, and section mass.
9. Sort the selected sentences back into original document order.
10. Print the final extractive summary and the step-by-step gain trace.

Plain English version:
This algorithm builds the summary one sentence at a time. It does not only ask
"Is this sentence important?" It asks "Is this sentence still useful after what
I already picked?" That is the diminishing returns idea. Repeating a topic can
still add value, but it should add less value than covering something new.

Runtime and computation cost:
Let:
    n = number of sentence candidates
    d = number of TF-IDF vocabulary features
    w = total number of word tokens across the document
    k = summary sentence budget
    c = number of topic clusters, capped at 8 in this file
    q = number of KMeans iterations

Cost trace:
1. Loading sentences costs about O(n).
2. Building TF-IDF costs about O(w), because I scan the document words.
3. Building the full similarity matrix costs about O(n^2 * d), because sentence
   pairs need to be compared.
4. Computing sentence centrality costs O(n^2), because it averages over the
   similarity matrix.
5. KMeans topic clustering costs about O(q * n * c * d). Since c is capped at 8,
   this is usually smaller than the full n x n similarity work for long files.
6. Section labels cost O(n), because they only depend on sentence position.
7. Greedy selection costs about O(k * n^2). For each of k summary steps, the
   code checks the remaining candidates, and each candidate compares a coverage
   vector of length n.

Overall:
With k fixed at 3, the greedy selection is roughly quadratic in n. The biggest
costs are the similarity matrix and the repeated marginal gain checks. A simple
way to say it is: this version is practical for the project, but long documents
still matter because it repeatedly compares many sentence candidates.

Memory:
The main memory cost is the n x n similarity matrix, so memory is O(n^2). The
TF-IDF matrix also uses memory for the sentence-word representation, and the
labels/coverage arrays are smaller O(n) pieces.

Best case:
If n is 0, the function returns an empty summary. If n is 1, there is only one
candidate to select. In those cases the expensive similarity and greedy search
work is basically avoided.

Worst case:
If the document is very long, k is large, and many sentences remain meaningful
candidates, the algorithm recomputes marginal gain for many candidates at every
step. If k grew with n, this greedy selection could move toward O(n^3). In this
project k is fixed at 3, so the observed scaling should be closer to O(n^2),
but the n x n matrix can still become the memory bottleneck.

Input type analysis:
- Size difference:
  Short documents have small n, so both the matrix and greedy loop are small.
  Long and very long documents are harder because the pairwise matrix grows as
  n^2 and the greedy loop checks many candidates.
- Language difference:
  English and French use the same algorithmic steps, so the big-O complexity is
  the same. The actual runtime can still differ because sentence splitting,
  accented words, apostrophes, and vocabulary size can change n and d. Language
  mainly changes the representation, not the structure of the greedy algorithm.
- Difference from lazy greedy:
  This file is the regular greedy version. It recomputes gains for all remaining
  candidates at every step. Lazy greedy later improves scalability by avoiding
  some recomputations when submodularity proves a candidate cannot beat the
  current best option.
________________________________________________________________________________________________________
Important note:
This file reads from the same cleaned sentence folder as TextRank:

Data/Clean_Sentences/English/
Data/Clean_Sentences/French/

So any comparison between TextRank and greedy submodular uses the same cleaned
candidate sentences.

To run this file:

python3 "Algorithms/Greedy Submodular/Greedy_submodular.py"






==============================================================================
FINAL GREEDY SUBMODULAR RUN SUMMARY
==============================================================================
Documents processed: 16
Total sentences considered: 3,836
Average sentences/document: 239.75
Total runtime: 1.259334 seconds
Average runtime/document: 0.078708 seconds
Highest peak memory for one document: 33.16 MB

Compact language and size overview:
  Language  Size          Docs   Sentences    Runtime(s)    Max Memory     Avg Obj
  --------------------------------------------------------------------------------
  English   Short            2          21      0.137631     461.52 KB    6.630779
  English   Medium           2         143      0.186098     432.21 KB   21.121410
  English   Long             2         253      0.096816     975.49 KB   33.379063
  English   Very Long        2       1,032      0.216812       7.53 MB   97.871970
  French    Short            2          21      0.034218      76.54 KB    6.332011
  French    Medium           2         165      0.082201     542.29 KB   21.668612
  French    Long             2         380      0.114196       1.09 MB   42.787961
  French    Very Long        2       1,821      0.391363      33.16 MB  140.764414

These results show that the greedy submodular algorithm successfully processed all English and French documents 
with low runtime and manageable memory usage. Runtime and memory generally increase as the number of sentence
 candidates increases, especially for very long documents. The French very long group required the most memory 
 because it contained the largest number of sentence candidates. This supports the idea that input size, especially 
 the number of cleaned sentences, is the main driver of computational cost. The language itself does not change 
 the algorithmic complexity, but language-specific preprocessing can change the number of sentences and vocabulary
   features, which affects actual runtime and memory.
"""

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

# These weights describe the submodular objective. I keep coverage as the
# largest part because a summary still needs to represent the document broadly.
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
    - the readable original cleaned sentence for the final extractive summary
    - this normalized sentence for TF-IDF scoring

    Why:
    The final summary should still look like real source text. But similarity
    should not be driven by PDF leftovers, page markers, or repeated legal
    boilerplate.

    What I give this function:
    One sentence as a normal string from the cleaned sentence file.

    What this function gives back:
    A lowercased, simplified version of that same sentence for scoring only.
    I do not use this cleaned version as the final summary text because that
    would make the output less readable for a person.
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

    Why:
    Greedy submodular summarization is still extractive. It should select from
    the same cleaned candidate sentence files that TextRank uses.

    What I give this function:
    A path to one *_sentences.txt file inside Data/Clean_Sentences.

    What this function gives back:
    A Python list where each item is one readable sentence candidate. Empty
    lines are skipped because they are not real candidates for the summary.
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

    So here basically every sentence becomes a vector of weighted terms. Words
    that help distinguish a sentence get more weight, while extremely common
    words get less weight.

    Why:
    The submodular objective needs a way to know whether one selected sentence
    covers another sentence. TF-IDF plus cosine similarity gives me a simple and
    bilingual-friendly baseline for that.

    What I give this function:
    A list of readable sentence candidates.

    What this function gives back:
    A TF-IDF matrix where each row represents one sentence. If the document has
    no usable words after cleaning, I return None so the rest of the algorithm
    can still finish without crashing.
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
        # This happens if every sentence is empty after tokenization.
        return None


def build_similarity_matrix(tfidf_matrix, sentence_count):
    """
    Build the sentence similarity matrix used by the coverage term.

    Why the diagonal stays as 1:
    In TextRank I remove self-similarity because a node should not vote for
    itself. Here the meaning is different. If I select a sentence, it should
    fully cover itself, so keeping the diagonal helps the coverage objective.

    What I give this function:
    The TF-IDF matrix and the number of sentence candidates in the document.

    What this function gives back:
    A square matrix where position [i, j] tells me how similar sentence i is to
    sentence j. This matrix is the main evidence the greedy algorithm uses to
    measure coverage and redundancy.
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

    So here basically I use average similarity as a lightweight importance
    signal. A sentence that overlaps with many others may be a useful coverage
    sentence. I normalize the values so topic and section diversity terms stay
    numerically stable.

    What I give this function:
    The sentence similarity matrix.

    What this function gives back:
    One score per sentence. Higher scores mean the sentence is more connected
    to the rest of the document, so it can carry more topic or section mass in
    the submodular objective.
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

    Why:
    I do not want hundreds of clusters because the goal is not topic modeling as
    a separate project. I only need enough structure to discourage the summary
    from overconcentrating in one repeated theme.

    What I give this function:
    The number of sentence candidates in the document.

    What this function gives back:
    A practical number of KMeans clusters. I keep it small so clustering helps
    the summarizer without turning the project into a separate topic-modeling
    experiment.
    """

    if sentence_count < 4:
        return 1

    rough_count = int(np.sqrt(sentence_count))
    return min(MAX_TOPIC_CLUSTERS, max(2, rough_count), sentence_count)


def build_topic_labels(tfidf_matrix, sentence_count):
    """
    Assign each sentence to a rough topic cluster.

    So here basically I use KMeans over sentence TF-IDF vectors. This gives the
    submodular objective a simple topic structure without needing a supervised
    model or hand-written labels.

    What I give this function:
    The TF-IDF sentence matrix and the number of sentences.

    What this function gives back:
    A numeric topic label for each sentence. These labels let the objective
    reward summaries that cover more than one theme instead of repeating the
    same theme three times.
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
        # If clustering fails for a strange document, I still want the
        # summarizer to finish. One topic makes topic diversity neutral instead
        # of letting a clustering issue crash the whole experiment.
        return np.zeros(sentence_count, dtype=int)


def build_section_labels(sentence_count):
    """
    Assign each sentence to a document section by position.

    Why:
    Long legal and UN documents often have structure. Even if I do not parse
    every article perfectly, position gives me a simple way to avoid selecting
    every sentence from the same region of the document.

    What I give this function:
    The number of sentences in the document.

    What this function gives back:
    A section label for each sentence, based on where the sentence appears in
    the document. This is a simple way to represent beginning, middle, and end
    coverage without manually reading every UN section heading.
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

    Objective:
    F(S) = coverage + topic diversity + section diversity

    The square roots are the diminishing returns part. Going from 0 to 1 in a
    topic helps more than going from 9 to 10 in that same topic.

    What I give this function:
    The current coverage values, topic masses, and section masses for the
    sentences already selected.

    What this function gives back:
    A small dictionary with the total objective value and its three pieces. I
    return the pieces separately because they help me explain whether the
    summary is improving through coverage, topic diversity, or section diversity.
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

    This is the heart of the greedy algorithm. For each candidate I ask:
    how much does the objective improve if I add this sentence to the current
    summary?

    What I give this function:
    One candidate sentence ID plus the current state of the summary objective.

    What this function gives back:
    A dictionary showing the candidate's total gain and where that gain came
    from. This is the exact place where the law of diminishing returns appears:
    repeated content can still help, but it helps less once similar content is
    already covered.
    """

    candidate_coverage = similarity_matrix[candidate_id]

    # Coverage uses "best similarity so far." If this candidate is similar to
    # something already covered, it adds less new value, which is the diminishing
    # returns idea in code.
    new_coverage_values = np.maximum(coverage_values, candidate_coverage)
    coverage_gain = float(np.sum(new_coverage_values - coverage_values))

    topic_id = topic_labels[candidate_id]
    section_id = section_labels[candidate_id]
    candidate_mass = max(float(sentence_centrality[candidate_id]), 0.000001)

    # The square root gives a bigger reward to the first sentence in a topic or
    # section than to later sentences from the same place.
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


def choose_best_candidate(
    remaining_sentence_ids,
    similarity_matrix,
    coverage_values,
    topic_labels,
    section_labels,
    topic_masses,
    section_masses,
    sentence_centrality,
):
    """
    Choose the remaining sentence with the largest marginal gain.

    Tie-breaking:
    If two sentences have almost the same gain, I choose the earlier sentence.
    This keeps the output deterministic and usually helps readability in policy
    documents.

    What I give this function:
    The remaining sentence IDs and the current objective state.

    What this function gives back:
    The best candidate's gain dictionary. This is the local greedy choice: at
    this moment, I pick the sentence that adds the most new value.
    """

    best_gain = None

    for candidate_id in remaining_sentence_ids:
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

        if best_gain is None:
            best_gain = candidate_gain
            continue

        if candidate_gain["total_gain"] > best_gain["total_gain"]:
            best_gain = candidate_gain
            continue

        same_gain = np.isclose(
            candidate_gain["total_gain"],
            best_gain["total_gain"],
            rtol=1e-12,
            atol=1e-12,
        )

        if same_gain and candidate_id < best_gain["candidate_id"]:
            best_gain = candidate_gain

    return best_gain


def run_greedy_submodular(sentences, summary_budget=DEFAULT_SUMMARY_SENTENCE_BUDGET):
    """
    Run greedy submodular summarization on one document.

    So here basically I start with an empty summary. Then I repeatedly add the
    sentence with the largest marginal gain until I reach the summary budget.

    Why greedy:
    Exact submodular maximization would require checking too many sentence
    combinations. Greedy is the standard practical baseline because it is simple,
    deterministic, and gives a strong approximation for monotone submodular
    objectives under a cardinality budget.

    What I give this function:
    A list of cleaned sentence candidates and a sentence budget, usually 3.

    What this function gives back:
    A result dictionary with the selected sentence IDs, the final summary in
    original document order, the similarity matrix, the objective value, and the
    step-by-step selection record. This is the main output I use for comparing
    quality, runtime, and memory against TextRank and lazy greedy.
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

    selected_sentence_ids = []
    remaining_sentence_ids = set(range(sentence_count))
    selection_steps = []
    max_steps = min(summary_budget, sentence_count)

    for step_number in range(1, max_steps + 1):
        best_gain = choose_best_candidate(
            remaining_sentence_ids=remaining_sentence_ids,
            similarity_matrix=similarity_matrix,
            coverage_values=coverage_values,
            topic_labels=topic_labels,
            section_labels=section_labels,
            topic_masses=topic_masses,
            section_masses=section_masses,
            sentence_centrality=sentence_centrality,
        )

        if best_gain is None:
            break

        candidate_id = best_gain["candidate_id"]

        selected_sentence_ids.append(candidate_id)
        remaining_sentence_ids.remove(candidate_id)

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

    return {
        "selected_sentence_ids": selected_sentence_ids,
        "summary_sentence_ids": summary_sentence_ids,
        "summary_sentences": summary_sentences,
        "selection_steps": selection_steps,
        "similarity_matrix": similarity_matrix,
        "objective_value": objective_value,
        "topic_count": topic_count,
        "section_count": section_count,
    }


def display_sentence_id(sentence_id):
    """
    Convert Python's zero-based sentence ID into a friendlier display ID.

    What I give this function:
    A Python sentence index, where the first sentence is 0.

    What this function gives back:
    A human-facing sentence number, where the first sentence is 1. This makes
    the terminal output easier to read in my report and presentation.
    """

    return sentence_id + 1


def guess_document_size_from_name(file_name):
    """
    Guess the project size group from the cleaned sentence file name.

    What I give this function:
    A file name such as Short_UN_Doc_EN_sentences.txt.

    What this function gives back:
    One of the project size labels: short, medium, long, very_long, or unknown.
    I use this label to group runtime and memory results by document size.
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
    Nothing directly. It uses the project folder constants defined at the top
    of the file.

    What this function gives back:
    A nested dictionary grouped by language and document size. This structure
    lets the experiment run in the same order for English and French documents.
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
    Either the same sentence or a shortened preview ending in "...". The actual
    algorithm still uses the full sentence, so this only protects readability in
    the terminal.
    """

    if len(sentence) <= max_length:
        return sentence

    return sentence[: max_length - 3].rstrip() + "..."


def print_input_sentences(sentences, max_sentences=MAX_SENTENCES_TO_DISPLAY):
    """
    Print a readable preview of the input sentence candidates.

    What I give this function:
    The full sentence list and the maximum number I want to show.

    What this function gives back:
    Nothing. Its job is presentation: it prints enough input sentences for me
    to inspect what the algorithm is ranking without flooding the terminal for
    very long documents.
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
    The result dictionary from the greedy summarizer.

    What this function gives back:
    Nothing. It prints the weights and structure counts so I can explain the
    objective before showing which sentences were selected.
    """

    print("\nSubmodular objective setup:")
    print(f"  Coverage weight: {COVERAGE_WEIGHT:.2f}")
    print(f"  Topic diversity weight: {TOPIC_DIVERSITY_WEIGHT:.2f}")
    print(f"  Section diversity weight: {SECTION_DIVERSITY_WEIGHT:.2f}")
    print(f"  Topic clusters: {result['topic_count']}")
    print(f"  Section groups: {result['section_count']}")


def print_selection_steps(result, max_steps=MAX_SELECTION_STEPS_TO_DISPLAY):
    """
    Print how the greedy algorithm built the summary.

    What I give this function:
    The result dictionary and a limit on how many steps to display.

    What this function gives back:
    Nothing. It prints the sentence chosen at each step and the gain values, so
    a reader can see the greedy decision-making process instead of only seeing
    the final summary.
    """

    print("\nGreedy selection steps:")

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
            + f"topic_id={step['topic_id']} "
            + f"section_id={step['section_id']}"
        )

    if len(result["selection_steps"]) > max_steps:
        hidden_count = len(result["selection_steps"]) - max_steps
        print(f"  ... {hidden_count} selection step(s) hidden from display ...")


def print_objective_value(result):
    """
    Print the final objective value after greedy selection.

    What I give this function:
    The result dictionary from one document run.

    What this function gives back:
    Nothing. It prints the final total value and the separate coverage, topic,
    and section values that explain why the summary scored the way it did.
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
    The result dictionary from the greedy summarizer.

    What this function gives back:
    Nothing. It prints both the selection order and the readable summary order,
    because greedy picks by gain but final summaries read better in source order.
    """

    selected_ids = [
        display_sentence_id(sentence_id)
        for sentence_id in result["selected_sentence_ids"]
    ]
    summary_ids = [
        display_sentence_id(sentence_id)
        for sentence_id in result["summary_sentence_ids"]
    ]

    print(f"\nSelected sentence IDs by greedy gain: {selected_ids}")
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
    A memory amount in bytes from tracemalloc.

    What this function gives back:
    A readable string in KB or MB. This makes the scalability results easier to
    understand for someone who does not normally read raw byte counts.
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
    The elapsed runtime in seconds and the peak memory in bytes.

    What this function gives back:
    Nothing. It prints the two main scalability measurements I need for the
    algorithm comparison.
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
    Run greedy submodular summarization on one cleaned sentence file.

    What I give this function:
    The language label, size group, sentence file path, and summary budget.

    What this function gives back:
    A compact result dictionary for the final experiment table. It also prints
    the detailed per-document run so I can inspect both the summary and the
    runtime/memory behavior.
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
    result = run_greedy_submodular(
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
    }

    return compact_result


def print_group_summary(language, size_group, document_results):
    """
    Print one compact summary for a language and size group.

    What I give this function:
    A language, a size group, and the document results in that group.

    What this function gives back:
    Nothing. It prints group-level averages and totals, which helps me compare
    short, medium, long, and very long files without reading every document run
    one at a time.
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

    print(f"  Documents processed: {len(document_results):,}")
    print(f"  Total sentences: {sum(sentence_counts):,}")
    print(f"  Average sentences/document: {np.mean(sentence_counts):.2f}")
    print(f"  Min sentences: {min(sentence_counts):,}")
    print(f"  Max sentences: {max(sentence_counts):,}")
    print(f"  Total runtime: {sum(runtimes):.6f} seconds")
    print(f"  Average runtime/document: {np.mean(runtimes):.6f} seconds")
    print(f"  Max peak memory: {format_memory(max(peak_memories))}")
    print(f"  Average objective value: {np.mean(objective_values):.6f}")


def print_final_project_summary(all_results):
    """
    Print one final summary across every actual document.

    What I give this function:
    The compact result dictionaries from all processed documents.

    What this function gives back:
    Nothing. It prints the final experiment overview across English and French,
    which is the version I can use directly when writing the report.
    """

    print("\n" + "=" * 78)
    print("FINAL GREEDY SUBMODULAR RUN SUMMARY")
    print("=" * 78)

    if not all_results:
        print("No documents were processed.")
        return

    runtimes = [result["runtime"] for result in all_results]
    peak_memories = [result["peak_memory"] for result in all_results]
    sentence_counts = [result["sentence_count"] for result in all_results]

    print(f"Documents processed: {len(all_results):,}")
    print(f"Total sentences considered: {sum(sentence_counts):,}")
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
        + f"{'Avg Obj':>12}"
    )
    print("  " + "-" * 80)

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

            print(
                "  "
                + f"{language:<10}"
                + f"{SIZE_LABELS[size_group]:<12}"
                + f"{len(group_results):>6,}"
                + f"{group_sentence_count:>12,}"
                + f"{group_runtime:>14.6f}"
                + f"{format_memory(group_max_memory):>14}"
                + f"{group_objective:>12.6f}"
            )


def main():
    """
    Run greedy submodular summarization on all cleaned English and French files.

    What I give this function:
    Nothing directly. It uses the project folder constants and the default
    summary budget.

    What this function gives back:
    Nothing. This is the script entry point: it finds files, runs the greedy
    submodular experiment, and prints the summaries and scalability tables.
    """

    grouped_files = find_actual_sentence_files()
    all_results = []

    print("\n" + "=" * 78)
    print("GREEDY SUBMODULAR SUMMARIZATION ON ACTUAL CLEANED DATA")
    print("=" * 78)
    print(f"Clean sentence folder: {CLEAN_SENTENCE_FOLDER}")
    print(f"Summary sentence budget: {DEFAULT_SUMMARY_SENTENCE_BUDGET}")
    print(
        "Objective: coverage plus topic and section diversity with diminishing "
        "returns."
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
