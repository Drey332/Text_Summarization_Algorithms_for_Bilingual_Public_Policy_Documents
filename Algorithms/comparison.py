"""
Detailed comparison script for my CUS 715 text summarization project.

This script is the place where I compare all three summarization algorithms
side by side:

1. TextRank
   A graph-based ranking algorithm. It builds G = (V, E), where each sentence is
   a vertex V and each nonzero sentence similarity is a weighted edge E.

2. Greedy submodular summarization
   An optimization algorithm. It builds a summary one sentence at a time by
   choosing the sentence with the largest marginal gain.

3. Lazy greedy submodular summarization
   The same submodular objective as regular greedy, but with a priority queue
   that avoids recomputing every marginal gain when the old cached gain is still
   enough to make the next choice.

Grosso modo, this script answers:
- Which algorithm is faster as document size grows?
- Which algorithm uses more memory?
- Do the algorithms choose similar sentences?
- Does lazy greedy preserve the same objective value as regular greedy?
- How much marginal-gain recomputation does lazy greedy save?
- Does English versus French change the actual measured runtime/memory?

What this script writes:
Data/Algorithm_Comparison/comparison_detailed.csv
Data/Algorithm_Comparison/comparison_group_summary.csv
Data/Algorithm_Comparison/comparison_document_overlap.csv
Data/Algorithm_Comparison/comparison_results.json
Data/Algorithm_Comparison/comparison_report.txt
Data/Algorithm_Comparison/Graphs/*.png

To run:
python3 Algorithms/comparison.py

If matplotlib is not installed, the CSV/JSON/text files are still created. The
graph images are skipped with a clear message.
"""

from collections import defaultdict
import csv
import json
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import statistics
import time
import tracemalloc
import warnings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS_FOLDER = PROJECT_ROOT / "Algorithms"
CLEAN_SENTENCE_FOLDER = PROJECT_ROOT / "Data" / "Clean_Sentences"
OUTPUT_FOLDER = PROJECT_ROOT / "Data" / "Algorithm_Comparison"
GRAPH_FOLDER = OUTPUT_FOLDER / "Graphs"

TEXT_RANK_PATH = ALGORITHMS_FOLDER / "TextRank" / "textrank.py"
GREEDY_PATH = ALGORITHMS_FOLDER / "Greedy Submodular" / "Greedy_submodular.py"
LAZY_GREEDY_PATH = ALGORITHMS_FOLDER / "Lazy Greedy" / "lazy_Greedy.py"

LANGUAGE_ORDER = ["English", "French"]
SIZE_ORDER = ["short", "medium", "long", "very_long"]
SIZE_LABELS = {
    "short": "Short",
    "medium": "Medium",
    "long": "Long",
    "very_long": "Very Long",
}

SUMMARY_SENTENCE_BUDGET = 3

# This avoids a noisy joblib warning on some macOS setups when KMeans tries to
# inspect physical CPU cores. It does not change the algorithm results.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores.*",
)


def load_python_module(module_name, module_path):
    """
    Load one algorithm file even though some folders have spaces in their names.

    Why this matters for the project:
    My three algorithms live in separate files and two of the folders have
    spaces in their names. A normal import would be awkward here. This helper
    lets the comparison script reuse the real TextRank, greedy, and lazy greedy
    code instead of copying functions into this file.

    How it fits into the pipeline:
    main() calls this first. After the modules are loaded, compare_one_document()
    can call run_textrank(), run_greedy_submodular(), and
    run_lazy_greedy_submodular() on the exact same sentence list.

    What I give this function:
    A module name I want to use internally and the path to the Python file.

    What this function gives back:
    The loaded Python module, so I can call functions like run_textrank() or
    run_lazy_greedy_submodular() without copying algorithm code into this file.
    """

    spec = spec_from_file_location(module_name, module_path)

    if spec is None or spec.loader is None:
        raise ImportError(f"I could not load this module: {module_path}")

    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def guess_document_size_from_name(file_name):
    """
    Guess the project size group from a cleaned sentence file name.

    Why this matters for the project:
    My experiment is organized around short, medium, long, and very long
    documents. I need that label so the final tables and graphs can show how
    runtime and memory change as input size grows.

    How it fits into the pipeline:
    find_sentence_files() uses this while building the document list. Later,
    build_group_summary() groups results by this size label.

    What I give this function:
    A file name such as Medium_UN_DOC_EN2_sentences.txt.

    What this function gives back:
    The size group label used in my project tables and graph labels.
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


def find_sentence_files():
    """
    Find the cleaned sentence files used by all three algorithms.

    Why this matters for the project:
    A fair comparison means TextRank, greedy submodular, and lazy greedy must
    read the same cleaned sentence candidates. This function is the shared
    starting point for the whole comparison.

    How it fits into the pipeline:
    main() calls this once, then compare_one_document() runs all algorithms on
    each file it returns.

    What I give this function:
    Nothing directly. It uses Data/Clean_Sentences.

    What this function gives back:
    A list of dictionaries. Each dictionary describes one sentence file with its
    language, size group, and path.
    """

    sentence_files = []

    for language in LANGUAGE_ORDER:
        language_folder = CLEAN_SENTENCE_FOLDER / language

        if not language_folder.exists():
            continue

        for sentence_file in sorted(language_folder.glob("*_sentences.txt")):
            sentence_files.append(
                {
                    "language": language,
                    "size_group": guess_document_size_from_name(sentence_file.name),
                    "sentence_file": sentence_file,
                }
            )

    return sentence_files


def load_sentences(sentence_file):
    """
    Load one cleaned sentence file.

    Why this matters for the project:
    The algorithms are extractive, so the sentence list is the actual candidate
    pool they choose from. If the list changes between algorithms, the comparison
    would not be fair.

    How it fits into the pipeline:
    compare_one_document() calls this once per document, then gives the same
    sentence list to all three algorithms.

    What I give this function:
    A path to one *_sentences.txt file.

    What this function gives back:
    A list of readable sentence candidates.
    """

    sentences = []

    for line in sentence_file.read_text(encoding="utf-8", errors="replace").splitlines():
        sentence = line.strip()

        if sentence:
            sentences.append(sentence)

    return sentences


def measure_algorithm(function, *args, **kwargs):
    """
    Run one algorithm function while measuring runtime and peak memory.

    Why this matters for the project:
    One of my main research questions is how the algorithms trade off runtime
    and memory as document size grows. This wrapper makes sure every algorithm
    is measured the same way.

    How it fits into the pipeline:
    compare_one_document() uses this wrapper around each algorithm call. That
    gives me the result, time, and memory for the detailed CSV and graphs.

    What I give this function:
    The algorithm function and its arguments.

    What this function gives back:
    The algorithm result, runtime in seconds, and peak memory in bytes.
    """

    tracemalloc.start()
    start_time = time.perf_counter()

    result = function(*args, **kwargs)

    runtime = time.perf_counter() - start_time
    _current_memory, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return result, runtime, peak_memory


def safe_mean(values):
    """
    Compute an average while ignoring missing values.

    Why this matters for the project:
    Not every algorithm has every metric. TextRank has graph density, while the
    submodular algorithms have objective values. This helper lets one grouping
    function average the metrics that exist without crashing on missing ones.

    How it fits into the pipeline:
    build_group_summary() uses this when it creates the report-ready grouped
    table.

    What I give this function:
    A list that may contain numbers or None values.

    What this function gives back:
    The average of the real numbers, or None if there are no real numbers.
    """

    clean_values = [value for value in values if value is not None]

    if not clean_values:
        return None

    return statistics.mean(clean_values)


def safe_ratio(numerator, denominator):
    """
    Divide two numbers without crashing on zero.

    Why this matters for the project:
    I use ratios to explain lazy greedy savings. If a document has no candidates
    or no estimated gain checks, I do not want the entire comparison script to
    fail because of division by zero.

    How it fits into the pipeline:
    compare_one_document() uses this to compute the percentage of gain
    calculations saved by lazy greedy.

    What I give this function:
    A numerator and denominator.

    What this function gives back:
    numerator / denominator, or None if the denominator is zero.
    """

    if denominator == 0:
        return None

    return numerator / denominator


def format_memory(amount_in_bytes):
    """
    Format memory in a readable unit.

    Why this matters for the project:
    Raw byte counts are hard to interpret in a final report. KB and MB make it
    easier to explain why very long TextRank documents are memory-heavy.

    How it fits into the pipeline:
    Row-building functions and terminal output use this so CSV files keep exact
    byte counts while the report also has readable memory labels.

    What I give this function:
    A memory value in bytes.

    What this function gives back:
    A readable KB or MB string for terminal and report output.
    """

    amount_in_kb = amount_in_bytes / 1024

    if amount_in_kb < 1024:
        return f"{amount_in_kb:.2f} KB"

    amount_in_mb = amount_in_kb / 1024
    return f"{amount_in_mb:.2f} MB"


def ids_to_text(sentence_ids):
    """
    Convert sentence ID lists into a compact string for CSV files.

    Why this matters for the project:
    The selected sentence IDs are important evidence. They show whether
    TextRank, greedy, and lazy greedy chose the same or different sentences.

    How it fits into the pipeline:
    make_text_rank_row(), make_submodular_row(), and compare_one_document() use
    this when writing selected IDs to CSV and JSON.

    What I give this function:
    A list of zero-based sentence IDs.

    What this function gives back:
    A comma-separated string using human-facing one-based sentence IDs.
    """

    return ",".join(str(sentence_id + 1) for sentence_id in sentence_ids)


def jaccard_overlap(first_ids, second_ids):
    """
    Measure how similar two selected sentence sets are.

    Why this matters for the project:
    Runtime and memory are not the whole story. I also need to know whether the
    algorithms choose the same content. Jaccard overlap gives a simple numeric
    way to compare selected sentence sets.

    How it fits into the pipeline:
    compare_one_document() uses this for TextRank-vs-greedy, TextRank-vs-lazy,
    and greedy-vs-lazy overlap.

    What I give this function:
    Two lists of selected sentence IDs.

    What this function gives back:
    A Jaccard score from 0 to 1. A score of 1 means the two algorithms selected
    the same sentence set, even if the selection order was different.
    """

    first_set = set(first_ids)
    second_set = set(second_ids)
    union = first_set | second_set

    if not union:
        return 1.0

    return len(first_set & second_set) / len(union)


def regular_greedy_gain_check_estimate(sentence_count, summary_budget):
    """
    Estimate how many gain checks regular greedy performs.

    Why this matters for the project:
    Lazy greedy is supposed to save repeated marginal-gain calculations. To
    explain that saving, I need a regular greedy baseline count for comparison.

    How it fits into the pipeline:
    compare_one_document() compares this estimate against the actual lazy greedy
    gain-computation count.

    What I give this function:
    The number of sentence candidates and the summary budget.

    What this function gives back:
    The number of candidate gain checks in regular greedy's selection loop.
    """

    max_steps = min(summary_budget, sentence_count)
    return sum(sentence_count - step for step in range(max_steps))


def make_text_rank_row(file_info, sentence_count, result, runtime, peak_memory):
    """
    Build one CSV/JSON row for a TextRank document run.

    Why this matters for the project:
    TextRank produces graph metrics instead of a submodular objective value.
    This row keeps those TextRank-specific details, like graph density and
    average similarity, in the same table as runtime and memory.

    How it fits into the pipeline:
    compare_one_document() calls this after running TextRank. The returned row
    becomes part of comparison_detailed.csv and comparison_results.json.

    What I give this function:
    File metadata, sentence count, TextRank result, runtime, and memory.

    What this function gives back:
    A flat dictionary that can be written to CSV or JSON.
    """

    graph_metrics = result["graph_metrics"]

    return {
        "algorithm": "TextRank",
        "language": file_info["language"],
        "size_group": file_info["size_group"],
        "size_label": SIZE_LABELS.get(file_info["size_group"], file_info["size_group"]),
        "file_name": file_info["sentence_file"].name,
        "sentence_count": sentence_count,
        "runtime_seconds": runtime,
        "peak_memory_bytes": peak_memory,
        "peak_memory_readable": format_memory(peak_memory),
        "selected_sentence_ids": ids_to_text(result["selected_sentence_ids"]),
        "summary_sentence_ids": ids_to_text(result["summary_sentence_ids"]),
        "objective_total": None,
        "coverage_value": None,
        "topic_diversity_value": None,
        "section_diversity_value": None,
        "graph_density": graph_metrics["graph_density"],
        "average_nonzero_similarity": graph_metrics["average_nonzero_similarity"],
        "nonzero_edges": graph_metrics["nonzero_edges"],
        "possible_edges": graph_metrics["possible_edges"],
        "topic_count": None,
        "section_count": None,
        "lazy_total_gain_computations": None,
        "lazy_recomputations": None,
        "lazy_heap_pops": None,
        "lazy_skip_count": None,
    }


def make_submodular_row(algorithm_name, file_info, sentence_count, result, runtime, peak_memory):
    """
    Build one CSV/JSON row for greedy or lazy greedy.

    Why this matters for the project:
    Greedy and lazy greedy share the same submodular objective. This row records
    the objective pieces, selected sentences, runtime, and memory so I can check
    whether lazy greedy preserves greedy quality while reducing computation.

    How it fits into the pipeline:
    compare_one_document() calls this for both submodular algorithms. Lazy greedy
    rows also include heap and recomputation metrics when available.

    What I give this function:
    The algorithm name, file metadata, sentence count, result, runtime, and
    memory.

    What this function gives back:
    A flat metrics dictionary for CSV/JSON output.
    """

    objective_value = result["objective_value"]
    lazy_stats = result.get("lazy_stats", {})

    return {
        "algorithm": algorithm_name,
        "language": file_info["language"],
        "size_group": file_info["size_group"],
        "size_label": SIZE_LABELS.get(file_info["size_group"], file_info["size_group"]),
        "file_name": file_info["sentence_file"].name,
        "sentence_count": sentence_count,
        "runtime_seconds": runtime,
        "peak_memory_bytes": peak_memory,
        "peak_memory_readable": format_memory(peak_memory),
        "selected_sentence_ids": ids_to_text(result["selected_sentence_ids"]),
        "summary_sentence_ids": ids_to_text(result["summary_sentence_ids"]),
        "objective_total": objective_value["total_value"],
        "coverage_value": objective_value["coverage_value"],
        "topic_diversity_value": objective_value["topic_diversity_value"],
        "section_diversity_value": objective_value["section_diversity_value"],
        "graph_density": None,
        "average_nonzero_similarity": None,
        "nonzero_edges": None,
        "possible_edges": None,
        "topic_count": result["topic_count"],
        "section_count": result["section_count"],
        "lazy_total_gain_computations": lazy_stats.get("total_gain_computation_count"),
        "lazy_recomputations": lazy_stats.get("lazy_recomputation_count"),
        "lazy_heap_pops": lazy_stats.get("heap_pop_count"),
        "lazy_skip_count": lazy_stats.get("lazy_skip_count"),
    }


def compare_one_document(file_info, modules):
    """
    Run all three algorithms on one document and compare their outputs.

    Why this matters for the project:
    This is the core fairness function. For one document, it gives TextRank,
    greedy submodular, and lazy greedy the same sentence candidates and the same
    summary budget. That way differences in runtime, memory, or selected
    sentences come from the algorithms, not from different inputs.

    How it fits into the pipeline:
    main() calls this once for every cleaned sentence file. This function creates
    the detailed per-algorithm rows, the document-level overlap row, and the
    readable summary examples.

    What I give this function:
    One file metadata dictionary and the loaded algorithm modules.

    What this function gives back:
    Detailed algorithm rows, one document-level comparison row, and the selected
    summaries from each algorithm.
    """

    sentences = load_sentences(file_info["sentence_file"])
    sentence_count = len(sentences)

    text_rank_result, text_rank_runtime, text_rank_memory = measure_algorithm(
        modules["textrank"].run_textrank,
        sentences,
        top_k=SUMMARY_SENTENCE_BUDGET,
    )
    greedy_result, greedy_runtime, greedy_memory = measure_algorithm(
        modules["greedy"].run_greedy_submodular,
        sentences,
        summary_budget=SUMMARY_SENTENCE_BUDGET,
    )
    lazy_result, lazy_runtime, lazy_memory = measure_algorithm(
        modules["lazy"].run_lazy_greedy_submodular,
        sentences,
        summary_budget=SUMMARY_SENTENCE_BUDGET,
    )

    detailed_rows = [
        make_text_rank_row(
            file_info=file_info,
            sentence_count=sentence_count,
            result=text_rank_result,
            runtime=text_rank_runtime,
            peak_memory=text_rank_memory,
        ),
        make_submodular_row(
            algorithm_name="Greedy Submodular",
            file_info=file_info,
            sentence_count=sentence_count,
            result=greedy_result,
            runtime=greedy_runtime,
            peak_memory=greedy_memory,
        ),
        make_submodular_row(
            algorithm_name="Lazy Greedy",
            file_info=file_info,
            sentence_count=sentence_count,
            result=lazy_result,
            runtime=lazy_runtime,
            peak_memory=lazy_memory,
        ),
    ]

    greedy_lazy_same_ids = (
        greedy_result["selected_sentence_ids"] == lazy_result["selected_sentence_ids"]
    )
    greedy_lazy_objective_difference = abs(
        greedy_result["objective_value"]["total_value"]
        - lazy_result["objective_value"]["total_value"]
    )

    regular_gain_estimate = regular_greedy_gain_check_estimate(
        sentence_count,
        SUMMARY_SENTENCE_BUDGET,
    )
    lazy_gain_calculations = lazy_result["lazy_stats"]["total_gain_computation_count"]
    lazy_saved_gain_calculations = regular_gain_estimate - lazy_gain_calculations
    lazy_saved_percent = safe_ratio(lazy_saved_gain_calculations, regular_gain_estimate)

    comparison_row = {
        "language": file_info["language"],
        "size_group": file_info["size_group"],
        "size_label": SIZE_LABELS.get(file_info["size_group"], file_info["size_group"]),
        "file_name": file_info["sentence_file"].name,
        "sentence_count": sentence_count,
        "textrank_runtime_seconds": text_rank_runtime,
        "greedy_runtime_seconds": greedy_runtime,
        "lazy_runtime_seconds": lazy_runtime,
        "textrank_peak_memory_bytes": text_rank_memory,
        "greedy_peak_memory_bytes": greedy_memory,
        "lazy_peak_memory_bytes": lazy_memory,
        "textrank_vs_greedy_overlap": jaccard_overlap(
            text_rank_result["selected_sentence_ids"],
            greedy_result["selected_sentence_ids"],
        ),
        "textrank_vs_lazy_overlap": jaccard_overlap(
            text_rank_result["selected_sentence_ids"],
            lazy_result["selected_sentence_ids"],
        ),
        "greedy_vs_lazy_overlap": jaccard_overlap(
            greedy_result["selected_sentence_ids"],
            lazy_result["selected_sentence_ids"],
        ),
        "greedy_lazy_same_ids": greedy_lazy_same_ids,
        "greedy_lazy_objective_difference": greedy_lazy_objective_difference,
        "regular_greedy_gain_check_estimate": regular_gain_estimate,
        "lazy_gain_calculations": lazy_gain_calculations,
        "lazy_saved_gain_calculations": lazy_saved_gain_calculations,
        "lazy_saved_gain_percent": lazy_saved_percent,
        "textrank_selected_sentence_ids": ids_to_text(
            text_rank_result["selected_sentence_ids"]
        ),
        "greedy_selected_sentence_ids": ids_to_text(
            greedy_result["selected_sentence_ids"]
        ),
        "lazy_selected_sentence_ids": ids_to_text(
            lazy_result["selected_sentence_ids"]
        ),
    }

    summary_examples = {
        "language": file_info["language"],
        "size_group": file_info["size_group"],
        "file_name": file_info["sentence_file"].name,
        "TextRank": text_rank_result["summary_sentences"],
        "Greedy Submodular": greedy_result["summary_sentences"],
        "Lazy Greedy": lazy_result["summary_sentences"],
    }

    return detailed_rows, comparison_row, summary_examples


def build_group_summary(detailed_rows):
    """
    Aggregate detailed rows by algorithm, language, and size.

    Why this matters for the project:
    The raw comparison has one row per algorithm per document. That is useful,
    but my final report also needs grouped results like "English Very Long
    TextRank" or "French Medium Lazy Greedy." This function turns many document
    runs into the compact table that supports the scalability argument.

    How it fits into the pipeline:
    main() calls this after all documents are processed. The result feeds the
    terminal table, group-summary CSV, text report, and several graphs.

    What I give this function:
    One row per algorithm per document.

    What this function gives back:
    A grouped table with totals and averages for runtime, memory, sentence
    count, objective values, TextRank graph metrics, and lazy-greedy counts.
    """

    grouped_rows = defaultdict(list)

    for row in detailed_rows:
        key = (row["algorithm"], row["language"], row["size_group"])
        grouped_rows[key].append(row)

    summary_rows = []

    for algorithm in ["TextRank", "Greedy Submodular", "Lazy Greedy"]:
        for language in LANGUAGE_ORDER:
            for size_group in SIZE_ORDER:
                rows = grouped_rows.get((algorithm, language, size_group), [])

                if not rows:
                    continue

                runtimes = [row["runtime_seconds"] for row in rows]
                memories = [row["peak_memory_bytes"] for row in rows]
                sentence_counts = [row["sentence_count"] for row in rows]

                summary_rows.append(
                    {
                        "algorithm": algorithm,
                        "language": language,
                        "size_group": size_group,
                        "size_label": SIZE_LABELS[size_group],
                        "documents": len(rows),
                        "total_sentences": sum(sentence_counts),
                        "average_sentences": safe_mean(sentence_counts),
                        "total_runtime_seconds": sum(runtimes),
                        "average_runtime_seconds": safe_mean(runtimes),
                        "max_peak_memory_bytes": max(memories),
                        "max_peak_memory_readable": format_memory(max(memories)),
                        "average_objective": safe_mean(
                            [row["objective_total"] for row in rows]
                        ),
                        "average_graph_density": safe_mean(
                            [row["graph_density"] for row in rows]
                        ),
                        "average_nonzero_similarity": safe_mean(
                            [row["average_nonzero_similarity"] for row in rows]
                        ),
                        "total_lazy_gain_computations": sum(
                            row["lazy_total_gain_computations"] or 0
                            for row in rows
                        ),
                        "total_lazy_recomputations": sum(
                            row["lazy_recomputations"] or 0
                            for row in rows
                        ),
                    }
                )

    return summary_rows


def write_csv(path, rows):
    """
    Write dictionaries to a CSV file.

    Why this matters for the project:
    CSV files let me open the comparison results in Excel, Numbers, Google
    Sheets, or a plotting tool. This makes the experiment easier to inspect
    outside the terminal.

    How it fits into the pipeline:
    main() uses this for detailed algorithm rows, grouped summary rows, and
    document-level overlap rows.

    What I give this function:
    An output path and a list of dictionaries.

    What this function gives back:
    Nothing. It writes a CSV file if there are rows.
    """

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    """
    Write comparison data to JSON.

    Why this matters for the project:
    JSON keeps the full structured results in one file. If I later want another
    script, table, or visualization, I can reload the data without rerunning all
    three algorithms.

    How it fits into the pipeline:
    main() writes comparison_results.json after all rows are created.

    What I give this function:
    An output path and JSON-serializable data.

    What this function gives back:
    Nothing. It writes a readable JSON file.
    """

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_summary_examples(path, summary_examples):
    """
    Write selected summary examples to a text file.

    Why this matters for the project:
    Numbers tell me about runtime, memory, overlap, and objective values, but I
    still need to inspect the actual summaries. This file lets me read what each
    algorithm selected for each document.

    How it fits into the pipeline:
    compare_one_document() collects the selected summaries, and main() saves
    them here as summary_examples.txt.

    What I give this function:
    A path and the selected summaries from each algorithm.

    What this function gives back:
    Nothing. It writes a human-readable text file.
    """

    lines = []

    for example in summary_examples:
        lines.append("=" * 78)
        lines.append(
            f"{example['language']} | {example['size_group']} | {example['file_name']}"
        )

        for algorithm in ["TextRank", "Greedy Submodular", "Lazy Greedy"]:
            lines.append("")
            lines.append(algorithm)
            lines.append("-" * len(algorithm))

            if not example[algorithm]:
                lines.append("Empty summary.")
                continue

            for sentence in example[algorithm]:
                lines.append(f"- {sentence}")

        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def try_load_matplotlib():
    """
    Load matplotlib only when graph generation is available.

    Why this matters for the project:
    Graphs are useful for the final report and presentation, but the comparison
    data should still be generated even if matplotlib is not installed yet.

    How it fits into the pipeline:
    generate_graphs() calls this first. If matplotlib loads, the script creates
    PNG files. If not, the script still writes CSV, JSON, and text results.

    What I give this function:
    Nothing.

    What this function gives back:
    matplotlib.pyplot, or None if matplotlib is not installed.
    """

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    return plt


def plot_runtime_vs_sentences(plt, detailed_rows):
    """
    Create a graph of runtime versus sentence count.

    Why this matters for the project:
    My first major comparison is scalability. This graph visually shows whether
    runtime grows slowly or sharply as the number of candidate sentences grows.

    How it fits into the pipeline:
    generate_graphs() calls this after all algorithms have been measured. The
    output PNG can go directly into the report or presentation.

    What I give this function:
    matplotlib and the detailed metrics rows.

    What this function gives back:
    Nothing. It saves a PNG graph.
    """

    plt.figure(figsize=(10, 6))

    for algorithm in ["TextRank", "Greedy Submodular", "Lazy Greedy"]:
        rows = [row for row in detailed_rows if row["algorithm"] == algorithm]
        rows = sorted(rows, key=lambda row: row["sentence_count"])
        plt.plot(
            [row["sentence_count"] for row in rows],
            [row["runtime_seconds"] for row in rows],
            marker="o",
            label=algorithm,
        )

    plt.title("Runtime vs Sentence Count")
    plt.xlabel("Sentence candidates")
    plt.ylabel("Runtime (seconds)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "runtime_vs_sentence_count.png", dpi=200)
    plt.close()


def plot_memory_vs_sentences(plt, detailed_rows):
    """
    Create a graph of peak memory versus sentence count.

    Why this matters for the project:
    TextRank, greedy, and lazy greedy all rely on sentence similarity matrices,
    so memory is a key part of the comparison. This graph helps show which
    algorithm becomes memory-heavy on long documents.

    How it fits into the pipeline:
    generate_graphs() saves this after the detailed rows are collected.

    What I give this function:
    matplotlib and the detailed metrics rows.

    What this function gives back:
    Nothing. It saves a PNG graph.
    """

    plt.figure(figsize=(10, 6))

    for algorithm in ["TextRank", "Greedy Submodular", "Lazy Greedy"]:
        rows = [row for row in detailed_rows if row["algorithm"] == algorithm]
        rows = sorted(rows, key=lambda row: row["sentence_count"])
        plt.plot(
            [row["sentence_count"] for row in rows],
            [row["peak_memory_bytes"] / (1024 * 1024) for row in rows],
            marker="o",
            label=algorithm,
        )

    plt.title("Peak Memory vs Sentence Count")
    plt.xlabel("Sentence candidates")
    plt.ylabel("Peak memory (MB)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "memory_vs_sentence_count.png", dpi=200)
    plt.close()


def plot_group_runtime(plt, group_rows):
    """
    Create a grouped runtime bar chart by size.

    Why this matters for the project:
    The runtime-vs-sentences graph is detailed, but the final report also needs
    a clean grouped view by language and size. This chart lets me compare short,
    medium, long, and very long groups at a glance.

    How it fits into the pipeline:
    generate_graphs() calls this using the grouped summary table from
    build_group_summary().

    What I give this function:
    matplotlib and group summary rows.

    What this function gives back:
    Nothing. It saves a PNG graph.
    """

    algorithms = ["TextRank", "Greedy Submodular", "Lazy Greedy"]
    labels = []
    x_positions = []
    current_position = 0
    width = 0.25

    plt.figure(figsize=(12, 6))

    for language in LANGUAGE_ORDER:
        for size_group in SIZE_ORDER:
            labels.append(f"{language}\n{SIZE_LABELS[size_group]}")
            x_positions.append(current_position)
            current_position += 1

    for offset, algorithm in enumerate(algorithms):
        values = []

        for language in LANGUAGE_ORDER:
            for size_group in SIZE_ORDER:
                match = [
                    row
                    for row in group_rows
                    if row["algorithm"] == algorithm
                    and row["language"] == language
                    and row["size_group"] == size_group
                ]
                values.append(match[0]["total_runtime_seconds"] if match else 0)

        shifted_positions = [
            position + (offset - 1) * width
            for position in x_positions
        ]
        plt.bar(shifted_positions, values, width=width, label=algorithm)

    plt.title("Total Runtime by Language and Size")
    plt.xlabel("Language and size group")
    plt.ylabel("Total runtime (seconds)")
    plt.xticks(x_positions, labels)
    plt.legend()
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "runtime_by_language_size.png", dpi=200)
    plt.close()


def plot_objective_by_size(plt, group_rows):
    """
    Create an objective-value chart for greedy and lazy greedy.

    Why this matters for the project:
    TextRank and submodular methods do not share the same score, but greedy and
    lazy greedy do. This graph checks that their average objective values match
    across language and size groups.

    How it fits into the pipeline:
    generate_graphs() calls this after grouping the submodular results.

    What I give this function:
    matplotlib and group summary rows.

    What this function gives back:
    Nothing. It saves a PNG graph.
    """

    plt.figure(figsize=(10, 6))

    for algorithm in ["Greedy Submodular", "Lazy Greedy"]:
        x_labels = []
        values = []

        for language in LANGUAGE_ORDER:
            for size_group in SIZE_ORDER:
                match = [
                    row
                    for row in group_rows
                    if row["algorithm"] == algorithm
                    and row["language"] == language
                    and row["size_group"] == size_group
                ]

                if match:
                    x_labels.append(f"{language} {SIZE_LABELS[size_group]}")
                    values.append(match[0]["average_objective"])

        plt.plot(x_labels, values, marker="o", label=algorithm)

    plt.title("Average Submodular Objective by Size")
    plt.xlabel("Language and size group")
    plt.ylabel("Average objective value")
    plt.xticks(rotation=35, ha="right")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "submodular_objective_by_size.png", dpi=200)
    plt.close()


def plot_textrank_graph_metrics(plt, group_rows):
    """
    Create a TextRank graph metric chart.

    Why this matters for the project:
    TextRank's behavior depends on the sentence graph. Density and average
    similarity help explain why long policy documents can become expensive or
    produce highly connected graphs.

    How it fits into the pipeline:
    generate_graphs() calls this using TextRank rows from the grouped summary.

    What I give this function:
    matplotlib and group summary rows.

    What this function gives back:
    Nothing. It saves a PNG graph.
    """

    text_rank_rows = [
        row for row in group_rows if row["algorithm"] == "TextRank"
    ]
    labels = [
        f"{row['language']} {row['size_label']}"
        for row in text_rank_rows
    ]

    plt.figure(figsize=(10, 6))
    plt.plot(
        labels,
        [row["average_graph_density"] for row in text_rank_rows],
        marker="o",
        label="Avg density",
    )
    plt.plot(
        labels,
        [row["average_nonzero_similarity"] for row in text_rank_rows],
        marker="o",
        label="Avg nonzero similarity",
    )
    plt.title("TextRank Graph Density and Similarity")
    plt.xlabel("Language and size group")
    plt.ylabel("Metric value")
    plt.xticks(rotation=35, ha="right")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "textrank_graph_metrics.png", dpi=200)
    plt.close()


def plot_lazy_gain_savings(plt, comparison_rows):
    """
    Create a chart showing lazy greedy gain-computation savings.

    Why this matters for the project:
    Lazy greedy's main claim is not that it changes the objective; it should
    reduce repeated marginal-gain work. This chart compares the estimated
    regular greedy gain checks against lazy greedy's actual gain computations.

    How it fits into the pipeline:
    generate_graphs() calls this using the document-level comparison rows.

    What I give this function:
    matplotlib and document comparison rows.

    What this function gives back:
    Nothing. It saves a PNG graph.
    """

    sorted_rows = sorted(
        comparison_rows,
        key=lambda row: row["sentence_count"],
    )

    labels = [
        f"{row['language'][0]}-{row['size_label']}\n{row['sentence_count']} sents"
        for row in sorted_rows
    ]

    plt.figure(figsize=(12, 6))
    plt.bar(
        labels,
        [row["regular_greedy_gain_check_estimate"] for row in sorted_rows],
        label="Regular greedy estimated checks",
        alpha=0.7,
    )
    plt.bar(
        labels,
        [row["lazy_gain_calculations"] for row in sorted_rows],
        label="Lazy greedy actual checks",
        alpha=0.7,
    )
    plt.title("Regular Greedy vs Lazy Greedy Gain Checks")
    plt.xlabel("Document")
    plt.ylabel("Gain computations")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(GRAPH_FOLDER / "lazy_gain_savings.png", dpi=200)
    plt.close()


def generate_graphs(detailed_rows, group_rows, comparison_rows):
    """
    Generate all comparison graphs when matplotlib is installed.

    Why this matters for the project:
    The final report and PowerPoint need visuals, not only terminal tables.
    This function centralizes graph creation so every graph is generated from
    the same measured results.

    How it fits into the pipeline:
    main() calls this after CSV-ready rows are built. It saves graph PNGs into
    Data/Algorithm_Comparison/Graphs.

    What I give this function:
    Detailed rows, group rows, and document comparison rows.

    What this function gives back:
    A list of graph file paths that were created.
    """

    plt = try_load_matplotlib()

    if plt is None:
        print("matplotlib is not installed, so I skipped PNG graph generation.")
        return []

    GRAPH_FOLDER.mkdir(parents=True, exist_ok=True)

    plot_runtime_vs_sentences(plt, detailed_rows)
    plot_memory_vs_sentences(plt, detailed_rows)
    plot_group_runtime(plt, group_rows)
    plot_objective_by_size(plt, group_rows)
    plot_textrank_graph_metrics(plt, group_rows)
    plot_lazy_gain_savings(plt, comparison_rows)

    return sorted(GRAPH_FOLDER.glob("*.png"))


def build_report(detailed_rows, group_rows, comparison_rows, graph_paths):
    """
    Build a plain-English comparison report.

    Why this matters for the project:
    The CSV and JSON files are detailed, but they are not easy to read quickly.
    This function turns the most important findings into a short written report:
    total runtime, peak memory, greedy/lazy agreement, TextRank-vs-greedy
    overlap, and lazy greedy savings.

    How it fits into the pipeline:
    main() calls this near the end and saves the result as
    comparison_report.txt. That file is meant to be a starting point for the
    final written analysis.

    What I give this function:
    All comparison metrics and generated graph paths.

    What this function gives back:
    A report string that can be saved as comparison_report.txt.
    """

    total_documents = len(comparison_rows)
    total_sentences = sum(row["sentence_count"] for row in comparison_rows)

    runtime_by_algorithm = {}
    memory_by_algorithm = {}

    for algorithm in ["TextRank", "Greedy Submodular", "Lazy Greedy"]:
        rows = [row for row in detailed_rows if row["algorithm"] == algorithm]
        runtime_by_algorithm[algorithm] = sum(row["runtime_seconds"] for row in rows)
        memory_by_algorithm[algorithm] = max(row["peak_memory_bytes"] for row in rows)

    fastest_algorithm = min(runtime_by_algorithm, key=runtime_by_algorithm.get)
    highest_memory_algorithm = max(memory_by_algorithm, key=memory_by_algorithm.get)

    greedy_lazy_mismatches = [
        row for row in comparison_rows if not row["greedy_lazy_same_ids"]
    ]
    average_textrank_greedy_overlap = safe_mean(
        [row["textrank_vs_greedy_overlap"] for row in comparison_rows]
    )
    average_lazy_savings = safe_mean(
        [row["lazy_saved_gain_percent"] for row in comparison_rows]
    )

    lines = [
        "ALGORITHM COMPARISON REPORT",
        "=" * 78,
        "",
        f"Documents compared: {total_documents}",
        f"Total sentence candidates: {total_sentences:,}",
        f"Summary sentence budget: {SUMMARY_SENTENCE_BUDGET}",
        "",
        "Runtime totals:",
    ]

    for algorithm, runtime in runtime_by_algorithm.items():
        lines.append(f"- {algorithm}: {runtime:.6f} seconds")

    lines.extend(
        [
            "",
            "Peak memory by algorithm:",
        ]
    )

    for algorithm, memory in memory_by_algorithm.items():
        lines.append(f"- {algorithm}: {format_memory(memory)}")

    lines.extend(
        [
            "",
            f"Fastest total runtime in this run: {fastest_algorithm}.",
            f"Highest peak memory in this run: {highest_memory_algorithm}.",
            "",
            "Key interpretation:",
            (
                "- TextRank is graph-based, so it is strongly affected by the "
                "n x n sentence similarity matrix and dense graph structure."
            ),
            (
                "- Greedy submodular and lazy greedy use the same coverage, "
                "topic diversity, and section diversity objective."
            ),
            (
                "- Lazy greedy should match regular greedy's selected sentences "
                "when the lazy priority-queue logic is working correctly."
            ),
            (
                f"- Greedy/lazy mismatched documents: {len(greedy_lazy_mismatches)}."
            ),
            (
                "- Average TextRank vs greedy selected-sentence overlap: "
                f"{average_textrank_greedy_overlap:.3f}."
            ),
            (
                "- Average lazy greedy gain-computation savings versus the "
                f"regular greedy estimate: {average_lazy_savings:.1%}."
                if average_lazy_savings is not None
                else "- Lazy greedy savings could not be computed."
            ),
            "",
            "Generated graphs:",
        ]
    )

    if graph_paths:
        for graph_path in graph_paths:
            lines.append(f"- {graph_path}")
    else:
        lines.append("- No PNG graphs were generated.")

    return "\n".join(lines)


def print_group_summary_to_terminal(group_rows):
    """
    Print the compact algorithm comparison table in the terminal.

    Why this matters for the project:
    After the script runs, I need a quick screen-level answer to the main
    experiment question: how do TextRank, greedy submodular, and lazy greedy
    behave across English/French and short/medium/long/very long documents?
    This terminal table is the quick view before opening the CSV files or
    graphs.

    What I mean by "compact comparison table":
    Each row is one algorithm-language-size group, such as "TextRank, French,
    Very Long." The columns show how many documents were included, how many
    sentence candidates were processed, total runtime, maximum memory, and
    average submodular objective when that metric applies.

    How it fits into the pipeline:
    build_group_summary() creates group_rows first. This function only prints
    those grouped results in a readable way so I can inspect the experiment
    immediately in the terminal.

    What I give this function:
    Group summary rows created by build_group_summary().

    What this function gives back:
    Nothing. It prints the high-level comparison table, while the same grouped
    data is also saved to comparison_group_summary.csv.
    """

    print("\n" + "=" * 100)
    print("COMPACT ALGORITHM COMPARISON")
    print("=" * 100)
    print(
        "  "
        + f"{'Algorithm':<20}"
        + f"{'Language':<10}"
        + f"{'Size':<12}"
        + f"{'Docs':>6}"
        + f"{'Sentences':>12}"
        + f"{'Runtime(s)':>14}"
        + f"{'Max Memory':>14}"
        + f"{'Avg Obj':>12}"
    )
    print("  " + "-" * 98)

    for row in group_rows:
        average_objective = row["average_objective"]
        objective_text = "" if average_objective is None else f"{average_objective:.6f}"

        print(
            "  "
            + f"{row['algorithm']:<20}"
            + f"{row['language']:<10}"
            + f"{row['size_label']:<12}"
            + f"{row['documents']:>6,}"
            + f"{row['total_sentences']:>12,}"
            + f"{row['total_runtime_seconds']:>14.6f}"
            + f"{row['max_peak_memory_readable']:>14}"
            + f"{objective_text:>12}"
        )


def main():
    """
    Run the full comparison workflow.

    Why this matters for the project:
    This is the boss function for the comparison stage. Preprocessing creates
    cleaned sentence candidates, the individual algorithm files run one method
    at a time, and this script brings all three methods together into one
    experiment.

    How it fits into the pipeline:
    It loads the algorithm modules, finds cleaned sentence files, runs all three
    algorithms on every document, builds detailed rows, builds grouped rows,
    creates overlap/savings metrics, writes CSV/JSON/text outputs, generates
    graphs, and prints the compact terminal summary.

    What I give this function:
    Nothing directly. It uses the project folder constants.

    What this function gives back:
    Nothing. It writes the comparison artifacts under Data/Algorithm_Comparison
    and prints the main grouped table to the terminal.
    """

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    modules = {
        "textrank": load_python_module("textrank_module", TEXT_RANK_PATH),
        "greedy": load_python_module("greedy_module", GREEDY_PATH),
        "lazy": load_python_module("lazy_module", LAZY_GREEDY_PATH),
    }

    sentence_files = find_sentence_files()

    if not sentence_files:
        raise FileNotFoundError(
            f"I could not find cleaned sentence files under {CLEAN_SENTENCE_FOLDER}"
        )

    detailed_rows = []
    comparison_rows = []
    summary_examples = []

    print("\n" + "=" * 78)
    print("RUNNING DETAILED ALGORITHM COMPARISON")
    print("=" * 78)
    print(f"Clean sentence folder: {CLEAN_SENTENCE_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print(f"Documents found: {len(sentence_files)}")

    for index, file_info in enumerate(sentence_files, start=1):
        print(
            f"[{index}/{len(sentence_files)}] "
            f"{file_info['language']} | "
            f"{SIZE_LABELS.get(file_info['size_group'], file_info['size_group'])} | "
            f"{file_info['sentence_file'].name}"
        )

        document_rows, comparison_row, summary_example = compare_one_document(
            file_info=file_info,
            modules=modules,
        )
        detailed_rows.extend(document_rows)
        comparison_rows.append(comparison_row)
        summary_examples.append(summary_example)

    group_rows = build_group_summary(detailed_rows)

    detailed_csv_path = OUTPUT_FOLDER / "comparison_detailed.csv"
    group_csv_path = OUTPUT_FOLDER / "comparison_group_summary.csv"
    overlap_csv_path = OUTPUT_FOLDER / "comparison_document_overlap.csv"
    json_path = OUTPUT_FOLDER / "comparison_results.json"
    summary_examples_path = OUTPUT_FOLDER / "summary_examples.txt"
    report_path = OUTPUT_FOLDER / "comparison_report.txt"

    write_csv(detailed_csv_path, detailed_rows)
    write_csv(group_csv_path, group_rows)
    write_csv(overlap_csv_path, comparison_rows)
    write_summary_examples(summary_examples_path, summary_examples)

    graph_paths = generate_graphs(
        detailed_rows=detailed_rows,
        group_rows=group_rows,
        comparison_rows=comparison_rows,
    )

    write_json(
        json_path,
        {
            "detailed_rows": detailed_rows,
            "group_rows": group_rows,
            "comparison_rows": comparison_rows,
        },
    )

    report = build_report(
        detailed_rows=detailed_rows,
        group_rows=group_rows,
        comparison_rows=comparison_rows,
        graph_paths=[str(path) for path in graph_paths],
    )
    report_path.write_text(report, encoding="utf-8")

    print_group_summary_to_terminal(group_rows)

    print("\nSaved comparison outputs:")
    print(f"  {detailed_csv_path}")
    print(f"  {group_csv_path}")
    print(f"  {overlap_csv_path}")
    print(f"  {json_path}")
    print(f"  {summary_examples_path}")
    print(f"  {report_path}")

    if graph_paths:
        print("\nSaved graphs:")
        for graph_path in graph_paths:
            print(f"  {graph_path}")

    print("\nDone. The comparison script finished successfully.")


if __name__ == "__main__":
    main()
