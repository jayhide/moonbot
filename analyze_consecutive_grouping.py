"""Analyze how grouping consecutive target-user posts affects training data."""

import json
from collections import defaultdict
from datetime import datetime

from pipeline.config import USER_ID

SEPARATOR = " \u23ce "


def load_data():
    with open("output/training_data.json") as f:
        return json.load(f)


def parse_timestamp(ts):
    ts = ts.replace("+00:00", "+0000").replace("Z", "+0000")
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S.%f%z")
    except ValueError:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S%z")


def is_consecutive(sample_b):
    """Check if the last context message before B is from the target user."""
    context = sample_b.get("context", [])
    if not context:
        return False
    return context[-1].get("author_id") == USER_ID


def find_bursts(samples_by_channel):
    """Group samples into bursts of consecutive target-user messages."""
    all_bursts = []
    for channel_id, samples in samples_by_channel.items():
        samples.sort(key=lambda s: parse_timestamp(s["response"]["timestamp"]))
        current_burst = [samples[0]]
        for sample in samples[1:]:
            if is_consecutive(sample):
                current_burst.append(sample)
            else:
                all_bursts.append(current_burst)
                current_burst = [sample]
        all_bursts.append(current_burst)
    return all_bursts


def percentile(sorted_list, p):
    idx = int(len(sorted_list) * p)
    return sorted_list[min(idx, len(sorted_list) - 1)]


def print_stats(label, values):
    values = sorted(values)
    n = len(values)
    print()
    print("--- " + label + " ---")
    print("  Min:    {:>6}".format(values[0]))
    print("  Median: {:>6}".format(values[n // 2]))
    print("  Mean:   {:>6.0f}".format(sum(values) / n))
    print("  P90:    {:>6}".format(percentile(values, 0.9)))
    print("  P95:    {:>6}".format(percentile(values, 0.95)))
    print("  Max:    {:>6}".format(values[-1]))


def analyze():
    data = load_data()
    samples = data["samples"]
    total_original = len(samples)

    by_channel = defaultdict(list)
    for s in samples:
        by_channel[s["channel_id"]].append(s)

    bursts = find_bursts(by_channel)
    total_grouped = len(bursts)

    size_counts = defaultdict(int)
    for b in bursts:
        size_counts[len(b)] += 1

    individual_char_lens = []
    individual_word_lens = []
    grouped_char_lens = []
    grouped_word_lens = []

    for burst in bursts:
        for sample in burst:
            content = sample["response"]["content"]
            individual_char_lens.append(len(content))
            individual_word_lens.append(len(content.split()))
        grouped = SEPARATOR.join(s["response"]["content"] for s in burst)
        grouped_char_lens.append(len(grouped))
        grouped_word_lens.append(len(grouped.split()))

    burst_time_gaps = []
    for burst in bursts:
        for i in range(1, len(burst)):
            t1 = parse_timestamp(burst[i - 1]["response"]["timestamp"])
            t2 = parse_timestamp(burst[i]["response"]["timestamp"])
            burst_time_gaps.append((t2 - t1).total_seconds())

    print("=" * 60)
    print("CONSECUTIVE POST GROUPING ANALYSIS")
    print("=" * 60)

    pct = (total_original - total_grouped) / total_original * 100
    print()
    print("Total original samples:  {:,}".format(total_original))
    print("Total after grouping:    {:,}".format(total_grouped))
    print("Reduction:               {:,} ({:.1f}%)".format(
        total_original - total_grouped, pct))

    print()
    print("--- Burst Size Distribution ---")
    for size in sorted(size_counts.keys()):
        count = size_counts[size]
        p = count / total_grouped * 100
        bar = "#" * int(p)
        print("  {:>2} msgs: {:>5} bursts ({:5.1f}%) {}".format(
            size, count, p, bar))

    print_stats("Individual Response Length (chars)", individual_char_lens)
    print_stats("Grouped Response Length (chars)", grouped_char_lens)
    print_stats("Individual Response Length (words)", individual_word_lens)
    print_stats("Grouped Response Length (words)", grouped_word_lens)

    if burst_time_gaps:
        gaps = sorted(burst_time_gaps)
        n = len(gaps)
        print()
        print("--- Time Gaps Between Messages in Bursts (seconds) ---")
        print("  Min:    {:>8.1f}".format(gaps[0]))
        print("  Median: {:>8.1f}".format(gaps[n // 2]))
        print("  Mean:   {:>8.1f}".format(sum(gaps) / n))
        print("  P90:    {:>8.1f}".format(gaps[int(n * 0.9)]))
        print("  P95:    {:>8.1f}".format(gaps[int(n * 0.95)]))
        print("  Max:    {:>8.1f}".format(gaps[-1]))

    multi = sorted([b for b in bursts if len(b) >= 3], key=len, reverse=True)
    print()
    print("--- Example Bursts (top 5 longest) ---")
    for burst in multi[:5]:
        ch = burst[0]["channel_name"]
        print()
        print("  Channel: {} ({} messages)".format(ch, len(burst)))
        for s in burst:
            content = s["response"]["content"]
            preview = repr(content[:80])[1:-1]
            if len(content) > 80:
                preview += "..."
            ts = s["response"]["timestamp"][:19]
            print("    [{}] {}".format(ts, preview))


if __name__ == "__main__":
    analyze()
