#!/usr/bin/env python3
"""Measure MIDI pitch/rhythm repetition and onset Jaccard similarity.

Run with no arguments for text2score_gpt_full, text2score_gpt, NotaGen, and the
sampled ABC_Dataset_Cosiatec ground truth. Requires mido, already installed in the
text2score environment. Input MIDI files are never modified.

PITCH/RHYTHM REPETITION (separately for 1, 2, and 4 bars)
  Slide a k-bar window forward ONE BAR at a time within each constant-meter
  section of each MIDI track/channel. Discard wholly silent windows. Encode
  absolute MIDI pitch, quantized bar-relative onset, sounding duration, and
  whether each note is an attack or a continuation from the previous bar.
  Chord note order and duplicate unison events do not matter. Retain rests
  inside otherwise non-silent windows. Sustained notes count as sounding.
  For N eligible windows and U distinct patterns, repetition = (N - U) / N.
  N < 2 is undefined (N/A), not zero. Example: A,A,A,B gives 1-bar repetition
  2/4 = 0.5. This is an exact-pattern statistic we define here, not a standard
  ostinato detector. It includes non-adjacent and overlapping repetitions;
  transpositions and duration changes do not match. Equal-length excerpts
  are preferable because duplicate-window rates depend on piece length.

ONSET JACCARD
  Compare adjacent bars' onset-position sets: |intersection| / |union|.
  Skip pairs only when BOTH bars have no onsets. One onset-empty bar scores zero.
  Compute this for each track/channel and for the union of all tracks.
  Matching empty grid positions contribute nothing. Pitch is ignored here.
  Definition: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html

COMMON POLICIES
  Quantization defaults to 24 steps per quarter note (nearest, ties upward).
  Include only complete bars up to the last note ending, optionally capped
  by --max-bars. Restart the grid at meter changes; windows/pairs never cross
  changes, but repeated patterns in separate sections of the SAME meter can
  match. MIDI bar alignment begins at tick zero; pickups are not inferred.
  Missing initial meter defaults to 4/4 and is flagged. Conflicting meters
  and unclosed note-ons are errors, not silently repaired. Note lengths use
  note-on/off timing, ignoring sustain pedal. Velocity and tempo are ignored.
  Split multi-channel MIDI tracks by channel; include percussion. Durations
  crossing bar boundaries are clipped into continuations, not new attacks.

AGGREGATION AND COVERAGE
  File repetition scores and track_mean_onset_jaccard average eligible
  track/channel scores equally. onset_jaccard instead uses combined onsets.
  Dataset means weight eligible MIDI files equally; N/A values are omitted
  separately per metric, with counts reported. No valid score is treated as
  zero. Read only sample/{mid,midi}/*.mid(i). The ground-truth manifest selects
  active sampled datasets/IDs, excluding archived rejected samples. Every
  MIDI in a sample is evaluated; missing/unreadable files are recorded.

Examples:
  python extract_repetition_metrics.py
  python extract_repetition_metrics.py --max-bars 30
  python extract_repetition_metrics.py --input experiment=/path/to/root
"""

import argparse
from collections import Counter, defaultdict, deque
import csv
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
import statistics
import sys

import mido


DEFAULT_INPUTS = (
    ("text2score_gpt_full", "/gpfs/scratch/acw769/text2score/text2score_gpt_full"),
    ("text2score_gpt", "/gpfs/scratch/acw769/text2score/text2score_gpt"),
    ("notagen", "/gpfs/scratch/acw769/text2score/notagen/output"),
    ("ground_truth", "/gpfs/scratch/acw769/ABC_Dataset_Cosiatec"),
)
RESULT_ROOT = Path(__file__).resolve().parent / "results" / "repetition_metrics"
WINDOWS = (1, 2, 4)
REPETITION_METRICS = tuple(f"pitch_rhythm_repetition_{k}bar" for k in WINDOWS)
METRICS = (*REPETITION_METRICS, "onset_jaccard", "track_mean_onset_jaccard")
IDENTITY_FIELDS = ("group", "dataset", "sample_id", "midi_path")
FILE_FIELDS = (
    *IDENTITY_FIELDS, "status", "reason", *METRICS,
    *(f"eligible_tracks_{k}bar" for k in WINDOWS), "eligible_jaccard_tracks",
    "complete_bars", "onset_jaccard_pairs", "both_onset_empty_pairs_excluded",
    "note_on_count", "track_channels", "meters", "meter_segments",
    "partial_segments_dropped", "assumed_initial_4_4", "unmatched_note_offs",
    "zero_duration_notes_discarded", "steps_per_quarter",
)
TRACK_FIELDS = (
    *IDENTITY_FIELDS, "track_index", "channel", "track_name", "is_drum",
    *REPETITION_METRICS,
    *(f"eligible_windows_{k}bar" for k in WINDOWS),
    *(f"unique_patterns_{k}bar" for k in WINDOWS),
    *(f"duplicate_windows_{k}bar" for k in WINDOWS),
    "onset_jaccard", "onset_jaccard_pairs", "both_onset_empty_pairs_excluded",
    "complete_bars", "sounding_bars", "note_on_count",
)


@dataclass(frozen=True)
class Segment:
    start: int
    end: Fraction
    bars: int
    steps: int
    meter: tuple


def discover_samples(root):
    manifest = root / "sampling_manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text())
        samples = []
        for dataset in data["datasets"]:
            for sample in dataset["samples"]:
                relative = Path(dataset["name"]) / str(sample["id"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe sample path in {manifest}: {relative}")
                samples.append((dataset["name"], str(sample["id"]), root / relative))
        return samples
    numbered = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
                      key=lambda p: int(p.name))
    if not numbered:
        raise ValueError(f"No numbered sample folders or sampling manifest in {root}")
    return [("", p.name, p) for p in numbered]


def midi_files(sample):
    return sorted({p for folder in (sample / "mid", sample / "midi") if folder.is_dir()
                   for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in (".mid", ".midi")})


def read_midi(path):
    """Pair note events FIFO per track/channel/pitch; preserve polyphony."""
    midi = mido.MidiFile(str(path))
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Requires type 0/1 PPQ MIDI; type 2 and SMPTE are unsupported")
    signatures = defaultdict(set)
    parts = []
    unmatched_offs = zero_duration = 0
    for index, track in enumerate(midi.tracks):
        tick, name = 0, ""
        active = defaultdict(deque)
        notes = defaultdict(list)
        for message in track:
            tick += message.time
            if message.type == "track_name":
                name = message.name
            elif message.type == "time_signature":
                signatures[tick].add((message.numerator, message.denominator))
            elif message.type in ("note_on", "note_off"):
                key = (message.channel, message.note)
                if message.type == "note_on" and message.velocity > 0:
                    active[key].append(tick)
                elif active[key]:
                    start = active[key].popleft()
                    if tick > start:
                        notes[message.channel].append((start, tick, message.note))
                    else:
                        zero_duration += 1
                else:
                    unmatched_offs += 1
        unclosed = sum(len(queue) for queue in active.values())
        if unclosed:
            raise ValueError(f"Track {index} has {unclosed} unclosed note-on events")
        for channel, events in sorted(notes.items()):
            parts.append({"track_index": index, "channel": channel + 1,
                          "track_name": name, "is_drum": channel == 9,
                          "notes": sorted(events)})
    if not parts:
        raise ValueError("No positive-duration MIDI notes")
    end_tick = max(end for part in parts for _, end, _ in part["notes"])
    effective = [(0, (4, 4))]
    for tick, meters in sorted(signatures.items()):
        if tick >= end_tick:
            continue
        if len(meters) != 1:
            raise ValueError(f"Conflicting track time signatures at tick {tick}: {meters}")
        meter = next(iter(meters))
        if tick == 0:
            effective[0] = (0, meter)
        elif meter != effective[-1][1]:
            effective.append((tick, meter))
    flags = {"assumed_initial_4_4": 0 not in signatures,
             "unmatched_note_offs": unmatched_offs,
             "zero_duration_notes_discarded": zero_duration}
    return midi.ticks_per_beat, parts, effective, end_tick, flags


def make_segments(signatures, end_tick, ppq, resolution, max_bars=None):
    segments, partial, used = [], 0, 0
    for index, (start, meter) in enumerate(signatures):
        if max_bars is not None and used >= max_bars:
            break
        end = signatures[index + 1][0] if index + 1 < len(signatures) else end_tick
        numerator, denominator = meter
        bar_ticks = Fraction(ppq * 4 * numerator, denominator)
        bar_steps = Fraction(resolution * 4 * numerator, denominator)
        if bar_ticks <= 0 or bar_steps < 1 or bar_steps.denominator != 1:
            raise ValueError(f"Meter {numerator}/{denominator} needs a different "
                             "--steps-per-quarter (bar length must be integral)")
        count = int(Fraction(end - start) // bar_ticks)
        partial += int(Fraction(end - start) % bar_ticks != 0)
        if max_bars is not None:
            count = min(count, max_bars - used)
        if count:
            segments.append(Segment(start, start + count * bar_ticks,
                                    count, int(bar_steps), meter))
            used += count
    return segments, partial


def track_patterns(notes, segments, ppq, resolution):
    """Return canonical sounding-note patterns plus attack-position bit sets."""
    result = []
    for segment in segments:
        sounding = [[] for _ in range(segment.bars)]
        attacks = [0] * segment.bars
        for start, end, pitch in notes:
            if start >= segment.end:
                break  # Input notes are sorted by start time.
            if end <= segment.start:
                continue
            qstart = ((start - segment.start) * resolution * 2 + ppq) // (2 * ppq)
            qend = ((end - segment.start) * resolution * 2 + ppq) // (2 * ppq)
            qend = max(qstart + 1, qend)
            if start >= segment.start and 0 <= qstart < segment.bars * segment.steps:
                bar, position = divmod(qstart, segment.steps)
                attacks[bar] |= 1 << position
            first = max(0, qstart // segment.steps)
            last = min(segment.bars - 1, (qend - 1) // segment.steps)
            for bar in range(first, last + 1):
                bar_start = bar * segment.steps
                local_start = max(qstart, bar_start) - bar_start
                local_end = min(qend, bar_start + segment.steps) - bar_start
                attack = int(start >= segment.start and bar_start <= qstart < bar_start + segment.steps)
                sounding[bar].append((local_start, pitch, local_end - local_start, attack))
        result.append((segment, [tuple(sorted(set(notes))) for notes in sounding], attacks))
    return result


def repetition_metrics(patterns):
    metrics = {}
    for length in WINDOWS:
        counts = Counter()
        for segment, bars, _ in patterns:
            for start in range(len(bars) - length + 1):
                window = tuple(bars[start:start + length])
                if any(window):
                    counts[(segment.meter, segment.steps, window)] += 1
        total, unique = sum(counts.values()), len(counts)
        metrics.update({
            f"pitch_rhythm_repetition_{length}bar": (total - unique) / total if total >= 2 else None,
            f"eligible_windows_{length}bar": total,
            f"unique_patterns_{length}bar": unique,
            f"duplicate_windows_{length}bar": total - unique,
        })
    return metrics


def onset_jaccard(segments):
    """Equal weight per adjacent-bar pair with a nonempty onset union."""
    scores, excluded = [], 0
    for masks in segments:
        for left, right in zip(masks, masks[1:]):
            union = left | right
            if union:
                scores.append((left & right).bit_count() / union.bit_count())
            else:
                excluded += 1
    return {"onset_jaccard": statistics.mean(scores) if scores else None,
            "onset_jaccard_pairs": len(scores),
            "both_onset_empty_pairs_excluded": excluded}


def mean_available(values):
    available = [value for value in values if value is not None]
    return statistics.mean(available) if available else None


def evaluate_midi(path, resolution=24, max_bars=None):
    ppq, parts, signatures, end_tick, flags = read_midi(path)
    segments, partial = make_segments(signatures, end_tick, ppq, resolution, max_bars)
    combined = [[0] * segment.bars for segment in segments]
    tracks = []
    for part in parts:
        patterns = track_patterns(part["notes"], segments, ppq, resolution)
        for merged, (_, _, masks) in zip(combined, patterns):
            for bar, mask in enumerate(masks):
                merged[bar] |= mask
        tracks.append({
            **{key: value for key, value in part.items() if key != "notes"},
            **repetition_metrics(patterns),
            **onset_jaccard([masks for _, _, masks in patterns]),
            "complete_bars": sum(segment.bars for segment in segments),
            "sounding_bars": sum(bool(bar) for _, bars, _ in patterns for bar in bars),
            "note_on_count": sum(segment.start <= start < segment.end
                                 for start, _, _ in part["notes"] for segment in segments),
        })
    metrics = {name: mean_available(row[name] for row in tracks) for name in REPETITION_METRICS}
    metrics.update(onset_jaccard(combined))
    metrics["track_mean_onset_jaccard"] = mean_available(row["onset_jaccard"] for row in tracks)
    for length in WINDOWS:
        metrics[f"eligible_tracks_{length}bar"] = sum(
            row[f"pitch_rhythm_repetition_{length}bar"] is not None for row in tracks)
    valid = any(metrics[name] is not None for name in METRICS)
    return {
        **metrics, **flags,
        "status": "ok" if valid else "skipped",
        "reason": "" if valid else "No eligible non-silent windows or onset-bearing adjacent pairs",
        "eligible_jaccard_tracks": sum(row["onset_jaccard"] is not None for row in tracks),
        "complete_bars": sum(segment.bars for segment in segments),
        "note_on_count": sum(row["note_on_count"] for row in tracks),
        "track_channels": len(tracks),
        "meters": ";".join(f"{n}/{d}@tick{tick}" for tick, (n, d) in signatures),
        "meter_segments": len(segments), "partial_segments_dropped": partial,
    }, tracks


def summarize(group, dataset, rows):
    counts = Counter(row["status"] for row in rows)
    summary = {
        "group": group, "dataset": dataset,
        "samples": len({(row["dataset"], row["sample_id"]) for row in rows}),
        "midi_files": sum(bool(row["midi_path"]) for row in rows),
        "valid_files": counts["ok"], "missing_samples": counts["missing"],
        "skipped_files": counts["skipped"], "error_files": counts["error"],
    }
    for name in METRICS:
        scores = [row[name] for row in rows if row.get(name) is not None]
        summary.update({
            f"mean_{name}": statistics.mean(scores) if scores else None,
            f"median_{name}": statistics.median(scores) if scores else None,
            f"std_{name}": statistics.pstdev(scores) if scores else None,
            f"valid_files_{name}": len(scores),
        })
    return summary


def display(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", action="append", metavar="LABEL=ROOT",
                        help="Custom input root (repeatable); replaces the default four roots")
    parser.add_argument("--results-dir", type=Path, help="New output directory (must not exist)")
    parser.add_argument("--steps-per-quarter", type=int, default=24,
                        help="Shared pitch/rhythm quantization grid (default: 24)")
    parser.add_argument("--max-bars", type=int,
                        help="Use at most this many complete bars per file; default: full pieces")
    args = parser.parse_args()
    if args.steps_per_quarter < 1 or (args.max_bars is not None and args.max_bars < 1):
        parser.error("--steps-per-quarter and --max-bars must be positive")
    inputs, labels = [], set()
    for item in args.input or [f"{label}={root}" for label, root in DEFAULT_INPUTS]:
        label, separator, value = item.partition("=")
        if not separator or not label or not value or label in labels:
            parser.error(f"Expected a unique LABEL=ROOT, got {item!r}")
        root = Path(value).expanduser().resolve()
        if not root.is_dir():
            parser.error(f"Input directory does not exist: {root}")
        try:
            samples = discover_samples(root)
        except (ValueError, KeyError, OSError, TypeError) as error:
            parser.error(str(error))
        if not samples:
            parser.error(f"No sampled folders in {root}")
        inputs.append((label, root, samples))
        labels.add(label)
    output = args.results_dir or RESULT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = output.expanduser().resolve()
    if output.exists():
        parser.error(f"Results directory already exists: {output}")
    output.mkdir(parents=True)
    config = {
        "inputs": {label: str(root) for label, root, _ in inputs},
        "created_at": datetime.now().astimezone().isoformat(),
        "steps_per_quarter": args.steps_per_quarter, "max_bars": args.max_bars,
        "score_units": "0-1 in CSV/JSON; percentages in summary.txt; higher = more repetition/similarity",
        "repetition": "(non-silent windows - distinct patterns) / non-silent windows; N>=2",
        "window_lengths_bars": list(WINDOWS), "window_stride_bars": 1,
        "pattern": "absolute pitch, onset, duration, attack/continuation; nearest-grid quantization",
        "silence": "exclude wholly silent windows, retain internal rests; sustained notes are sounding",
        "jaccard": "mean adjacent-bar onset intersection/union; omit both-onset-empty pairs",
        "bar_policy": "complete bars from tick zero; reset at meter changes; no crossing changes",
        "initial_meter_if_missing": "4/4 (flagged)",
        "track_policy": "separate MIDI track/channel; all channels, including percussion",
        "duration_policy": "FIFO note-on/off pairing; ignore sustain pedal; unclosed notes are errors",
        "file_repetition_aggregation": "equal mean of eligible track/channel rates",
        "dataset_aggregation": "equal mean of eligible files, separately per metric; pooled ground truth",
        "length_caveat": "full-piece duplicate rates depend on length; --max-bars caps but does not pad short files",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Reports: {output}", flush=True)
    rows = []
    with (output / "per_file.csv").open("w", newline="") as file_stream, \
            (output / "per_track.csv").open("w", newline="") as track_stream:
        file_writer = csv.DictWriter(file_stream, fieldnames=FILE_FIELDS)
        track_writer = csv.DictWriter(track_stream, fieldnames=TRACK_FIELDS)
        file_writer.writeheader()
        track_writer.writeheader()
        for label, root, samples in inputs:
            print(f"\n{label}: {len(samples)} sample folders ({root})", flush=True)
            for position, (dataset, sample_id, sample) in enumerate(samples, 1):
                for path in midi_files(sample) or [None]:
                    identity = dict(zip(IDENTITY_FIELDS,
                                        (label, dataset, sample_id, str(path) if path else "")))
                    row = {**identity, "steps_per_quarter": args.steps_per_quarter}
                    track_rows = []
                    if path is None:
                        row.update(status="missing", reason=f"No MIDI in {sample}/mid or /midi")
                    else:
                        try:
                            metrics, track_rows = evaluate_midi(path, args.steps_per_quarter, args.max_bars)
                            row.update(metrics)
                        except Exception as error:
                            row.update(status="error", reason=f"{type(error).__name__}: {error}")
                    rows.append(row)
                    file_writer.writerow(row)
                    for track_row in track_rows:
                        track_writer.writerow({**identity, **track_row})
                    print(f"  [{position}/{len(samples)}] {dataset + '/' if dataset else ''}"
                          f"{sample_id}: {row['status']}; "
                          f"1-bar repeats={display(row.get(REPETITION_METRICS[0]))}; "
                          f"onset Jaccard={display(row.get('onset_jaccard'))}"
                          f"{'; ' + row['reason'] if row['reason'] else ''}", flush=True)
                file_stream.flush()
                track_stream.flush()
    summaries = []
    for label, _, _ in inputs:
        group_rows = [row for row in rows if row["group"] == label]
        summaries.append(summarize(label, "", group_rows))
        for dataset in sorted({row["dataset"] for row in group_rows} - {""}):
            summaries.append(summarize(label, dataset,
                                       [row for row in group_rows if row["dataset"] == dataset]))
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    lines = [
        "Pitch/rhythm repetition and onset Jaccard similarity", "",
        "Higher = more exact repeated patterns / greater onset overlap; not a quality score.",
        "Repetition = duplicate non-silent windows / eligible windows (at least 2).",
        "Jaccard = shared onset positions / union; both-onset-empty pairs excluded.",
        "Repetition and track Jaccard: average tracks per file, then files per dataset.",
        "Combined Jaccard: merge all tracks' onsets before scoring each file.",
        f"Grid: {args.steps_per_quarter} steps/quarter. Bar cap: {args.max_bars or 'none (full pieces)'}.",
        "Only complete bars; windows/pairs never cross meter changes.",
        "Full-piece repetition depends on length; a cap still retains shorter pieces.",
        "Counts below are the eligible MIDI files for EACH metric.", "",
    ]
    for summary in summaries:
        lines.append(summary["group"] + (f"/{summary['dataset']}" if summary["dataset"] else " (pooled)"))
        for name, title in zip(METRICS, ("Pitch/rhythm repetition, 1 bar", "Pitch/rhythm repetition, 2 bars",
                                       "Pitch/rhythm repetition, 4 bars", "Onset Jaccard, combined tracks",
                                       "Onset Jaccard, mean track")):
            lines.append(f"  {title}: {display(summary['mean_' + name])} "
                         f"(eligible files={summary['valid_files_' + name]})")
        lines.extend([
            f"  Samples={summary['samples']}; MIDI={summary['midi_files']}; "
            f"valid={summary['valid_files']}; missing={summary['missing_samples']}; "
            f"skipped={summary['skipped_files']}; errors={summary['error_files']}", "",
        ])
    text = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(text)
    print("\n" + text, flush=True)
    print(f"Reports: {output}", flush=True)
    return int(any(row["status"] == "error" for row in rows)
               or any(not s["valid_files"] for s in summaries if not s["dataset"]))


if __name__ == "__main__":
    sys.exit(main())
