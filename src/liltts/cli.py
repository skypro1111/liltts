"""Command line: speak, the exports, subset-voices, the data tools (prepare, annotate, parameters, evaluate)
and training (train, container)."""

import argparse
import os
import sys
from pathlib import Path

from .export import DEFAULT_OPSET
from .text import AUTO_STRESS_VARIABLE, FRONTEND_NAME, UnreadableText, select_frontend


def _speak(args, parser):
    import numpy as np
    import soundfile
    from .checkpoint import load_checkpoint
    from .speak import PEAK, limit_peak, speak

    if args.frontend is not None:
        select_frontend(args.frontend)
    model = load_checkpoint(args.checkpoint, args.device, args.accept_other_frontend)
    voices = model.config.voice_names
    if args.list_voices:
        print(" ".join(voices))
        return 0
    voice = voices[0] if args.voice is None else args.voice
    if voice not in voices:
        parser.error(f"unknown voice {voice!r}; available: {', '.join(voices)}")
    if args.no_auto_stress:
        os.environ[AUTO_STRESS_VARIABLE] = "0"
    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    try:
        raw, utterances = speak(model, text, voice, peak=None, style=args.style, style_strength=args.style_strength,
                                speed=args.speed, pitch_shift=args.pitch_offset, pitch_range=args.pitch_span,
                                focus_strength=args.focus_strength)
    except UnreadableText:
        print("Nothing to read: only Ukrainian text can be read aloud. No file was written.", file=sys.stderr)
        return 1
    audio = limit_peak(raw, PEAK)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(output), audio, model.config.sampling_rate_hz, subtype="FLOAT")

    for utterance in utterances:
        print(" ".join(utterance.symbols))
    peak = float(np.abs(raw).max()) if len(raw) else 0.0
    count = len(utterances)
    print(f"{len(audio) / model.config.sampling_rate_hz:.2f} s, {count} utterance{'' if count == 1 else 's'}, "
          f"peak {peak:.4f}" + (f", scaled down to {PEAK}" if peak > PEAK else ""))
    return 0


def _export_onnx(args, parser):
    from .checkpoint import load_checkpoint
    from .export import export_onnx, write_json

    model = load_checkpoint(args.checkpoint)
    output = Path(args.output)
    record = export_onnx(model, output, args.opset, args.noise_input)
    write_json(output.with_suffix(".json"), record)
    for path in (output, output.with_suffix(".json")):
        print(f"{path.stat().st_size:>12,}  {path}")
    return 0


def _export_web(args, parser):
    from .web import export_web

    export_web(args.checkpoint, args.output, args.rebuild_stress, args.stress_corpus, args.opset)
    return 0


def _subset_voices(args, parser):
    import torch
    from .checkpoint import read_container, subset_voices

    voices = [name for item in args.voices for name in item.split(",") if name]
    torch.save(subset_voices(read_container(args.source), voices), args.result)
    print(f"{args.result}: {' '.join(voices)}")
    return 0


def _prepare(args, parser):
    from .prepare import main as run

    return run(args)


def _annotate(args, parser):
    from .annotate import main as run

    return run(args)


def _parameters(args, parser):
    from .report import main as run

    return run(args)


def _evaluate(args, parser):
    from .evaluate import main as run

    return run(args)


def _train(args, parser):
    from .trainer import check_arguments, main as run

    check_arguments(args, parser)
    return run(args)


def _container(args, parser):
    from .trainer import inference_container, read_training_checkpoint, save_atomically

    container = inference_container(read_training_checkpoint(args.checkpoint))
    save_atomically(container, args.output)
    print(f"{args.output}: step {container['step']}, {len(container['model'])} tensors")
    return 0


def _add_training_commands(commands):
    from .trainer import add_arguments

    train = commands.add_parser("train", help="train the acoustic model on annotated recordings")
    add_arguments(train)
    train.set_defaults(run=_train, parser=train)

    container = commands.add_parser("container", help="make the inference container of a training checkpoint")
    container.add_argument("--checkpoint", required=True, help="a training checkpoint (last.pt, step-*.pt)")
    container.add_argument("--output", required=True)
    container.set_defaults(run=_container, parser=container)


def _add_data_commands(commands):
    splits = ("train", "validation", "test")

    prepare = commands.add_parser("prepare", help="compute the acoustic features of one split of recordings")
    prepare.add_argument("--inputs", nargs="+", required=True, help=".jsonl or .parquet files with the rows")
    prepare.add_argument("--output", required=True, help="feature directory")
    prepare.add_argument("--split", required=True, choices=splits)
    prepare.add_argument("--transcript-column", default="text")
    prepare.add_argument("--voice-column", default="voice_id")
    prepare.add_argument("--config", help="configuration file (JSON)")
    prepare.add_argument("--resume", action="store_true", help="continue a preparation of the same inputs")
    prepare.add_argument("--workers", type=int, default=1)
    prepare.set_defaults(run=_prepare, parser=prepare)

    annotate = commands.add_parser("annotate", help="align symbols to frames and select the rows to train on")
    annotate.add_argument("--features", required=True, help="feature directory (only read)")
    annotate.add_argument("--output", required=True, help="annotation directory")
    annotate.add_argument("--source-revision", required=True, help="free label of the data")
    annotate.add_argument("--config", help="configuration file (JSON)")
    annotate.add_argument("--device", default="cuda")
    annotate.add_argument("--splits", nargs="+", choices=splits, default=list(splits))
    annotate.add_argument("--limit", type=int, help="trial run on the leading rows of every split")
    annotate.add_argument("--resume", action="store_true",
                          help="continue, or apply other limits to the alignments already made")
    annotate.add_argument("--retime", type=int, default=0, help="refinement passes")
    annotate.add_argument("--retime-band", type=int, default=4, help="frames a boundary may move in refinement")
    annotate.add_argument("--stage", default="ctc", help="whose frame counts to keep: ctc or refined-<pass>")
    annotate.add_argument("--shortest-pause-frames", type=int, default=7)
    annotate.add_argument("--weak-sound-share-limit", type=float, default=0.25)
    annotate.add_argument("--lowest-symbol-probability", type=float, default=0.5)
    annotate.add_argument("--longest-sound-frames", type=int, default=70)
    annotate.add_argument("--lowest-vowel-voicing", type=float, default=0.5)
    annotate.add_argument("--slowest-sounds-per-second", type=float, default=4.0)
    annotate.add_argument("--fastest-sounds-per-second", type=float, default=30.0)
    annotate.set_defaults(run=_annotate, parser=annotate)

    parameters = commands.add_parser("parameters", help="count the values of a freshly built model")
    parameters.add_argument("--config", help="configuration file (JSON)")
    parameters.set_defaults(run=_parameters, parser=parameters)

    evaluate = commands.add_parser("evaluate", help="speak dataset and new sentences and compare with the recordings")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--annotations", required=True, help="annotation directory")
    evaluate.add_argument("--output", required=True, help="directory for report.json and audio/")
    evaluate.add_argument("--label", required=True, help="free label, copied into the report")
    evaluate.add_argument("--splits", nargs="+", choices=splits, default=list(splits))
    evaluate.add_argument("--train-selection", type=int,
                          help="take train examples from the trainer's balanced selection of this size")
    evaluate.add_argument("--rows-per-voice", type=int, default=4, help="examples per voice and split")
    evaluate.add_argument("--voices", nargs="+", help="default: all voices of the checkpoint")
    evaluate.add_argument("--new-sentences", type=int, default=8, help="how many of the fixed new sentences")
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--recogniser-model", default="large-v3-turbo")
    evaluate.add_argument("--recogniser-device", default="cuda", help="device of the recogniser, optionally name:index")
    evaluate.add_argument("--no-recogniser", action="store_true", help="skip transcription and word error rates")
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--speed", type=float, default=1.0)
    evaluate.add_argument("--pitch-span", type=float, default=1.0)
    evaluate.set_defaults(run=_evaluate, parser=evaluate)


def build_parser():
    parser = argparse.ArgumentParser(description="Ukrainian text-to-speech.")
    commands = parser.add_subparsers(dest="command", required=True)

    speak = commands.add_parser("speak", help="read a text aloud into a sound file")
    speak.add_argument("--checkpoint", required=True)
    source = speak.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", help="a UTF-8 text file")
    speak.add_argument("--output", required=True, help="sound file; the extension chooses the container")
    speak.add_argument("--voice", help="default: the first voice of the checkpoint")
    speak.add_argument("--list-voices", action="store_true", help="print the voices and exit")
    speak.add_argument("--style", help="style name or weighted mix such as 'angry:0.9,whispers:0.9'")
    speak.add_argument("--style-strength", type=float, default=1.0)
    speak.add_argument("--focus-strength", type=float, default=None,
                       help="strength of logical stress (default: 1.0 automatic, 1.5 with *word* markup)")
    speak.add_argument("--speed", type=float, default=1.0,
                       help="larger is faster; [speed=0.8]words[/speed] in the text changes it for those words")
    speak.add_argument("--pitch-offset", type=float, default=0.0, help="in natural-log units, 0.0578 per semitone")
    speak.add_argument("--pitch-span", type=float, default=1.0)
    speak.add_argument("--device", default="cpu")
    speak.add_argument("--no-auto-stress", action="store_true", help="keep only the stress marks of the text")
    speak.add_argument("--frontend", help=f"text front end; the only one is {FRONTEND_NAME}")
    speak.add_argument("--accept-other-frontend", action="store_true")
    speak.set_defaults(run=_speak, parser=speak)

    onnx = commands.add_parser("export-onnx", help="write the graph of one utterance and its metadata")
    onnx.add_argument("--checkpoint", required=True)
    onnx.add_argument("--output", required=True)
    onnx.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    onnx.add_argument("--noise-input", action="store_true",
                      help="source-filter models only: take the noise from a further input")
    onnx.set_defaults(run=_export_onnx, parser=onnx)

    web = commands.add_parser("export-web", help="fill a directory with the files of the browser client")
    web.add_argument("--checkpoint", required=True)
    web.add_argument("--output", required=True, help="directory")
    web.add_argument("--rebuild-stress", action="store_true")
    web.add_argument("--stress-corpus", nargs="*", default=[], help="JSON-lines files with stress-marked texts")
    web.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    web.set_defaults(run=_export_web, parser=web)

    subset = commands.add_parser("subset-voices", help="copy a checkpoint keeping only some voices")
    subset.add_argument("source")
    subset.add_argument("result")
    subset.add_argument("--voices", nargs="+", required=True)
    subset.set_defaults(run=_subset_voices, parser=subset)
    _add_data_commands(commands)
    _add_training_commands(commands)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.run(args, args.parser)


if __name__ == "__main__":
    sys.exit(main())
