"""Evaluation report: speak sentences of the dataset and a few new ones from text alone and
compare the result with the recordings and with the text. An aid for judging by ear."""

import math
import os
import re
from pathlib import Path

import numpy as np
import torch

from .batching import round_robin
from .dataset import SpeechDataset
from .features import FEATURE_SPLITS
from .records import dec, escaped_json, raw_json, read_records, text_hash
from .text import AUTO_STRESS_VARIABLE, SOUNDING_IDS

NEW_SENTENCES = (
    "Добрий вечір! Сьогодні ми поговоримо про погоду на вихідні.",
    "Будь ласка, зателефонуйте мені завтра після обіду.",
    "Скільки людей прийде на зустріч у вересні?",
    "Мені здається, що потяг уже запізнюється на пів години.",
    "Маленька модель синтезу мовлення навчилася говорити українською.",
    "Після грози в горах повітря стало свіжим, чистим і дивовижно теплим.",
    "Чи могли б ви надіслати звіт до п'ятниці?",
    "Щастя — це коли тебе розуміють, а не коли тобі все пояснюють.",
)
NEW_GROUP = "novel"
NOTE = "generated audio is free-running: text in, predicted durations/pitch/voicing/energy"
SUMMARY_MEMBERS = ("generated_wer", "reference_wer", "duration_ratio", "pause_ratio", "mel_dtw",
                   "generated_pitch_std_semitones", "reference_pitch_std_semitones", "generated_voiced_fraction",
                   "reference_voiced_fraction")
ASR_RATE_HZ = 16000


def length_spread(frames, candidates, count):
    """``count`` of the candidate indices spread over the lengths, shortest to longest."""
    ordered = sorted(candidates, key=lambda index: (frames[index], index))
    if len(ordered) <= count:
        return ordered
    return [ordered[math.floor(q * (len(ordered) - 1))] for q in np.linspace(0.1, 0.9, count)]


def comparison_mel(samples, config):
    """Log-mel of magnitudes [frames, bands]; not the stored mel, which is a log of power."""
    import librosa

    size = config.analysis_fft_size
    spectrum = torch.stft(torch.as_tensor(samples, dtype=torch.float32), size, config.frame_shift_samples,
                          window=torch.hann_window(size), center=True, pad_mode="constant", return_complex=True)
    magnitude = torch.sqrt(spectrum.real ** 2 + spectrum.imag ** 2 + 1e-9)
    weights = torch.from_numpy(librosa.filters.mel(sr=config.sampling_rate_hz, n_fft=size,
                                                   n_mels=config.analysis_mel_bands))
    return torch.log(torch.clamp(weights @ magnitude, min=1e-5)).T.numpy()


def warped_distance(first, second):
    """Mean band difference of two log-mels along their best warping path."""
    import librosa

    cost = np.abs(first[:, None, :] - second[None, :, :]).mean(-1)
    _, path = librosa.sequence.dtw(C=cost)
    return float(cost[path[:, 0], path[:, 1]].mean())


def comparable(text):
    """A text or transcript reduced to what a word error rate should compare."""
    text = text.replace("ˈ", "").replace("́", "").lower()
    text = re.sub("[’ʼ`´]", "'", text)
    text = re.sub(r"[^\w' ]", " ", text).replace("ё", "е")
    return " ".join(text.split())


def word_error_rate(text, transcript):
    import jiwer

    return dec(jiwer.wer(comparable(text), comparable(transcript) or "<empty>"), 4)


class Transcriber:
    def __init__(self, name, device):
        from faster_whisper import WhisperModel

        device, _, index = device.partition(":")
        self.model = WhisperModel(name, device=device, device_index=int(index or 0),
                                  compute_type="float16" if device == "cuda" else "int8", cpu_threads=8)

    def __call__(self, path):
        import soundfile
        from scipy.signal import resample_poly

        samples, rate = soundfile.read(str(path), dtype="float32")
        divisor = math.gcd(rate, ASR_RATE_HZ)
        samples = resample_poly(samples, ASR_RATE_HZ // divisor, rate // divisor).astype(np.float32)
        segments, _ = self.model.transcribe(samples, language="uk", beam_size=5, condition_on_previous_text=False,
                                            temperature=0)
        return " ".join(segment.text.strip() for segment in segments).strip()


def write_audio(path, samples, rate):
    """16-bit audio, scaled down as a whole when it would clip; returns the attenuation in dB."""
    import soundfile

    peak = float(np.abs(samples).max()) if len(samples) else 0.0
    soundfile.write(str(path), samples / peak if peak > 1.0 else samples, rate, subtype="PCM_16")
    return dec(20 * math.log10(peak), 2) if peak > 1.0 else 0.0


def pitch_statistics(pitch, unit_hz):
    """(mean in Hz, spread in semitones) of ln-pitch values; None where too few frames carry pitch."""
    pitch = np.asarray(pitch, dtype=np.float64)
    mean = dec(unit_hz * math.exp(pitch.mean()), 1) if len(pitch) else None
    spread = dec(12 / math.log(2) * pitch.std(ddof=1), 2) if len(pitch) >= 2 else None
    return mean, spread


def summarise(records, voices):
    summary = {}
    for group in sorted({record["group"] for record in records}):
        summary[group] = {}
        for label in ("all",) + tuple(voices):
            chosen = [r for r in records if r["group"] == group and label in ("all", r["voice"])]
            entry = {"samples": len(chosen)}
            for member in SUMMARY_MEMBERS:
                values = [r[member] for r in chosen if r.get(member) is not None]
                entry[member] = dec(np.mean(values), 4) if values else None
            summary[group][label] = entry
    return summary


def evaluate(checkpoint, annotations, output, label, splits=FEATURE_SPLITS, train_selection=None, rows_per_voice=4,
             voices=None, new_sentences=8, device="cuda", recogniser_model="large-v3-turbo",
             recogniser_device="cuda", recogniser=True, seed=0, speed=1.0, pitch_span=1.0, out=None):
    from .checkpoint import load_checkpoint
    from .speak import synthesize_text

    def say(value, **form):
        print(escaped_json(value, **form), file=out, flush=True)

    model = load_checkpoint(checkpoint, device)
    config = model.config
    annotations, output = Path(annotations), Path(output)
    voices = list(config.voice_names if voices is None else voices)
    unknown = [voice for voice in voices if voice not in config.voice_names]
    if unknown:
        raise ValueError(f"unknown voices: {', '.join(unknown)}; the checkpoint has {', '.join(config.voice_names)}")
    shift, rate = config.frame_shift_samples, config.sampling_rate_hz

    # What to speak: (group, voice, id, text, dataset, example index).
    work = []
    for split in splits:
        dataset = SpeechDataset(annotations / f"{split}.jsonl", config, keep_in_memory=False)
        row_voices = [row["speaker"] for row in dataset.rows]
        inside = range(len(dataset))
        if split == "train" and train_selection is not None:
            inside = set(round_robin(row_voices, train_selection))    # what a run on such a selection has seen
        for voice in voices:
            candidates = [index for index in range(len(dataset)) if row_voices[index] == voice and index in inside]
            for index in length_spread(dataset.frames, candidates, rows_per_voice):
                work.append((split, voice, dataset.ids[index], dataset.rows[index]["text"], dataset, index))
    new = NEW_SENTENCES[:new_sentences]
    known = {row.get("text_hash") for split in FEATURE_SPLITS if (annotations / f"{split}.jsonl").exists()
             for row in read_records(annotations / f"{split}.jsonl")}
    for sentence in new:
        if text_hash(sentence) in known:
            raise ValueError(f"a new sentence is part of the annotated data: {sentence!r}")
    work += [(NEW_GROUP, voice, f"novel{number:02d}_{voice}", sentence, None, None)
             for number, sentence in enumerate(new) for voice in voices]

    audio = output / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    records, stress_setting = [], os.environ.get(AUTO_STRESS_VARIABLE)
    for group, voice, name, text, dataset, index in work:
        # A new sentence is treated like text typed by a user; dataset transcripts carry their own stress marks.
        os.environ[AUTO_STRESS_VARIABLE] = "1" if dataset is None else "0"
        samples, diagnostics, spoken = synthesize_text(model, text, voice, speed=speed, seed=seed,
                                                       pitch_range=pitch_span)
        prosody = diagnostics.prosody[0].float().cpu().numpy()
        counts = diagnostics.frame_counts[0].cpu().numpy()
        voiced = prosody[:, 1] > 0
        generated = f"{name}-generated.wav"
        attenuation = write_audio(audio / generated, samples, rate)
        mean_hz, spread = pitch_statistics(prosody[voiced, 0], config.pitch_unit_hz)
        record = {"group": group, "voice": voice, "id": name, "text": text, "phonemes": " ".join(spoken.symbols),
                  "generated": generated, "generated_seconds": dec(len(samples) / rate, 3),
                  "peak": dec(np.abs(samples).max() if len(samples) else 0.0, 4),
                  "rms": dec(math.sqrt(np.mean(np.square(samples, dtype=np.float64))) if len(samples) else 0.0, 4),
                  "attenuated_db": attenuation, "generated_voiced_fraction": dec(voiced.mean(), 3),
                  "generated_pitch_mean_hz": mean_hz, "generated_pitch_std_semitones": spread}
        if dataset is not None:
            example, row = dataset[index], dataset.rows[index]
            recording = example["waveform"].numpy()
            write_audio(audio / f"{name}-reference.wav", recording, rate)
            flags = example["prosody_frames"][:, 1].numpy() > 0.5
            trusted = flags & (example["pitch_reliable"].numpy() > 0.5)
            mean_hz, spread = pitch_statistics(example["prosody_frames"][:, 0].numpy()[trusted], config.pitch_unit_hz)
            sounding = np.array([n in SOUNDING_IDS for n in row["tokens"]])
            pause_generated = int(counts[~np.array([n in SOUNDING_IDS for n in spoken.ids])].sum())
            pause_reference = int(np.array(row["durations"])[~sounding].sum())
            record.update({
                "reference": f"{name}-reference.wav", "reference_seconds": dec(len(recording) / rate, 3),
                "tokens_match_annotation": spoken.ids == row["tokens"],
                "duration_ratio": dec(len(samples) / len(recording), 3),
                "pause_frames_generated": pause_generated, "pause_frames_reference": pause_reference,
                "pause_ratio": dec(pause_generated / max(1, pause_reference), 3),
                "reference_voiced_fraction": dec(flags.mean(), 3),
                "reference_pitch_mean_hz": mean_hz, "reference_pitch_std_semitones": spread,
                "mel_dtw": dec(warped_distance(comparison_mel(samples, config), comparison_mel(recording, config)), 4)})
        records.append(record)
        say({"synthesised": name, "seconds": record["generated_seconds"]})

    if stress_setting is None:
        os.environ.pop(AUTO_STRESS_VARIABLE, None)
    else:
        os.environ[AUTO_STRESS_VARIABLE] = stress_setting

    if recogniser:
        transcribe = Transcriber(recogniser_model, recogniser_device)
        for record in records:
            for kind in ("generated", "reference"):
                if kind in record:
                    record[f"{kind}_transcript"] = transcribe(audio / record[kind])
                    record[f"{kind}_wer"] = word_error_rate(record["text"], record[f"{kind}_transcript"])
            say({"transcribed": record["id"], "generated_wer": record["generated_wer"],
                 "reference_wer": record.get("reference_wer")})

    mismatches = [record["id"] for record in records if record.get("tokens_match_annotation") is False]
    summary = summarise(records, config.voice_names)
    report = {"tag": label, "checkpoint": str(checkpoint), "step": model.step,
              "inference_parameters": sum(tensor.numel() for tensor in model.state_dict().values()),
              "asr_model": f"faster-whisper {recogniser_model}" if recogniser else None, "note": NOTE,
              "settings": {"speed": speed, "pitch_range": pitch_span, "seed": seed},
              "frontend_token_mismatches": mismatches, "summary": summary, "samples": records}
    (output / "report.json").write_text(raw_json(report, indent=2) + "\n", encoding="utf-8")
    say({"summary": summary, "frontend_token_mismatches": len(mismatches)}, indent=1)
    return report


def main(args):
    evaluate(args.checkpoint, args.annotations, args.output, args.label, args.splits, args.train_selection,
             args.rows_per_voice, args.voices, args.new_sentences, args.device, args.recogniser_model,
             args.recogniser_device, not args.no_recogniser, args.seed, args.speed, args.pitch_span)
    return 0
