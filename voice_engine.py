"""
THE GAS FILES — AUDIO ENGINE
Step 2: Voice Engine

Takes clean_narration.txt from the parser.
Sends it to OpenAI TTS (voice: onyx).
Returns:
  1. narration.mp3         — the raw voice audio
  2. word_timestamps.json  — word-level timing data
  3. cue_timeline.json     — cue_list.json with real timestamps mapped in (ms)

Usage:
    python voice_engine.py clean_narration.txt cue_list.json
    python voice_engine.py clean_narration.txt cue_list.json --output_dir ./output/ep01 --voice onyx

Requirements:
    pip install openai pydub
    OPENAI_API_KEY must be set as an environment variable.
    
    Set your key:
        Windows:  setx OPENAI_API_KEY "sk-..."
        Mac/Linux: export OPENAI_API_KEY="sk-..."
"""

import os
import re
import json
import time
import argparse
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# DEPENDENCIES CHECK
# ─────────────────────────────────────────────────────────────────────────────
try:
    from openai import OpenAI
except ImportError:
    raise SystemExit("[ERROR] openai package not found. Run: pip install openai")

try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except ImportError:
    pass  # ffmpeg must be in PATH manually if static_ffmpeg not installed

try:
    from pydub import AudioSegment
except ImportError:
    raise SystemExit("[ERROR] pydub not found. Run: pip install pydub")


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

# Available OpenAI TTS voices (for reference)
# onyx   — deep, authoritative, cinematic. RAY COLT's voice.
# alloy  — neutral, balanced
# echo   — clear, younger male
# fable  — warm, British
# nova   — warm female
# shimmer — soft female

DEFAULT_VOICE = "onyx"
DEFAULT_MODEL = "tts-1-hd"       # tts-1 = fast, tts-1-hd = higher quality
DEFAULT_SPEED = 0.92              # Slightly slower than default. Suits noir narration.
CHUNK_SIZE_CHARS = 3000           # OpenAI TTS max is 4096 chars. Keep below for safety.

# Estimated speaking rate for char-offset → timestamp approximation
# Ray Colt voice at speed 0.92 ≈ 13 characters per second
# This is refined by actual audio duration after TTS completes
CHARS_PER_SECOND_ESTIMATE = 13.0

# Pause durations to add silence between chunks (ms)
INTER_CHUNK_PAUSE_MS = 200


# ─────────────────────────────────────────────────────────────────────────────
# VOICE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class VoiceEngine:

    def __init__(self, narration_path: str, cue_list_path: str,
                 output_dir: str = "./output",
                 voice: str = DEFAULT_VOICE,
                 speed: float = DEFAULT_SPEED):

        self.narration_path = Path(narration_path)
        self.cue_list_path  = Path(cue_list_path)
        self.output_dir     = Path(output_dir)
        self.voice          = voice
        self.speed          = speed

        self.narration_text = ""
        self.cue_data       = {}
        self.chunks         = []        # List of text chunks sent to TTS
        self.chunk_audios   = []        # AudioSegment per chunk
        self.word_timestamps = []       # [{word, start_ms, end_ms, char_offset}]
        self.cue_timeline   = []        # Cues with timestamp_ms assigned

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Init OpenAI client
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "[ERROR] OPENAI_API_KEY not set.\n"
                "  Windows:   setx OPENAI_API_KEY \"sk-...\"\n"
                "  Mac/Linux: export OPENAI_API_KEY=\"sk-...\""
            )
        self.client = OpenAI(api_key=api_key)
        print(f"[VOICE] OpenAI client ready. Voice: {self.voice}, Speed: {self.speed}")

    # ─────────────────────────────────────────────────────────────────────
    # MAIN
    # ─────────────────────────────────────────────────────────────────────

    def run(self):
        """Full pipeline: load → chunk → TTS → stitch → timestamp → map cues."""
        self._load_inputs()
        self._build_chunks()
        self._run_tts()
        self._stitch_audio()
        self._build_word_timestamps()
        self._map_cues_to_timeline()
        self._save_outputs()
        return self

    # ─────────────────────────────────────────────────────────────────────
    # STEP A: LOAD
    # ─────────────────────────────────────────────────────────────────────

    def _load_inputs(self):
        print(f"[VOICE] Loading narration: {self.narration_path}")
        self.narration_text = self.narration_path.read_text(encoding="utf-8").strip()
        print(f"[VOICE] Narration: {len(self.narration_text)} chars")

        print(f"[VOICE] Loading cue list: {self.cue_list_path}")
        self.cue_data = json.loads(self.cue_list_path.read_text(encoding="utf-8"))
        print(f"[VOICE] Cues: {len(self.cue_data['cues'])}")

    # ─────────────────────────────────────────────────────────────────────
    # STEP B: CHUNK
    # Split narration into chunks that fit OpenAI TTS limits.
    # Split on paragraph boundaries to preserve natural pacing.
    # ─────────────────────────────────────────────────────────────────────

    def _build_chunks(self):
        print("[VOICE] Building text chunks...")
        paragraphs = self.narration_text.split("\n")
        current_chunk = []
        current_len   = 0
        char_cursor   = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if current_len + len(para) + 1 > CHUNK_SIZE_CHARS and current_chunk:
                # Save current chunk
                chunk_text = " ".join(current_chunk)
                self.chunks.append({
                    "index":      len(self.chunks),
                    "text":       chunk_text,
                    "char_start": char_cursor - len(chunk_text) - 1,
                    "char_end":   char_cursor - 1
                })
                current_chunk = []
                current_len   = 0

            current_chunk.append(para)
            current_len  += len(para) + 1
            char_cursor  += len(para) + 1

        # Final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            self.chunks.append({
                "index":      len(self.chunks),
                "text":       chunk_text,
                "char_start": char_cursor - len(chunk_text) - 1,
                "char_end":   char_cursor - 1
            })

        print(f"[VOICE] Built {len(self.chunks)} chunk(s)")
        for c in self.chunks:
            print(f"   Chunk {c['index']}: {len(c['text'])} chars "
                  f"(chars {c['char_start']}–{c['char_end']})")

    # ─────────────────────────────────────────────────────────────────────
    # STEP C: TTS — send each chunk to OpenAI
    # ─────────────────────────────────────────────────────────────────────

    def _run_tts(self):
        print(f"\n[VOICE] Sending {len(self.chunks)} chunk(s) to OpenAI TTS...")
        total_cost_estimate = 0

        for chunk in self.chunks:
            char_count = len(chunk["text"])
            # OpenAI TTS pricing: ~$0.015 per 1K chars (tts-1-hd)
            cost_estimate = (char_count / 1000) * 0.015
            total_cost_estimate += cost_estimate

            print(f"\n[VOICE] → Chunk {chunk['index']} "
                  f"({char_count} chars, ~${cost_estimate:.4f})")

            audio_path = self.output_dir / f"chunk_{chunk['index']:02d}.mp3"

            # Check if already generated (resume support)
            if audio_path.exists():
                print(f"[VOICE]   ↩  Already exists, skipping API call: {audio_path}")
                chunk["audio_path"] = str(audio_path)
                continue

            try:
                response = self.client.audio.speech.create(
                    model=DEFAULT_MODEL,
                    voice=self.voice,
                    input=chunk["text"],
                    speed=self.speed,
                    response_format="mp3"
                )
                response.stream_to_file(str(audio_path))
                chunk["audio_path"] = str(audio_path)
                print(f"[VOICE]   ✓  Saved: {audio_path}")

                # Small delay to respect rate limits
                time.sleep(0.5)

            except Exception as e:
                raise SystemExit(f"[ERROR] TTS API call failed on chunk {chunk['index']}: {e}")

        print(f"\n[VOICE] TTS complete. Estimated cost: ~${total_cost_estimate:.4f}")

    # ─────────────────────────────────────────────────────────────────────
    # STEP D: STITCH — join all chunk audio files with short pauses
    # ─────────────────────────────────────────────────────────────────────

    def _stitch_audio(self):
        print("\n[VOICE] Stitching audio chunks...")
        from pydub import AudioSegment

        combined = AudioSegment.empty()
        chunk_offsets_ms = []  # Start time (ms) of each chunk in combined audio

        for chunk in self.chunks:
            audio = AudioSegment.from_mp3(chunk["audio_path"])
            chunk_offsets_ms.append(len(combined))

            chunk["duration_ms"]    = len(audio)
            chunk["start_ms"]       = len(combined)
            chunk["end_ms"]         = len(combined) + len(audio)
            chunk["chars_per_ms"]   = len(chunk["text"]) / max(len(audio), 1)

            combined += audio

            # Add a short natural pause between chunks
            if chunk["index"] < len(self.chunks) - 1:
                combined += AudioSegment.silent(duration=INTER_CHUNK_PAUSE_MS)

        self.combined_audio    = combined
        self.total_duration_ms = len(combined)

        print(f"[VOICE] Stitched audio: {self.total_duration_ms / 1000:.1f}s total")

    # ─────────────────────────────────────────────────────────────────────
    # STEP E: BUILD WORD TIMESTAMPS
    # OpenAI TTS doesn't return word timestamps natively in the basic API.
    # We use a char-offset → time mapping based on actual audio duration.
    # This gives us good-enough alignment for cue placement.
    # (For frame-perfect sync, upgrade to Whisper alignment post-TTS.)
    # ─────────────────────────────────────────────────────────────────────

    def _build_word_timestamps(self):
        print("\n[VOICE] Building word timestamps from char-offset mapping...")

        # Build a global chars_per_ms rate per chunk
        # then walk the narration word by word
        word_timestamps = []
        global_char_cursor = 0

        words = self.narration_text.split()

        for word in words:
            # Find which chunk this char position falls in
            chunk = self._chunk_for_char(global_char_cursor)

            if chunk:
                # Local position within chunk
                local_char = global_char_cursor - max(chunk["char_start"], 0)
                local_fraction = local_char / max(len(chunk["text"]), 1)

                start_ms = int(chunk["start_ms"] + local_fraction * chunk["duration_ms"])
                # Estimate word duration: ~80ms per character is reasonable for TTS
                word_duration_ms = max(len(word) * 75, 100)
                end_ms = start_ms + word_duration_ms
            else:
                # Fallback: linear estimate from total duration
                fraction = global_char_cursor / max(len(self.narration_text), 1)
                start_ms = int(fraction * self.total_duration_ms)
                end_ms   = start_ms + 200

            word_timestamps.append({
                "word":        word,
                "char_offset": global_char_cursor,
                "start_ms":    start_ms,
                "end_ms":      end_ms
            })

            global_char_cursor += len(word) + 1  # +1 for space

        self.word_timestamps = word_timestamps
        print(f"[VOICE] Mapped {len(word_timestamps)} words")

    def _chunk_for_char(self, char_offset: int):
        """Find which chunk a char offset falls in."""
        for chunk in self.chunks:
            if chunk["char_start"] <= char_offset <= chunk["char_end"]:
                return chunk
        # Return last chunk if past the end
        return self.chunks[-1] if self.chunks else None

    # ─────────────────────────────────────────────────────────────────────
    # STEP F: MAP CUES TO TIMELINE
    # For each cue in cue_list, find the word timestamp closest to
    # its char_offset and assign a timestamp_ms.
    # ─────────────────────────────────────────────────────────────────────

    def _map_cues_to_timeline(self):
        print("\n[VOICE] Mapping cues to audio timeline...")

        cue_timeline = []

        for cue in self.cue_data["cues"]:
            char_offset = cue["char_offset"]

            # Find the word timestamp closest to this char offset
            closest_word = self._closest_word_timestamp(char_offset)

            timestamp_ms = closest_word["start_ms"] if closest_word else 0

            # For PAUSE cues, we need to know BEFORE which word they sit
            # Pre-position pauses go BEFORE the next word
            if cue["position"] == "pre" and cue["tag"] == "PAUSE":
                # Place pause slightly before the matched word
                timestamp_ms = max(0, timestamp_ms - 50)

            cue_entry = {**cue, "timestamp_ms": timestamp_ms}
            cue_timeline.append(cue_entry)

        # Sort by timestamp
        cue_timeline.sort(key=lambda c: (c["timestamp_ms"], c["cue_id"]))

        self.cue_timeline = cue_timeline
        print(f"[VOICE] Mapped {len(cue_timeline)} cues to timeline")

        # Print first 10 as preview
        print("\n[VOICE] Timeline preview (first 15 cues):")
        for c in cue_timeline[:15]:
            print(f"   [{c['cue_id']:03d}] {c['timestamp_ms']:6d}ms  "
                  f"{c['tag']:<12} {c['value']}")

    def _closest_word_timestamp(self, char_offset: int):
        """Find the word timestamp entry closest to a given char offset."""
        if not self.word_timestamps:
            return None
        # Binary-search style: find first word at or after char_offset
        best = self.word_timestamps[0]
        best_dist = abs(best["char_offset"] - char_offset)
        for wt in self.word_timestamps:
            dist = abs(wt["char_offset"] - char_offset)
            if dist < best_dist:
                best = wt
                best_dist = dist
        return best

    # ─────────────────────────────────────────────────────────────────────
    # STEP G: SAVE OUTPUTS
    # ─────────────────────────────────────────────────────────────────────

    def _save_outputs(self):
        print("\n[VOICE] Saving outputs...")

        # 1. Final narration MP3
        narration_mp3 = self.output_dir / "narration.mp3"
        self.combined_audio.export(str(narration_mp3), format="mp3", bitrate="192k")
        print(f"[VOICE] ✓  narration.mp3     → {narration_mp3}")

        # 2. Word timestamps
        wt_path = self.output_dir / "word_timestamps.json"
        wt_path.write_text(json.dumps(self.word_timestamps, indent=2), encoding="utf-8")
        print(f"[VOICE] ✓  word_timestamps.json → {wt_path}")

        # 3. Cue timeline (the critical hand-off to the mixer)
        ct_path = self.output_dir / "cue_timeline.json"
        output = {
            "meta": {
                "voice":           self.voice,
                "speed":           self.speed,
                "total_duration_ms": self.total_duration_ms,
                "narration_mp3":   str(narration_mp3),
                "total_cues":      len(self.cue_timeline)
            },
            "cue_timeline": self.cue_timeline
        }
        ct_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"[VOICE] ✓  cue_timeline.json  → {ct_path}")

        print(f"\n[VOICE] Done. Total audio: {self.total_duration_ms / 1000:.1f}s")
        print(f"[VOICE] Hand-off to mixer: {ct_path}")


# ─────────────────────────────────────────────────────────────────────────────
# DRY RUN MODE (no API key needed — simulates output for testing)
# ─────────────────────────────────────────────────────────────────────────────

class DryRunVoiceEngine(VoiceEngine):
    """
    Simulates the Voice Engine without making real API calls.
    Use this to test the full pipeline structure before spending API credits.

    Generates a silent audio file and estimated timestamps.

    Usage:
        python voice_engine.py clean_narration.txt cue_list.json --dry_run
    """

    def __init__(self, *args, **kwargs):
        # Bypass parent __init__ to skip API key check
        narration_path = args[0] if args else kwargs["narration_path"]
        cue_list_path  = args[1] if len(args) > 1 else kwargs["cue_list_path"]
        self.narration_path  = Path(narration_path)
        self.cue_list_path   = Path(cue_list_path)
        self.output_dir      = Path(kwargs.get("output_dir", "./output"))
        self.voice           = kwargs.get("voice", DEFAULT_VOICE)
        self.speed           = kwargs.get("speed", DEFAULT_SPEED)
        self.narration_text  = ""
        self.cue_data        = {}
        self.chunks          = []
        self.chunk_audios    = []
        self.word_timestamps = []
        self.cue_timeline    = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.client          = None
        print(f"[VOICE] DRY RUN mode. Voice: {self.voice}, Speed: {self.speed}")

    def _run_tts(self):
        print("[VOICE] DRY RUN — Simulating TTS (no API calls)")
        from pydub import AudioSegment

        for chunk in self.chunks:
            # Estimate duration: ~13 chars per second at speed 0.92
            estimated_duration_ms = int((len(chunk["text"]) / CHARS_PER_SECOND_ESTIMATE) * 1000)
            audio = AudioSegment.silent(duration=estimated_duration_ms)

            audio_path = self.output_dir / f"chunk_{chunk['index']:02d}_dryrun.mp3"
            audio.export(str(audio_path), format="mp3")
            chunk["audio_path"] = str(audio_path)

            print(f"[VOICE] DRY RUN → Chunk {chunk['index']}: "
                  f"{estimated_duration_ms}ms simulated ({len(chunk['text'])} chars)")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Gas Files Audio Engine — Voice Engine (Step 2)"
    )
    parser.add_argument("narration",  help="Path to clean_narration.txt from parser")
    parser.add_argument("cue_list",   help="Path to cue_list.json from parser")
    parser.add_argument("--output_dir", "-o", default="./output",
                        help="Output directory (default: ./output)")
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        choices=["onyx", "alloy", "echo", "fable", "nova", "shimmer"],
                        help=f"TTS voice (default: {DEFAULT_VOICE})")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                        help=f"Speaking speed 0.25–4.0 (default: {DEFAULT_SPEED})")
    parser.add_argument("--dry_run", action="store_true",
                        help="Simulate without API calls (for testing pipeline)")
    args = parser.parse_args()

    if args.dry_run:
        print("[VOICE] ═══ DRY RUN MODE ═══")
        engine = DryRunVoiceEngine(
            narration_path=args.narration,
            cue_list_path=args.cue_list,
            output_dir=args.output_dir,
            voice=args.voice,
            speed=args.speed
        )
    else:
        engine = VoiceEngine(
            narration_path=args.narration,
            cue_list_path=args.cue_list,
            output_dir=args.output_dir,
            voice=args.voice,
            speed=args.speed
        )

    engine.run()

    print("\n[VOICE] ═══ NEXT STEP ═══")
    print(f"  Run the mixer:")
    print(f"  python mixer.py {args.output_dir}/cue_timeline.json")
    print(f"                  --audio_library ./audio_library")
    print(f"                  --output_dir {args.output_dir}")


if __name__ == "__main__":
    main()
