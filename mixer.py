"""
THE GAS FILES — AUDIO ENGINE
Step 3: Mixer

Takes cue_timeline.json + narration.mp3 + your audio library.
Layers music, SFX, ambient, pauses onto the voice track.
Outputs a final cinematic MP3.

Usage:
    python mixer.py output/ep01/cue_timeline.json
                    --audio_library ./audio_library
                    --output_dir ./output/ep01

Requirements:
    pip install pydub
    ffmpeg must be installed and on your PATH

Audio Library folder structure expected:
    audio_library/
      music/        ← background music tracks (looping)
      sfx/          ← one-shot sound effects
      ambient/      ← environmental background textures
"""

import json
import argparse
from pathlib import Path
from copy import deepcopy

try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except ImportError:
    pass  # ffmpeg must be in PATH manually if static_ffmpeg not installed

try:
    from pydub import AudioSegment, effects
    from pydub.generators import Sine
except ImportError:
    raise SystemExit("[ERROR] pydub not found. Run: pip install pydub")


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

# Default volumes (0–100 scale, converted to dB internally)
VOL_MUSIC_UNDER_NARRATION = 22      # Music volume while voice is playing
VOL_MUSIC_SWELL_DEFAULT   = 55      # Swell peak if not specified in tag
VOL_SFX_DEFAULT           = 80      # SFX one-shot default volume
VOL_SFXSTING_DEFAULT      = 88      # Dramatic stings hit harder
VOL_AMBIENT_DEFAULT       = 10      # Ambient texture — just barely there
VOL_SFXLOOP_DEFAULT       = 15      # Looping SFX under narration

# Fade defaults (ms)
FADE_MUSIC_IN_DEFAULT     = 2000
FADE_MUSIC_OUT_DEFAULT    = 2000
FADE_MUSIC_SWITCH_DEFAULT = 3000
FADE_AMBIENT_IN           = 2000

# Scene auto-treatment packages
# Applied when a [SCENE: type] cue is encountered
SCENE_TREATMENTS = {
    "cold_open": {
        "music":       None,           # Silence first — let the cold open breathe
        "music_vol":   VOL_MUSIC_UNDER_NARRATION,
        "ambient_vol": 8,
    },
    "investigation": {
        "music":       "noir_ambient",
        "music_vol":   VOL_MUSIC_UNDER_NARRATION,
        "ambient_vol": 10,
    },
    "revelation": {
        "music":       None,           # Keep current music, just swell it
        "music_vol":   VOL_MUSIC_UNDER_NARRATION,
        "ambient_vol": 6,
    },
    "reckoning": {
        "music":       "somber_low",
        "music_vol":   20,
        "ambient_vol": 8,
    },
    "lesson": {
        "music":       "resolution",
        "music_vol":   VOL_MUSIC_UNDER_NARRATION,
        "ambient_vol": 8,
    },
    "outro": {
        "music":       "resolution",
        "music_vol":   VOL_MUSIC_UNDER_NARRATION,
        "ambient_vol": 6,
    },
}

# Break treatments
BREAK_TREATMENTS = {
    "short": {"silence_ms": 1500, "sting": None},
    "long":  {"silence_ms": 3000, "sting": "transition_sting"},
    "scene": {"silence_ms": 4000, "sting": "transition_sting"},
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def pct_to_db(pct: float) -> float:
    """Convert a 0–100 volume percentage to a pydub dB gain value."""
    if pct <= 0:
        return -120.0
    # Map 100 → 0dB, 50 → -6dB, 25 → -12dB, 10 → -20dB
    import math
    return 20 * math.log10(pct / 100.0)

def parse_ms(value: str) -> int:
    """Parse a duration string like '2s' or '500ms' into milliseconds."""
    value = str(value).strip()
    if value.endswith("ms"):
        return int(float(value[:-2]))
    elif value.endswith("s"):
        return int(float(value[:-1]) * 1000)
    else:
        try:
            return int(float(value) * 1000)
        except ValueError:
            return 0

def load_audio(path: str, target_duration_ms: int = None) -> AudioSegment:
    """
    Load an audio file. If target_duration_ms given, loop or trim to fit.
    Handles mp3, wav, ogg, flac.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = p.suffix.lower().lstrip(".")
    if ext == "mp3":
        audio = AudioSegment.from_mp3(str(p))
    elif ext == "wav":
        audio = AudioSegment.from_wav(str(p))
    elif ext == "ogg":
        audio = AudioSegment.from_ogg(str(p))
    else:
        audio = AudioSegment.from_file(str(p))

    if target_duration_ms:
        if len(audio) < target_duration_ms:
            # Loop until long enough
            loops_needed = (target_duration_ms // len(audio)) + 2
            audio = audio * loops_needed
        audio = audio[:target_duration_ms]

    return audio

def find_audio(name: str, library_path: Path) -> str:
    """
    Find an audio file by name in the library.
    Searches music/, sfx/, ambient/ subdirectories.
    Tries .mp3, .wav, .ogg extensions.
    """
    subdirs = ["music", "sfx", "ambient", ""]
    extensions = [".mp3", ".wav", ".ogg", ".flac"]

    for subdir in subdirs:
        for ext in extensions:
            candidate = library_path / subdir / f"{name}{ext}"
            if candidate.exists():
                return str(candidate)

    raise FileNotFoundError(
        f"[MIXER] Audio not found in library: '{name}'\n"
        f"  Searched in: {library_path}\n"
        f"  Expected filename: {name}.mp3 (or .wav/.ogg)\n"
        f"  Add this file to your audio_library/music/, sfx/, or ambient/ folder."
    )

def overlay_at(base: AudioSegment, overlay: AudioSegment,
               position_ms: int, volume_pct: float = 100,
               fade_in_ms: int = 0, fade_out_ms: int = 0) -> AudioSegment:
    """
    Overlay an audio segment onto a base track at a given position.
    Handles volume, fades, and extending base if needed.
    """
    # Apply volume
    gain_db = pct_to_db(volume_pct) if volume_pct < 100 else 0
    if gain_db != 0:
        overlay = overlay + gain_db

    # Apply fades
    if fade_in_ms > 0:
        overlay = overlay.fade_in(min(fade_in_ms, len(overlay)))
    if fade_out_ms > 0:
        overlay = overlay.fade_out(min(fade_out_ms, len(overlay)))

    # Extend base if overlay goes past end
    end_pos = position_ms + len(overlay)
    if end_pos > len(base):
        base = base + AudioSegment.silent(duration=end_pos - len(base))

    return base.overlay(overlay, position=position_ms)


# ─────────────────────────────────────────────────────────────────────────────
# MIXER
# ─────────────────────────────────────────────────────────────────────────────

class Mixer:

    def __init__(self, cue_timeline_path: str,
                 audio_library_path: str,
                 output_dir: str = "./output"):

        self.cue_timeline_path  = Path(cue_timeline_path)
        self.audio_library_path = Path(audio_library_path)
        self.output_dir         = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.timeline_data   = {}
        self.cue_timeline    = []
        self.narration_audio = None
        self.total_ms        = 0

        # Live state during mixing
        self.current_music_name  = None
        self.current_music_audio = None
        self.current_music_start = 0
        self.current_music_vol   = VOL_MUSIC_UNDER_NARRATION

        self.current_ambient_name  = None
        self.current_ambient_audio = None
        self.current_ambient_vol   = VOL_AMBIENT_DEFAULT

        # Active sfx loops
        self.sfx_loops = {}   # name → {start_ms, audio, vol}

        # Missing file warnings (collect, don't crash)
        self.missing_files = []

    # ─────────────────────────────────────────────────────────────────────
    # MAIN
    # ─────────────────────────────────────────────────────────────────────

    def run(self):
        self._load_inputs()
        self._build_mix()
        self._save_output()
        return self

    # ─────────────────────────────────────────────────────────────────────
    # LOAD
    # ─────────────────────────────────────────────────────────────────────

    def _load_inputs(self):
        print(f"\n[MIXER] Loading cue timeline: {self.cue_timeline_path}")
        data = json.loads(self.cue_timeline_path.read_text(encoding="utf-8"))
        self.timeline_data = data
        self.cue_timeline  = data["cue_timeline"]

        narration_mp3 = data["meta"]["narration_mp3"]
        print(f"[MIXER] Loading narration: {narration_mp3}")
        self.narration_audio = load_audio(narration_mp3)
        self.total_ms        = len(self.narration_audio)
        print(f"[MIXER] Narration duration: {self.total_ms / 1000:.1f}s")
        print(f"[MIXER] Audio library: {self.audio_library_path}")
        print(f"[MIXER] Cues to process: {len(self.cue_timeline)}")

    # ─────────────────────────────────────────────────────────────────────
    # BUILD MIX
    # We build three parallel tracks then combine:
    #   Track 1 — narration (the voice, with pauses inserted)
    #   Track 2 — music + ambient (continuous background)
    #   Track 3 — SFX (one-shots and stings placed at timestamps)
    # ─────────────────────────────────────────────────────────────────────

    def _build_mix(self):
        print("\n[MIXER] Building mix...")

        # ── TRACK 1: Narration with pauses ──────────────────────────────
        print("[MIXER] Pass 1: Building narration track with pauses...")
        narration_track = self._build_narration_track()
        final_duration  = len(narration_track)

        # ── TRACK 2: Music + Ambient ─────────────────────────────────────
        print("[MIXER] Pass 2: Building music + ambient track...")
        music_track = self._build_music_track(final_duration)

        # ── TRACK 3: SFX ────────────────────────────────────────────────
        print("[MIXER] Pass 3: Placing SFX...")
        sfx_track = AudioSegment.silent(duration=final_duration)
        sfx_track = self._place_sfx(sfx_track)

        # ── COMBINE ─────────────────────────────────────────────────────
        print("[MIXER] Combining tracks...")
        final = music_track.overlay(sfx_track).overlay(narration_track)

        # Master limiter — prevent clipping
        final = effects.normalize(final)

        self.final_audio = final
        print(f"[MIXER] Final mix: {len(final) / 1000:.1f}s")

    # ─────────────────────────────────────────────────────────────────────
    # TRACK 1: NARRATION + PAUSES
    # Walk cues in order. When we hit a PAUSE, insert silence at that
    # timestamp into the narration. All subsequent cue timestamps shift.
    # ─────────────────────────────────────────────────────────────────────

    def _build_narration_track(self) -> AudioSegment:
        """Build narration track with pauses inserted at correct positions."""

        # Collect all PAUSE cues sorted by timestamp
        pause_cues = sorted(
            [c for c in self.cue_timeline if c["tag"] == "PAUSE"],
            key=lambda c: c["timestamp_ms"]
        )

        track  = self.narration_audio
        offset = 0   # Running offset as we insert silences

        for cue in pause_cues:
            pause_ms = parse_ms(cue["value"])
            if pause_ms <= 0:
                continue

            insert_pos = cue["timestamp_ms"] + offset

            # Clamp to track length
            insert_pos = min(insert_pos, len(track))

            # Split and insert silence
            before  = track[:insert_pos]
            after   = track[insert_pos:]
            silence = AudioSegment.silent(duration=pause_ms)
            track   = before + silence + after
            offset += pause_ms

        # Update total duration for other tracks
        self._narration_duration_ms = len(track)
        print(f"[MIXER]   Narration + pauses: {len(track) / 1000:.1f}s "
              f"(added {offset}ms of pauses)")
        return track

    # ─────────────────────────────────────────────────────────────────────
    # TRACK 2: MUSIC + AMBIENT
    # Walk cues in order. Place music tracks as continuous layers.
    # Cross-fade on switches. Swell on [MUSIC: swell].
    # ─────────────────────────────────────────────────────────────────────

    def _build_music_track(self, total_duration_ms: int) -> AudioSegment:
        """Build continuous music + ambient background track."""

        music_layer   = AudioSegment.silent(duration=total_duration_ms)
        ambient_layer = AudioSegment.silent(duration=total_duration_ms)

        # Walk music and ambient cues
        music_cues   = [c for c in self.cue_timeline
                        if c["tag"] == "MUSIC" and not c["value"].startswith("switch:")]
        switch_cues  = [c for c in self.cue_timeline
                        if c["tag"] == "MUSIC" and c["value"].startswith("switch:")]
        swell_cues   = [c for c in self.cue_timeline
                        if c["tag"] == "MUSIC" and c["value"] == "swell"]
        stop_cues    = [c for c in self.cue_timeline
                        if c["tag"] == "MUSIC" and c["value"] == "stop"]
        ambient_cues = [c for c in self.cue_timeline if c["tag"] == "AMBIENT"]

        # Process music segments — find start/end of each track
        # Build a list of (start_ms, end_ms, track_name, vol, fade_in, fade_out)
        music_segments = self._resolve_music_segments(
            music_cues, switch_cues, stop_cues, total_duration_ms
        )

        for seg in music_segments:
            try:
                audio = self._get_music(seg["name"], seg["end_ms"] - seg["start_ms"])
                music_layer = overlay_at(
                    music_layer, audio,
                    position_ms=seg["start_ms"],
                    volume_pct=seg["vol"],
                    fade_in_ms=seg["fade_in_ms"],
                    fade_out_ms=seg["fade_out_ms"]
                )
                print(f"[MIXER]   Music: {seg['name']} @ {seg['start_ms']/1000:.1f}s "
                      f"→ {seg['end_ms']/1000:.1f}s  vol:{seg['vol']}%")
            except FileNotFoundError as e:
                self.missing_files.append(str(e))
                print(f"[MIXER]   ⚠  {e}")

        # Process swells — boost music layer momentarily
        for cue in swell_cues:
            ts      = cue["timestamp_ms"]
            to_pct  = int(cue["params"].get("to", VOL_MUSIC_SWELL_DEFAULT))
            hold_ms = parse_ms(cue["params"].get("hold", "2s"))
            fade_ms = parse_ms(cue["params"].get("fade", "2s"))
            swell_duration = hold_ms + fade_ms

            try:
                # Find what music is playing at this timestamp
                playing = self._music_at_time(music_segments, ts)
                if playing:
                    swell_audio = self._get_music(playing, swell_duration)
                    music_layer = overlay_at(
                        music_layer, swell_audio,
                        position_ms=ts,
                        volume_pct=to_pct,
                        fade_out_ms=fade_ms
                    )
                    print(f"[MIXER]   Swell @ {ts/1000:.1f}s → {to_pct}% "
                          f"hold:{hold_ms}ms fade:{fade_ms}ms")
            except FileNotFoundError as e:
                self.missing_files.append(str(e))

        # Process ambient
        ambient_segments = self._resolve_ambient_segments(ambient_cues, total_duration_ms)
        for seg in ambient_segments:
            try:
                audio = self._get_ambient(seg["name"], seg["end_ms"] - seg["start_ms"])
                ambient_layer = overlay_at(
                    ambient_layer, audio,
                    position_ms=seg["start_ms"],
                    volume_pct=seg["vol"],
                    fade_in_ms=FADE_AMBIENT_IN
                )
                print(f"[MIXER]   Ambient: {seg['name']} @ {seg['start_ms']/1000:.1f}s "
                      f"vol:{seg['vol']}%")
            except FileNotFoundError as e:
                self.missing_files.append(str(e))
                print(f"[MIXER]   ⚠  {e}")

        # Combine music + ambient into single background layer
        background = music_layer.overlay(ambient_layer)
        return background

    def _resolve_music_segments(self, music_cues, switch_cues, stop_cues,
                                 total_ms) -> list:
        """
        Build a flat list of music segments from MUSIC and MUSIC:switch cues.
        Each segment: {name, start_ms, end_ms, vol, fade_in_ms, fade_out_ms}
        """
        segments = []

        # Combine all cues that start a music track
        all_starts = []
        for c in music_cues:
            if c["value"] not in ("stop", "swell"):
                all_starts.append({
                    "ts":      c["timestamp_ms"],
                    "name":    c["value"],
                    "vol":     int(c["params"].get("vol", VOL_MUSIC_UNDER_NARRATION)),
                    "fade_in": parse_ms(c["params"].get("fade", FADE_MUSIC_IN_DEFAULT))
                })
        for c in switch_cues:
            track_name = c["value"].replace("switch:", "")
            all_starts.append({
                "ts":      c["timestamp_ms"],
                "name":    track_name,
                "vol":     int(c["params"].get("vol", VOL_MUSIC_UNDER_NARRATION)),
                "fade_in": parse_ms(c["params"].get("fade", FADE_MUSIC_SWITCH_DEFAULT))
            })

        all_starts.sort(key=lambda x: x["ts"])

        # Build stop times
        stop_times = sorted([c["timestamp_ms"] for c in stop_cues])

        for i, seg in enumerate(all_starts):
            start = seg["ts"]

            # End is: next music start, or next stop, or total_ms
            candidates = []
            if i + 1 < len(all_starts):
                candidates.append(all_starts[i+1]["ts"])
            for st in stop_times:
                if st > start:
                    candidates.append(st)
                    break
            end = min(candidates) if candidates else total_ms

            # Fade out
            stop_after = any(st > start and st <= end for st in stop_times)
            fade_out_ms = parse_ms(
                next((c["params"].get("fade", FADE_MUSIC_OUT_DEFAULT)
                      for c in stop_cues
                      if c["timestamp_ms"] > start and c["timestamp_ms"] <= end),
                     FADE_MUSIC_OUT_DEFAULT)
            ) if stop_after else FADE_MUSIC_OUT_DEFAULT

            segments.append({
                "name":        seg["name"],
                "start_ms":    start,
                "end_ms":      end,
                "vol":         seg["vol"],
                "fade_in_ms":  seg["fade_in"],
                "fade_out_ms": fade_out_ms
            })

        return segments

    def _resolve_ambient_segments(self, ambient_cues, total_ms) -> list:
        """Build ambient segments from AMBIENT cues."""
        segments = []
        active = None

        for cue in sorted(ambient_cues, key=lambda c: c["timestamp_ms"]):
            val = cue["value"].lower()
            if val == "stop":
                if active:
                    active["end_ms"] = cue["timestamp_ms"]
                    segments.append(active)
                    active = None
            else:
                if active:
                    active["end_ms"] = cue["timestamp_ms"]
                    segments.append(active)
                active = {
                    "name":     val,
                    "start_ms": cue["timestamp_ms"],
                    "end_ms":   total_ms,
                    "vol":      int(cue["params"].get("vol", VOL_AMBIENT_DEFAULT))
                }

        if active:
            segments.append(active)

        return segments

    def _music_at_time(self, segments: list, timestamp_ms: int) -> str:
        """Return the name of the music track playing at a given timestamp."""
        for seg in reversed(segments):
            if seg["start_ms"] <= timestamp_ms < seg["end_ms"]:
                return seg["name"]
        return None

    # ─────────────────────────────────────────────────────────────────────
    # TRACK 3: SFX
    # ─────────────────────────────────────────────────────────────────────

    def _place_sfx(self, sfx_track: AudioSegment) -> AudioSegment:
        """Place all SFX cues onto the SFX track."""

        sfx_cues    = [c for c in self.cue_timeline if c["tag"] == "SFX"]
        sting_cues  = [c for c in self.cue_timeline if c["tag"] == "SFXSTING"]
        loop_cues   = [c for c in self.cue_timeline if c["tag"] == "SFXLOOP"]
        break_cues  = [c for c in self.cue_timeline if c["tag"] == "BREAK"]

        total_ms = len(sfx_track)

        # One-shot SFX
        for cue in sfx_cues:
            delay_ms = parse_ms(cue["params"].get("delay", "0"))
            vol      = int(cue["params"].get("vol", VOL_SFX_DEFAULT))
            fade_out = parse_ms(cue["params"].get("fade_out", "0"))
            ts       = cue["timestamp_ms"] + delay_ms
            try:
                audio = load_audio(find_audio(cue["value"], self.audio_library_path))
                sfx_track = overlay_at(sfx_track, audio, ts, vol,
                                       fade_out_ms=fade_out)
                print(f"[MIXER]   SFX: {cue['value']} @ {ts/1000:.1f}s  vol:{vol}%")
            except FileNotFoundError as e:
                self.missing_files.append(str(e))
                print(f"[MIXER]   ⚠  Missing SFX: {cue['value']}")

        # Dramatic stings
        for cue in sting_cues:
            vol = int(cue["params"].get("vol", VOL_SFXSTING_DEFAULT))
            ts  = cue["timestamp_ms"]
            try:
                audio = load_audio(find_audio(cue["value"], self.audio_library_path))
                sfx_track = overlay_at(sfx_track, audio, ts, vol)
                print(f"[MIXER]   Sting: {cue['value']} @ {ts/1000:.1f}s  vol:{vol}%")
            except FileNotFoundError as e:
                self.missing_files.append(str(e))
                print(f"[MIXER]   ⚠  Missing sting: {cue['value']}")

        # Looping SFX
        for cue in sorted(loop_cues, key=lambda c: c["timestamp_ms"]):
            val = cue["value"]

            # Check for stop command: [SFXLOOP: stop:name  fade:2s]
            stop_name = cue["params"].get("stop")
            if stop_name or val == "":
                # Stop a running loop — just let it end naturally
                # (loops are baked in during segment resolution)
                continue

            vol      = int(cue["params"].get("vol", VOL_SFXLOOP_DEFAULT))
            start_ts = cue["timestamp_ms"]

            # Find when this loop stops
            end_ts = total_ms
            for stop_cue in loop_cues:
                stop_name = stop_cue["params"].get("stop")
                if stop_name == val and stop_cue["timestamp_ms"] > start_ts:
                    end_ts = stop_cue["timestamp_ms"]
                    break

            duration_ms = end_ts - start_ts
            if duration_ms <= 0:
                continue

            try:
                audio = load_audio(
                    find_audio(val, self.audio_library_path),
                    target_duration_ms=duration_ms
                )
                sfx_track = overlay_at(sfx_track, audio, start_ts, vol,
                                       fade_in_ms=500,
                                       fade_out_ms=parse_ms(
                                           next((c["params"].get("fade","500ms")
                                                 for c in loop_cues
                                                 if c["params"].get("stop") == val), "500ms")
                                       ))
                print(f"[MIXER]   SFXLoop: {val} @ {start_ts/1000:.1f}s "
                      f"→ {end_ts/1000:.1f}s  vol:{vol}%")
            except FileNotFoundError as e:
                self.missing_files.append(str(e))
                print(f"[MIXER]   ⚠  Missing loop: {val}")

        # Break stings
        for cue in break_cues:
            treatment = BREAK_TREATMENTS.get(cue["value"].lower(), {})
            sting_name = treatment.get("sting")
            if sting_name:
                ts = cue["timestamp_ms"]
                try:
                    audio = load_audio(find_audio(sting_name, self.audio_library_path))
                    sfx_track = overlay_at(sfx_track, audio, ts, VOL_SFXSTING_DEFAULT)
                    print(f"[MIXER]   Break sting: {sting_name} @ {ts/1000:.1f}s")
                except FileNotFoundError:
                    print(f"[MIXER]   ⚠  Missing break sting: {sting_name}")

        return sfx_track

    # ─────────────────────────────────────────────────────────────────────
    # AUDIO GETTERS (with looping)
    # ─────────────────────────────────────────────────────────────────────

    def _get_music(self, name: str, duration_ms: int) -> AudioSegment:
        path = find_audio(name, self.audio_library_path)
        return load_audio(path, target_duration_ms=max(duration_ms, 1000))

    def _get_ambient(self, name: str, duration_ms: int) -> AudioSegment:
        path = find_audio(name, self.audio_library_path)
        return load_audio(path, target_duration_ms=max(duration_ms, 1000))

    # ─────────────────────────────────────────────────────────────────────
    # SAVE
    # ─────────────────────────────────────────────────────────────────────

    def _save_output(self):
        output_path = self.output_dir / "episode_final.mp3"
        print(f"\n[MIXER] Exporting final mix → {output_path}")
        self.final_audio.export(
            str(output_path),
            format="mp3",
            bitrate="192k",
            tags={
                "title":  "The Gas Files — Episode 01: The Invisible Killer",
                "artist": "Ray Colt / The Genius Grid",
                "album":  "The Gas Files"
            }
        )
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"[MIXER] ✓  Done: {output_path}")
        print(f"[MIXER]    Duration: {len(self.final_audio)/1000:.1f}s")
        print(f"[MIXER]    File size: {size_mb:.1f} MB")

        if self.missing_files:
            print(f"\n[MIXER] ⚠  {len(self.missing_files)} missing audio file(s):")
            seen = set()
            for mf in self.missing_files:
                if mf not in seen:
                    print(f"   {mf}")
                    seen.add(mf)
            print("\n  → Add these files to your audio_library/ folder and re-run.")
            print("  → The episode still exported — missing files were silently skipped.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Gas Files Audio Engine — Mixer (Step 3)"
    )
    parser.add_argument(
        "cue_timeline",
        help="Path to cue_timeline.json from voice_engine.py"
    )
    parser.add_argument(
        "--audio_library", "-l",
        default="./audio_library",
        help="Path to audio library folder (default: ./audio_library)"
    )
    parser.add_argument(
        "--output_dir", "-o",
        default="./output",
        help="Output directory (default: ./output)"
    )
    args = parser.parse_args()

    print("═" * 60)
    print("  THE GAS FILES — AUDIO ENGINE  |  MIXER")
    print("═" * 60)

    mixer = Mixer(
        cue_timeline_path=args.cue_timeline,
        audio_library_path=args.audio_library,
        output_dir=args.output_dir
    )
    mixer.run()

    print("\n[MIXER] ═══ COMPLETE ═══")
    print(f"  Your episode is ready: {args.output_dir}/episode_final.mp3")


if __name__ == "__main__":
    main()
