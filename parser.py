"""
THE GAS FILES — AUDIO ENGINE
Step 1: Tag Parser

Reads a tagged .txt script file.
Outputs:
  1. clean_narration.txt  — pure narration text for TTS (no tags)
  2. cue_list.json        — ordered list of all audio cues with positions

Usage:
    python parser.py my_script.txt
    python parser.py my_script.txt --output_dir ./output/ep01/
"""

import re
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# TAG DEFINITIONS
# Maps every valid tag to its category and required/optional parameters
# ─────────────────────────────────────────────────────────────────────────────

VALID_TAGS = {
    # Music
    "MUSIC":     {"category": "music",   "has_value": True},
    # SFX
    "SFX":       {"category": "sfx",     "has_value": True},
    "SFXLOOP":   {"category": "sfx",     "has_value": True},
    "SFXSTING":  {"category": "sfx",     "has_value": True},
    # Ambient
    "AMBIENT":   {"category": "ambient", "has_value": True},
    # Voice
    "EMOTION":   {"category": "voice",   "has_value": True},
    "PACE":      {"category": "voice",   "has_value": True},
    "EMPHASIS":  {"category": "voice",   "has_value": True},
    "PAUSE":     {"category": "pause",   "has_value": False},
    # Structure
    "SCENE":     {"category": "scene",   "has_value": True},
    "CHAPTER":   {"category": "scene",   "has_value": True},
    "BREAK":     {"category": "scene",   "has_value": True},
}

# Valid EMOTION values
VALID_EMOTIONS = {"neutral", "somber", "tense", "grim", "urgent", "reflective", "cold"}

# Valid PACE values
VALID_PACES = {"slow", "normal", "fast"}

# Valid SCENE types
VALID_SCENES = {"cold_open", "investigation", "revelation", "reckoning", "lesson", "outro"}

# Valid BREAK types
VALID_BREAKS = {"short", "long", "scene"}

# Default pause duration in seconds
DEFAULT_PAUSE = 0.8


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Cue:
    """A single audio cue extracted from the script."""
    cue_id:      int          # Sequential ID
    tag:         str          # Tag name e.g. MUSIC, SFX, PAUSE
    category:    str          # music | sfx | ambient | voice | pause | scene
    value:       str          # Primary value e.g. "tension_low", "somber", "1.5s"
    params:      dict         # Additional parameters e.g. {"vol": "30", "fade": "2s"}
    position:    str          # "pre" | "inline" | "post" — relative to narration block
    line_number: int          # Line in original script
    char_offset: int          # Character position in clean narration text (filled later)
    raw_tag:     str          # Original raw tag string for debugging


@dataclass
class NarrationBlock:
    """A block of clean narration text."""
    block_id:    int
    text:        str
    line_number: int
    char_start:  int          # Start position in full clean narration string
    char_end:    int          # End position


# ─────────────────────────────────────────────────────────────────────────────
# PARSER
# ─────────────────────────────────────────────────────────────────────────────

class ScriptParser:

    # Regex: matches [TAGNAME: value  param:value  param:value]
    # Also matches [TAGNAME] with no value
    TAG_RE = re.compile(
        r'\[([A-Za-z]+)(?::\s*([^\]]*?))?\]',
        re.IGNORECASE
    )

    # Tags whose value should be KEPT in the narration text (not stripped)
    PRESERVE_IN_TEXT = {"EMPHASIS"}

    def __init__(self, script_path: str):
        self.script_path = Path(script_path)
        self.raw_lines = []
        self.cues = []
        self.narration_blocks = []
        self.errors = []
        self.warnings = []
        self._cue_counter = 0
        self._char_cursor = 0

    def parse(self):
        """Main entry point. Reads script, extracts cues and clean narration."""
        print(f"\n[PARSER] Reading: {self.script_path}")
        with open(self.script_path, "r", encoding="utf-8") as f:
            self.raw_lines = f.readlines()

        clean_lines = []

        for line_num, raw_line in enumerate(self.raw_lines, start=1):
            line = raw_line.rstrip("\n")

            # Find all tags in this line
            tags_on_line = self.TAG_RE.findall(line)

            # Determine position type for tags on this line
            # If line is ALL tags (no non-tag text), position = "pre"
            # If line has text + tags, position = "inline"
            stripped_of_tags = self.TAG_RE.sub("", line).strip()
            position = "pre" if stripped_of_tags == "" else "inline"

            # Extract and store each cue
            for match in self.TAG_RE.finditer(line):
                tag_name = match.group(1).upper()
                tag_body = match.group(2) or ""
                raw_tag  = match.group(0)

                cue = self._build_cue(
                    tag_name=tag_name,
                    tag_body=tag_body.strip(),
                    raw_tag=raw_tag,
                    line_number=line_num,
                    position=position
                )
                if cue:
                    self.cues.append(cue)

            # Build clean narration line
            # For EMPHASIS tags: keep the word, strip the tag wrapper
            # For all other tags: strip entirely
            def replace_tag(m):
                tag_name = m.group(1).upper()
                tag_body = (m.group(2) or "").strip()
                if tag_name in self.PRESERVE_IN_TEXT:
                    # Return the value (the emphasized word) without the brackets
                    return tag_body if tag_body else ""
                return ""

            clean_line = self.TAG_RE.sub(replace_tag, line).strip()
            # Collapse multiple spaces left by removed tags
            clean_line = re.sub(r'  +', ' ', clean_line)

            # Only keep lines that have actual narration content
            if clean_line:
                clean_lines.append((line_num, clean_line))

        # Build narration blocks and assign char offsets
        self._build_narration_blocks(clean_lines)

        # Assign char_offsets to inline cues
        self._assign_char_offsets()

        # Validate
        self._validate()

        print(f"[PARSER] Complete — {len(self.cues)} cues, "
              f"{len(self.narration_blocks)} narration blocks, "
              f"{len(self.errors)} errors, {len(self.warnings)} warnings")

        return self

    def _build_cue(self, tag_name, tag_body, raw_tag, line_number, position) -> Optional[Cue]:
        """Parse a single tag into a Cue object."""

        if tag_name not in VALID_TAGS:
            self.warnings.append(
                f"Line {line_number}: Unknown tag [{tag_name}] — skipped"
            )
            return None

        self._cue_counter += 1
        tag_def = VALID_TAGS[tag_name]

        # Parse value and params from tag body
        # Format: "primary_value  param1:val1  param2:val2"
        value = ""
        params = {}

        if tag_body:
            parts = tag_body.split()
            if parts:
                # First part may be "param:value" or just "value"
                if ":" in parts[0] and not parts[0].startswith("switch:"):
                    # First part is already a param
                    pass
                else:
                    value = parts[0]
                    parts = parts[1:]

                # Remaining parts are params
                for part in parts:
                    if ":" in part:
                        k, _, v = part.partition(":")
                        params[k.lower()] = v
                    else:
                        # Bare word — treat as flag
                        params[part.lower()] = True

        # Handle PAUSE default
        if tag_name == "PAUSE" and not value:
            value = str(DEFAULT_PAUSE) + "s"

        # Handle CHAPTER — entire body is the title, no params
        if tag_name == "CHAPTER":
            return Cue(
                cue_id=self._cue_counter,
                tag=tag_name,
                category="scene",
                value=tag_body,   # Full title preserved as-is
                params={},
                position=position,
                line_number=line_number,
                char_offset=-1,
                raw_tag=raw_tag
            )


        return Cue(
            cue_id=self._cue_counter,
            tag=tag_name,
            category=tag_def["category"],
            value=value,
            params=params,
            position=position,
            line_number=line_number,
            char_offset=-1,
            raw_tag=raw_tag
        )

    def _build_narration_blocks(self, clean_lines):
        """Build narration blocks with character offsets."""
        cursor = 0
        block_id = 0

        for line_num, text in clean_lines:
            block_id += 1
            start = cursor
            end   = cursor + len(text)

            self.narration_blocks.append(NarrationBlock(
                block_id=block_id,
                text=text,
                line_number=line_num,
                char_start=start,
                char_end=end
            ))

            cursor = end + 1  # +1 for the space/newline between blocks

    def _assign_char_offsets(self):
        """
        For each cue, assign a char_offset into the clean narration string.
        
        Pre-position cues: assigned to the char_start of the NEXT narration block
        Inline cues: assigned to the char_start of the block they appear in
        """
        # Build a lookup: line_number → narration block
        line_to_block = {}
        for block in self.narration_blocks:
            line_to_block[block.line_number] = block

        for cue in self.cues:
            if cue.position == "pre":
                # Find the next narration block after this line
                next_block = self._next_narration_block_after(cue.line_number)
                cue.char_offset = next_block.char_start if next_block else self._total_chars()
            else:
                # Inline — find the block on this exact line
                block = line_to_block.get(cue.line_number)
                if block:
                    cue.char_offset = block.char_start
                else:
                    # Fallback — next block
                    next_block = self._next_narration_block_after(cue.line_number)
                    cue.char_offset = next_block.char_start if next_block else self._total_chars()

    def _next_narration_block_after(self, line_number):
        for block in self.narration_blocks:
            if block.line_number > line_number:
                return block
        return None

    def _total_chars(self):
        if self.narration_blocks:
            last = self.narration_blocks[-1]
            return last.char_end
        return 0

    def _validate(self):
        """Run validation checks on extracted cues."""
        for cue in self.cues:
            if cue.tag == "EMOTION" and cue.value.lower() not in VALID_EMOTIONS:
                self.errors.append(
                    f"Line {cue.line_number}: [EMOTION: {cue.value}] — "
                    f"invalid mood. Valid: {sorted(VALID_EMOTIONS)}"
                )
            if cue.tag == "PACE" and cue.value.lower() not in VALID_PACES:
                self.errors.append(
                    f"Line {cue.line_number}: [PACE: {cue.value}] — "
                    f"invalid pace. Valid: {sorted(VALID_PACES)}"
                )
            if cue.tag == "SCENE" and cue.value.lower() not in VALID_SCENES:
                self.warnings.append(
                    f"Line {cue.line_number}: [SCENE: {cue.value}] — "
                    f"unrecognised scene type. Auto-treatment will not apply."
                )
            if cue.tag == "BREAK" and cue.value.lower() not in VALID_BREAKS:
                self.errors.append(
                    f"Line {cue.line_number}: [BREAK: {cue.value}] — "
                    f"invalid break type. Valid: {sorted(VALID_BREAKS)}"
                )

    # ─────────────────────────────────────────────────────────────────────
    # OUTPUT METHODS
    # ─────────────────────────────────────────────────────────────────────

    def get_clean_narration(self) -> str:
        """Returns the full clean narration text, ready for TTS."""
        lines = [block.text for block in self.narration_blocks]
        return "\n".join(lines)

    def get_cue_list(self) -> list:
        """Returns cues as a list of dicts, sorted by char_offset."""
        sorted_cues = sorted(self.cues, key=lambda c: (c.char_offset, c.cue_id))
        return [asdict(c) for c in sorted_cues]

    def get_summary(self) -> dict:
        """Returns a summary of the parsed script."""
        categories = {}
        for cue in self.cues:
            categories[cue.category] = categories.get(cue.category, 0) + 1

        return {
            "script_file": str(self.script_path),
            "total_cues": len(self.cues),
            "cues_by_category": categories,
            "narration_blocks": len(self.narration_blocks),
            "total_narration_chars": self._total_chars(),
            "errors": self.errors,
            "warnings": self.warnings
        }

    def save(self, output_dir: str = "."):
        """Save clean narration and cue list to output directory."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Clean narration
        narration_path = out / "clean_narration.txt"
        narration_path.write_text(self.get_clean_narration(), encoding="utf-8")
        print(f"[PARSER] Narration saved → {narration_path}")

        # Cue list
        cue_list_path = out / "cue_list.json"
        output_data = {
            "summary": self.get_summary(),
            "cues": self.get_cue_list(),
            "narration_blocks": [asdict(b) for b in self.narration_blocks]
        }
        cue_list_path.write_text(
            json.dumps(output_data, indent=2),
            encoding="utf-8"
        )
        print(f"[PARSER] Cue list saved  → {cue_list_path}")

        # Print errors and warnings
        if self.errors:
            print(f"\n[PARSER] ⚠  {len(self.errors)} ERROR(S):")
            for e in self.errors:
                print(f"   ✗  {e}")
        if self.warnings:
            print(f"\n[PARSER] ⚑  {len(self.warnings)} WARNING(S):")
            for w in self.warnings:
                print(f"   ⚑  {w}")

        return str(narration_path), str(cue_list_path)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Gas Files Audio Engine — Tag Parser"
    )
    parser.add_argument(
        "script",
        help="Path to tagged script .txt file"
    )
    parser.add_argument(
        "--output_dir", "-o",
        default="./output",
        help="Directory to save clean_narration.txt and cue_list.json (default: ./output)"
    )
    parser.add_argument(
        "--print_narration",
        action="store_true",
        help="Print clean narration to console"
    )
    parser.add_argument(
        "--print_cues",
        action="store_true",
        help="Print cue list to console"
    )
    args = parser.parse_args()

    sp = ScriptParser(args.script)
    sp.parse()
    sp.save(args.output_dir)

    if args.print_narration:
        print("\n" + "═"*60)
        print("CLEAN NARRATION:")
        print("═"*60)
        print(sp.get_clean_narration())

    if args.print_cues:
        print("\n" + "═"*60)
        print("CUE LIST:")
        print("═"*60)
        for cue in sp.get_cue_list():
            print(f"  [{cue['cue_id']:03d}] {cue['tag']:<12} val={cue['value']:<20} "
                  f"offset={cue['char_offset']:<6} params={cue['params']}")

    summary = sp.get_summary()
    print(f"\n[PARSER] Summary:")
    print(f"   Cues by category: {summary['cues_by_category']}")
    print(f"   Narration length: {summary['total_narration_chars']} chars")
    print(f"   Errors: {len(summary['errors'])}  Warnings: {len(summary['warnings'])}")


if __name__ == "__main__":
    main()
