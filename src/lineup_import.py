"""Draft a roster from a lineup graphic with shirts on the right and a bench list on the left."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .json_io import write_json
from .roster import new_player, roster_path, team_code, validate


@dataclass(frozen=True)
class Text:
    text: str
    x: float
    y: float
    width: float
    height: float
    confidence: float = 1

    @property
    def cx(self):
        return self.x + self.width / 2

    @property
    def cy(self):
        return self.y + self.height / 2


def ocr(image, cache):
    script = Path(__file__).with_name("lineup_ocr.swift")
    result = subprocess.run(["swift", "-module-cache-path", str(cache), str(script), str(image)],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(f"Local macOS Vision OCR failed: {result.stderr.strip()}")
    return [Text(row["text"].strip(), *row["box"], row["confidence"])
            for row in json.loads(result.stdout)]


def starter_number(text):
    return int(text) if re.fullmatch(r"[1-9][0-9]?", text) else None


def name_text(text):
    text = re.sub(r"\s+(?:GK|C)$", "", text).strip()
    if (text in ("GK", "C", "SUBSTITUTES", "HEAD COACH", "COACH")
            or not any(c.isalpha() for c in text) or any(c.isdigit() for c in text)):
        return None
    return text


def regions(tokens):
    benches = [t for t in tokens if t.cx < .32 and t.text.upper() == "SUBSTITUTES"]
    coaches = [t for t in tokens if t.cx < .32 and t.text.upper() in ("HEAD COACH", "COACH")]
    if len(benches) != 1 or len(coaches) != 1 or benches[0].cy >= coaches[0].cy:
        raise ValueError("Unsupported layout: expected a left-side SUBSTITUTES list followed by HEAD COACH")
    bench = [t for t in tokens if t.cx < .32 and benches[0].cy < t.cy < coaches[0].cy
             and t.text not in ("GK", "C")]
    pitch = [t for t in tokens if t.cx >= .32 and t.cy >= .16 and t.text not in ("GK", "C")]
    return bench, pitch


def above(number, name):
    return abs(number.cx - name.cx) <= .045 and .055 <= name.cy - number.cy <= .135


def recover_shirt_numbers(image, tokens, scratch):
    _, pitch = regions(tokens)
    numbers = [t for t in pitch if starter_number(t.text) is not None]
    names = [t for t in pitch if name_text(t.text) and t.confidence >= .8
             and not any(above(n, t) for n in numbers)]
    if not names:
        return []
    height, width = image.shape[:2]
    cards = []
    for name in names:
        crop = image[max(0, round((name.cy-.132)*height)):round((name.cy-.065)*height),
                     max(0, round((name.cx-.027)*width)):min(width, round((name.cx+.027)*width))]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (14, 65, 125), (50, 255, 255))
        card = cv2.resize(255 - mask, (192, 128))
        cards.append(cv2.copyMakeBorder(card, 24, 24, 50, 50, cv2.BORDER_CONSTANT, value=255))
    grid = scratch / "shirt-numbers.png"
    if not cv2.imwrite(str(grid), np.hstack(cards * 3)):
        raise OSError("Could not save local OCR crops")
    reads = [[] for _ in range(3 * len(names))]
    for text in ocr(grid, scratch):
        tile = min(len(reads)-1, int(text.cx * len(reads)))
        if starter_number(text.text) is not None and text.confidence >= .8:
            reads[tile].append(text)
    recovered = []
    for i, name in enumerate(names):
        candidates = [hits[0] for hits in reads[i::len(names)] if len(hits) == 1]
        agreement = Counter(hit.text for hit in candidates)
        if len(agreement) == 1 and len(candidates) >= 2:
            recovered.append(Text(candidates[0].text, name.cx-.01, name.cy-.105, .02, .02,
                                  min(hit.confidence for hit in candidates)))
    return recovered


def draft_roster(tokens, code, image, team_name=None):
    bench, pitch = regions(tokens)
    entries, uncertain = [], []

    def unresolved(status, reason, texts):
        uncertain.append({"lineup_status": status, "reason": reason,
                          "ocr": [{"text": t.text, "box": [t.x, t.y, t.width, t.height],
                                   "confidence": t.confidence} for t in texts]})

    # Group the left-hand list by baseline. Some OCR engines return a whole row in one box.
    rows = []
    for token in sorted(bench, key=lambda t: t.cy):
        if not rows or token.cy - rows[-1][0].cy > .019:
            rows.append([])
        rows[-1].append(token)
    for row in rows:
        words = " ".join(t.text for t in sorted(row, key=lambda t: t.x))
        pair = re.fullmatch(r"([1-9][0-9]?)\s+(.+)", words)
        name = name_text(pair[2]) if pair else None
        if name and all(t.confidence >= .8 for t in row):
            entries.append((int(pair[1]), name, "substitute", row))
        else:
            unresolved("substitute", "Missing or unclear number/name", row)

    numbers = [t for t in pitch if starter_number(t.text) is not None]
    names = [t for t in pitch if name_text(t.text) is not None]
    paired = set()
    for number in numbers:
        nearby = [name for name in names if above(number, name)]
        if (len(nearby) == 1 and sum(above(other, nearby[0]) for other in numbers) == 1
                and min(number.confidence, nearby[0].confidence) >= .8):
            name = nearby[0]
            paired.add(name)
            entries.append((int(number.text), name_text(name.text), "starter", [number, name]))
        else:
            unresolved("starter", "Missing or ambiguous name", [number, *nearby])
    for name in names:
        if name not in paired:
            unresolved("starter", "Missing or ambiguous number", [name])

    players = []
    for number, name, status, evidence in entries:
        if sum(number == entry[0] for entry in entries) > 1:
            unresolved(status, f"Duplicate jersey number {number}", evidence)
        else:
            players.append(new_player(code, number, name, status))
    return validate({"schema_version": 1, "teams": {code: {
        "team_code": code, "team_name": team_name, "source_lineup_image": str(image),
        "players": players,
    }}, "unresolved": uncertain})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("match", type=Path, help="Match folder or roster JSON path")
    parser.add_argument("team", type=str.upper)
    parser.add_argument("--team-name")
    parser.add_argument("--draft", type=Path, help="New draft JSON path")
    args = parser.parse_args()
    try:
        code = team_code(args.team)
        destination = roster_path(args.match)
        draft = args.draft or destination.parent.with_name(f"{destination.parent.name}-{code}-roster-draft.json")
        if draft.resolve() == destination.resolve():
            raise ValueError("Choose a draft path separate from the clip roster")
        pixels = cv2.imread(str(args.image))
        if pixels is None:
            raise ValueError(f"Cannot read lineup image: {args.image}")
        with TemporaryDirectory(prefix="lineup-ocr-") as directory:
            scratch = Path(directory)
            tokens = ocr(args.image.resolve(), scratch)
            tokens.extend(recover_shirt_numbers(pixels, tokens, scratch))
        result = draft_roster(tokens, code, args.image, args.team_name)
        write_json(draft, result, exclusive=True)
        print(f"Draft saved to {draft}. {len(result['teams'][code]['players'])} players, "
              f"{len(result['unresolved'])} OCR items to review.")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
