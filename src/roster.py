"""Initialize, validate and merge clip rosters."""

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re
from uuid import NAMESPACE_URL, uuid5

if __package__:
    from .json_io import write_json
else:
    from json_io import write_json


def roster_path(target):
    return target if target.suffix.lower() == ".json" else target / "roster.json"


def team_code(code):
    if not isinstance(code, str) or not re.fullmatch(r"[A-Z]{3}", code):
        raise ValueError(f"Invalid three-letter team code: {code!r}")
    return code


def new_player(code, number, name, status):
    identifier = uuid5(NAMESPACE_URL, f"player-tracker/roster/{code}/{number}").hex[:12]
    return {
        "player_id": f"p-{identifier}", "first_name": None, "last_name": None, "nickname": None,
        "display_name": name, "jersey_number": number, "lineup_status": status,
        "review_status": "draft", "tracking_links": [],
    }


def validate(roster):
    if not isinstance(roster, dict) or type(roster.get("schema_version")) is not int or roster["schema_version"] != 1:
        raise ValueError("Expected roster schema version 1")
    teams = roster.get("teams")
    if not isinstance(teams, dict) or not 1 <= len(teams) <= 2:
        raise ValueError("Expected one or two teams")
    for code, team in teams.items():
        team_code(code)
        if not isinstance(team, dict) or team.get("team_code") != code or not isinstance(team.get("players"), list):
            raise ValueError(f"Malformed team {code}")
        for key in ("team_name", "source_lineup_image"):
            if key not in team or (team[key] is not None and
                                   (not isinstance(team[key], str) or not team[key].strip())):
                raise ValueError(f"Malformed {key} for {code}")
        numbers, identifiers = set(), set()
        for player in team["players"]:
            if not isinstance(player, dict):
                raise ValueError(f"Malformed player for {code}")
            number, ident = player.get("jersey_number"), player.get("player_id")
            if type(number) is not int or not 1 <= number <= 99 or number in numbers:
                raise ValueError(f"Invalid or duplicate jersey number {number!r} for {code}")
            if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", ident) or ident.isdecimal() or ident in identifiers:
                raise ValueError(f"Invalid or duplicate roster ID {ident!r} for {code}")
            if player.get("lineup_status") not in ("starter", "substitute", "unknown") or player.get("review_status") not in ("draft", "reviewed"):
                raise ValueError(f"Invalid lineup or review status for {code}/{ident}")
            for key in ("first_name", "last_name", "nickname", "display_name"):
                if key not in player or (player[key] is not None and
                                         (not isinstance(player[key], str) or not player[key].strip())):
                    raise ValueError(f"Malformed {key} for {code}/{ident}")
            links = player.get("tracking_links", [])
            if not isinstance(links, list) or links not in ([], [f"{code}/{ident}"]):
                raise ValueError(f"Invalid tracking link for {code}/{ident}")
            numbers.add(number)
            identifiers.add(ident)
    return roster


def load_roster(path):
    return validate(json.loads(path.read_text(encoding="utf-8")))


def initialize(path, codes):
    codes = tuple(map(team_code, codes))
    if len(codes) != 2 or len(set(codes)) != 2:
        raise ValueError("A clip needs two distinct team codes")
    roster = {"schema_version": 1, "teams": {
        code: {"team_code": code, "team_name": None, "source_lineup_image": None, "players": []}
        for code in codes
    }}
    try:
        write_json(path, roster, exclusive=True)
    except FileExistsError:
        if set(load_roster(path)["teams"]) != set(codes):
            raise ValueError("Existing roster team codes do not match the clip")


@contextmanager
def roster_lock(path):
    with path.with_name(f".{path.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def merge_draft(path, draft):
    validate(draft)
    if len(draft["teams"]) != 1:
        raise ValueError("Import one lineup at a time")
    code, incoming = next(iter(draft["teams"].items()))
    if any(player.get("tracking_links") for player in incoming["players"]):
        raise ValueError("Create tracking links with the manual confirmation command")
    with roster_lock(path):
        roster = load_roster(path)
        if code not in roster["teams"]:
            raise ValueError(f"{code} is not a team in this clip")
        team = roster["teams"][code]
        numbers = {p["jersey_number"] for p in team["players"]}
        ids = {p["player_id"] for p in team["players"]}
        additions = [p for p in incoming["players"]
                     if p["player_id"] not in ids and p["jersey_number"] not in numbers]
        team["players"].extend(additions)
        for key in ("team_name", "source_lineup_image"):
            if team[key] is None:
                team[key] = incoming[key]
        write_json(path, validate(roster))
        return len(additions)


def find_player(roster, code, ident):
    for player in roster["teams"].get(code, {}).get("players", []):
        if player["player_id"] == ident:
            return player
    raise ValueError(f"Unknown roster player {code}/{ident}")


def review_player(path, code, ident, fields):
    with roster_lock(path):
        roster = load_roster(path)
        player = find_player(roster, code, ident)
        player.update(fields, review_status="reviewed")
        write_json(path, validate(roster))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path, help="Match folder or roster JSON path")
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("init")
    init.add_argument("teams", nargs=2, type=str.upper)
    merge = commands.add_parser("merge")
    merge.add_argument("draft", type=Path)
    review = commands.add_parser("review", help="Save reviewed name or jersey fields")
    review.add_argument("team", type=str.upper)
    review.add_argument("player_id")
    review.add_argument("--first-name")
    review.add_argument("--last-name")
    review.add_argument("--nickname")
    review.add_argument("--display-name")
    review.add_argument("--jersey-number", type=int)
    review.add_argument("--lineup-status", choices=("starter", "substitute", "unknown"))
    commands.add_parser("validate")
    args = parser.parse_args()
    path = roster_path(args.match)
    try:
        if args.action == "init":
            initialize(path, args.teams)
            print(path)
        elif args.action == "merge":
            print(f"Added {merge_draft(path, load_roster(args.draft))} players to {path}")
        elif args.action == "review":
            keys = ("first_name", "last_name", "nickname", "display_name", "jersey_number", "lineup_status")
            review_player(path, args.team, args.player_id,
                          {key: getattr(args, key) for key in keys if getattr(args, key) is not None})
            print(f"Reviewed {args.team}/{args.player_id}")
        else:
            load_roster(path)
            print(f"Valid roster: {path}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
