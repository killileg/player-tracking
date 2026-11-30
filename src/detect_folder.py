"""Run Roboflow player detection on extracted frames and save one JSON file."""

import argparse
import os
from pathlib import Path

from inference_sdk import InferenceConfiguration, InferenceHTTPClient
from inference_sdk.http.errors import HTTPClientError

from detect_players import detect_folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="Folder containing extracted frame_*.png files")
    parser.add_argument("output", type=Path, help="Output JSON path")
    parser.add_argument("--model-id", default=os.environ.get("ROBOFLOW_MODEL_ID", "football-player-detection_v3/1"))
    parser.add_argument("--player-class", action="append", help="Detection class to include, repeatable")
    args = parser.parse_args()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        parser.error("Set ROBOFLOW_API_KEY before running hosted inference")

    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com", api_key=api_key
    ).configure(InferenceConfiguration(api_key_transport="header"))
    classes = {label.casefold() for label in (args.player_class or ["player", "goalkeeper"])}
    try:
        detect_folder(
            args.frames, args.output,
            lambda image: client.infer(image, model_id=args.model_id), classes,
        )
    except HTTPClientError:
        parser.exit(1, "Roboflow inference failed. Check the model ID, API key, and connection.\n")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Saved frame detections to {args.output}")


if __name__ == "__main__":
    main()
