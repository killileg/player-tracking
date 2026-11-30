"""Local feature extraction with the published SoccerNet PRTReID checkpoint."""

import hashlib
import os

import numpy as np


CHECKPOINT_SHA256 = "1304562c4c930a4a54bbf2d44e221eb911fe31408f6875c5058b2d6ed621cf3b"


class PRTReID:
    def __init__(self, checkpoint):
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != CHECKPOINT_SHA256:
                raise ValueError("Checkpoint does not match the published SoccerNet distribution")
            stream.seek(0)

            os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
            import torch
            from prtreid.models import build_model
            from prtreid.tools.feature_extractor import FeatureExtractor
            from prtreid.utils.tools import extract_test_embeddings

            # The verified official archive includes a YACS config and training state.
            weights = torch.load(stream, map_location="cpu", weights_only=False)

        config = weights["config"]
        config.use_gpu = False
        config.model.pretrained = False
        config.model.bpbreid.test_use_target_segmentation = "none"
        state = {key.removeprefix("module."): value for key, value in weights["state_dict"].items()}
        classes = state["global_identity_classifier.classifier.weight"].shape[0]
        model = build_model(
            name=config.model.name, num_classes=classes, loss=config.loss.name,
            pretrained=False, use_gpu=False, config=config,
        )
        model.load_state_dict(state)
        self.device = "cpu"
        self.extractor = FeatureExtractor(
            config, device=self.device, image_size=(256, 128), model=model, verbose=False,
        )
        self.extract_embeddings = extract_test_embeddings
        self.normalize = torch.nn.functional.normalize

    def __call__(self, rgb_crops):
        output = []
        for start in range(0, len(rgb_crops), 16):
            prediction = self.extractor(rgb_crops[start:start + 16])
            # SoccerNet's baseline uses normalized global embeddings and model visibility.
            embeddings, visibility, *_ = self.extract_embeddings(prediction, ["globl"])
            normalized = self.normalize(embeddings, dim=-1).cpu().numpy()
            output.extend(zip(normalized, visibility.cpu().numpy()))
        return output


def appearance_distance(query, reference):
    query_embedding, query_visibility = query
    ref_embedding, ref_visibility = reference
    weights = np.sqrt(np.asarray(query_visibility, float) * ref_visibility)
    if not weights.any():
        return float("inf")
    distances = np.linalg.norm(query_embedding - ref_embedding, axis=-1)
    return float(np.average(distances, weights=weights))
