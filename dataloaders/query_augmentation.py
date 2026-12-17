"""Read the same MSRVTT augmentation JSON format used by CLIPKG4Vid_MUSE."""

import json
import warnings


def load_query_variants(path, video_ids, sentences, fqs_k):
    if fqs_k < 1:
        raise ValueError("fqs_k must be >= 1 when aug_json_path is provided")
    with open(path, encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("Augmentation JSON must be an object keyed by video_id")

    variants = []
    fallback_count = padded_count = 0
    for video_id, sentence in zip(video_ids, sentences):
        entry = data.get(str(video_id), {})
        augment = []
        if isinstance(entry, list):
            augment = entry
        elif isinstance(entry, dict):
            for caption in entry.values():
                if isinstance(caption, dict) and caption.get("original") == sentence:
                    augment = caption.get("augment", [])
                    break
            # Preserve MUSE's first-caption fallback when no matching
            # augmentation was found, but make its use visible to the user.
            if not augment and entry:
                first_caption = next(iter(entry.values()))
                if isinstance(first_caption, dict):
                    augment = first_caption.get("augment", [])
                    fallback_count += 1
        else:
            raise ValueError("Invalid augmentation entry for video {}".format(video_id))
        if not isinstance(augment, list) or any(
                not isinstance(text, str) or not text.strip() for text in augment[:fqs_k]):
            raise ValueError("Expected a list of nonempty augmented strings for {}".format(video_id))
        selected = augment[:fqs_k]
        if len(selected) < fqs_k:
            padded_count += 1
            selected = selected + [sentence] * (fqs_k - len(selected))
        variants.append([sentence] + selected)

    if fallback_count or padded_count:
        warnings.warn(
            "IGSA: {} queries used first-caption fallback; {} queries had fewer "
            "than {} augmentations and were padded with the original query "
            "(same fallback policy as MUSE). Check JSON/split alignment.".format(
                fallback_count, padded_count, fqs_k),
            UserWarning,
        )
    return variants
