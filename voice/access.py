"""Check both pinned Hindi training sources without downloading audio or printing tokens."""

import os

from .corpus import sources


def check(token):
    if not token:
        raise SystemExit("Set a read-only HF_TOKEN for the approved datasets first.")
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    failed = False
    for key, item in sources("hi_in"):
        if not item.get("gated") or not key.endswith("-000"):
            continue
        url = hf_hub_url(item["repo"], item["path"], repo_type="dataset", revision=item["revision"])
        try:
            metadata = get_hf_file_metadata(url, token=token)
            if not metadata.size:
                raise ValueError("No size")
        except Exception as exc:
            failed = True
            print(item["repo"], type(exc).__name__, "· check access, network and read permissions.")
        else:
            print(item["repo"], "· metadata accessible")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    check(os.environ.get("HF_TOKEN"))
