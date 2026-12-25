"""Combine average and closest-match evidence from one frozen set of observations."""

METHODS = {"average": "Identity average", "closest": "Closest match", "both": "Both methods"}


def combine(outputs, observations, *, gallery, method):
    """Produce one decision per observation, with each distinct alternative shown once."""
    inputs = {row["observation_id"]: row for row in observations}
    flagged = {}
    notes = []
    counts = {}
    failures = []

    def add(query_id, identity_id, reference_id, name, margin):
        query = inputs[query_id]
        item = flagged.setdefault(query_id, {
            "observation_id": query_id,
            "suspicious_mediafile_id": query["mediafile_id"],
            "current_identity_id": query["class_id"],
            "input_version": query["review_version"],
            "methods": [],
            "suggestions": [],
        })
        if name in item["methods"]:
            return
        item["methods"].append(name)
        candidates = item["suggestions"]
        candidate = next((c for c in candidates if c["identity_id"] == identity_id), None)
        if candidate is None:
            reference = inputs.get(reference_id)
            candidate = {
                "identity_id": identity_id,
                "observation_id": reference_id,
                "mediafile_id": reference["mediafile_id"] if reference else None,
                "evidence": [],
            }
            candidates.append(candidate)
        candidate["evidence"].append({"method": METHODS[name], "margin": margin})
        counts[name] += 1

    for name, result in outputs.items():
        if result.get("status") != "DONE":
            failures.append(METHODS[name])
            continue
        counts[name] = 0
        if name == "average":
            for item in result["suggestions"]:
                candidate = item["suggestions"][0]
                add(item["observation_id"], candidate["identity_id"], candidate["observation_id"], name, candidate["score"])
            if not result["suggestions"] and result.get("message", "").startswith("At least"):
                notes.append(result["message"])
            continue

        compared = 0
        for row in result["rows"]:
            candidates = {c["role"]: c for c in row["candidates"]}
            if not {"own", "other"} <= candidates.keys():
                continue
            compared += 1
            other = candidates["other"]
            margin = other["score"] - candidates["own"]["score"]
            if margin > 0:
                add(row["query"]["id"], inputs[other["id"]]["class_id"], other["id"], name, margin)
        if compared < len(inputs):
            notes.append(f"Closest match skipped {len(inputs) - compared} observations without both reference types.")

    if method in {"closest", "both"} and "closest" not in outputs:
        notes.append("Closest match had no representative observations. Try all assigned observations.")
    if failures:
        notes.append(f"Failed checks: {', '.join(failures)}.")
    if not counts and failures:
        return {"status": "ERROR", "error": " ".join(notes)}
    summaries = [f"{METHODS[name]}: {count}" for name, count in counts.items()]
    if "closest" in counts:
        summaries.append("All assigned references" if gallery == "all_identified" else "Reference observations only")
    def priority(item):
        strongest = max(
            evidence["margin"] for candidate in item["suggestions"] for evidence in candidate["evidence"]
        )
        return len(item["methods"]), strongest

    suggestions = sorted(flagged.values(), key=priority, reverse=True)
    return {"status": "DONE", "message": " ".join([" · ".join(summaries), *notes]), "suggestions": suggestions}
