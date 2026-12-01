def select_model(interaction_count, threshold=50):

    if interaction_count < 0:
        raise ValueError(
            "Interaction count cannot be negative."
        )

    if threshold < 1:
        raise ValueError(
            "Threshold must be at least 1."
        )

    if interaction_count == 0:
        return "popularity"

    if interaction_count <= threshold:
        return "cosine_cf"

    return "implicit_als"
