"""Turn a cluster's metrics into plain-language reasons a reviewer can check."""


def explain(m, max_items=5):
    s = []  # (strength, sentence)
    tight = m.get("tightness", 0)
    if m["z_sync"] > 10 or m.get("tight_excess", 0) > 0.5:
        s.append((m["z_sync"] / 3 + tight,
                  f"{tight:.0%} of posts landed within {m.get('tight_sec', 10)} s of another member's post "
                  f"(synchrony z = {m['z_sync']:.1f} vs random same-topic groups)"))
    if m.get("template_hashtags", 0) > 0.3:
        s.append((2 * m["template_hashtags"],
                  f"{m['template_hashtags']:.0%} of posts use an identical hashtag sequence"))
    if m["z_content"] > 3:
        s.append((m["z_content"] / 4,
                  f"Messages are unusually similar to each other (mean similarity "
                  f"{m['mean_cosine']:.2f}, z = {m['z_content']:.1f})"))
    if m.get("coherence") is not None and m["coherence"] > 0.6:
        s.append((2 * m["coherence"],
                  f"The content model rates the messaging {m['coherence']:.0%} likely templated"))
    if m.get("internal_repost_share", 0) > 0.3:
        s.append((2 * m["internal_repost_share"],
                  f"{m['internal_repost_share']:.0%} of reposts stay inside the group"
                  + (f", concentrated on a few hub accounts (Gini {m['amplification_gini']:.2f})"
                     if m.get("amplification_gini", 0) > 0.6 else "")))
    if m.get("co_link_share", 0) > 0.2:
        s.append((2 * m["co_link_share"], f"{m['co_link_share']:.0%} of posts share the same link"))
    fa = m["frac_anomalous"]
    if fa > 0.3:
        s.append((3 * fa, f"{fa:.0%} of accounts have anomalous profiles or posting rhythm"))
    spread = m.get("creation_spread_days")
    spread = 9999 if spread is None else spread
    if spread < 60:
        s.append((2.5, f"Accounts were created within about {max(spread * 2, 1):.0f} days of each other"))
    if m.get("username_template_share", 0) > 0.3:
        s.append((2 * m["username_template_share"],
                  f"{m['username_template_share']:.0%} of usernames follow one template (name + digits)"))
    if m.get("ooc_excess", 0) > 1.5:
        s.append((m["ooc_excess"] / 2, "Many accounts are posting far more than their own usual rate"))
    if fa < 0.2 and spread > 365:
        s.append((1.5, f"Accounts look like real, independent people: {1 - fa:.0%} normal profiles, "
                       f"created over {spread / 365 * 2:.0f}+ years"))
    if m.get("density", 0) > 0.3 and not s:
        s.append((m["density"], f"Accounts are densely linked by shared reposts and timing "
                                f"(density {m['density']:.2f})"))
    if not m.get("authenticity_assessed", True):
        s.append((9, "No profile data or posting history for these accounts, so authenticity "
                     "could not be judged; a reviewer should decide"))
    elif m.get("profile_coverage", 1) < 0.5:
        s.append((2.6, f"Only {m['profile_coverage']:.0%} of accounts have profile data, "
                       "so the authenticity score is less certain"))
    s.sort(key=lambda t: -t[0])
    return [t[1] for t in s[:max_items]] or ["No single strong signal; scores are close to baseline"]
