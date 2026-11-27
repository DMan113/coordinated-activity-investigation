# Manual account checks (actor dimension)

Checked on 27 November 2026, about eight months after the posts were collected, by opening
each account's public "About" section while signed in to Facebook. Read-only: no account was
followed, messaged or engaged with.

Scope: the 24 accounts with any signal (19 flagged `high`/`medium`, 5 `low`) and, as a
comparison, the 7 unflagged accounts with 10 or more posts.

## What could and could not be checked

All accounts that are still reachable are **personal profiles in professional mode**, not
Pages. Profiles have no "Page transparency" section, so creation dates, admin countries and
name-change history were not available. What was recorded instead:

- whether the account is still reachable;
- whether the display name differs from the one in the dataset (`display_name_changed`);
- whether the URL handle or self-description contradicts the display name
  (`identity_mismatch`, e.g. a cricket-humour name on a handle about an Iranian military base);
- category, follower count, bio themes, self-declared country and links to other platforms.

Personal names that accounts switched to, phone numbers, e-mail addresses and exact handles
are deliberately left out of the table: they are not needed for the analysis and the
repository is public.

"Unavailable" means Facebook showed "this content isn't available right now". It can mean
removal by Meta, deletion or deactivation by the owner, or a restriction that hides the account
from this viewer; the check cannot tell these apart.

## Summary

| Group | Checked | Unavailable | Renamed (of reachable) | Identity mismatch (of reachable) |
|---|---|---|---|---|
| Flagged (high / medium) | 19 | 4 | 5 of 15 | 8 of 15 |
| Low | 5 | 4 | 0 of 1 | 0 of 1 |
| Unflagged comparison | 7 | 0 | 2 of 7 | 2 of 7 |

Differences between flagged and comparison accounts are not statistically significant with
these sample sizes (Fisher's exact test: unavailable p = 0.55, identity mismatch p = 0.38).
Renaming and monetisation-oriented bios occur in both groups.
