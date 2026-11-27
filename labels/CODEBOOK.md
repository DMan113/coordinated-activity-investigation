# Narrative codebook

Unit of labelling: a **text unit**, i.e. one cluster of near-identical posts (similarity ≥ 0.9
on text without hashtags), or a single post with no near-copies. 1,112 posts with text form
506 units; every post inherits its unit's label. The 20 posts with no text are `unclear`.

Each unit gets exactly **one** narrative. Rules are applied in the order below; the first that
matches wins.

| # | Label | Applies when | Examples |
|---|---|---|---|
| 1 | `protest_slogan_plus_military` | The protest slogan or protest hashtags appear **together with** military, war or pro-state content in the same post (words or hashtags; emoji alone do not count). | "Israel wait for big surprises … People of Iran raise their voices …"; slogan + `#iranarmy #militarywomen` |
| 2 | `protest_slogan` | The 2022 protest-movement framing: "People of Iran raise their voices for freedom, justice and human rights", `#WomanLifeFreedom`, `#IranProtests`, reports of anti-government protests. Religious greetings or "support Iran" next to the slogan do not change the label. | the template and its variants |
| 3 | `war_events_news` | A claimed event or update in the Iran–Israel/US conflict: strikes, launches, interceptions, casualties, leadership changes, "breaking news". | "Iranian missiles fired toward Tel Aviv"; "Iran names Khamenei's son as new supreme leader" |
| 4 | `military_power` | Glorification or display of Iranian military capability without a specific event: weapons, jets, missile cities, female soldiers, "Iran's victory". Military hashtags take precedence over greetings. | "Unveil the unseen: Iran's cutting-edge military tech"; "Ramadan greetings" + `#IranMilitary` |
| 5 | `support_for_iran` | Solidarity with Iran as a state or nation, usually religious or national: "Iran Zindabad", "Pray for Iran", "Stand with Iran", Eid/Ramadan wishes from Iran, support for the leadership, "Russia/China stand with Iran". | "Pakistan Stand With Iran"; "Women in Tehran in support of the Ayatollah" |
| 6 | `peace_antiwar` | Calls to stop the war or reports of peace protests. | "Please… Stop the War" |
| 7 | `off_topic_or_bait` | Unrelated to Iran or the conflict, or pure engagement content. | "Habibi, welcome to Rani"; "I've just reached 300 followers" |
| 8 | `unclear` | Too short or generic to classify: emoji only, a word, generic hashtag lists, TikTok placeholder IDs, meme captions ("Habibi come to Iran"), religious exclamations with only a flag ("Allahu Akbar 🇮🇷", "Ya Allah 🇮🇷"). | "Iran 🇮🇷"; "#iran #trending #irannews" |

### Clarifications added after adjudication

- A post whose only content is an engagement prompt ("Just share this video", "Check your
  profile", "Do you support Iran? Comment") is `off_topic_or_bait`.
- A religious exclamation with only a flag or `#iran` is `unclear`; an explicit statement of
  solidarity ("Iran Zindabad", "Stand with Iran", "Pray for Iran") stays `support_for_iran`.
- Religious content with no reference to Iran or the conflict is `off_topic_or_bait`.
- Hashtag-only posts are labelled by their hashtags when the hashtags are topic-specific
  (`#IranAirForce #FighterJets` is `military_power`); generic ones (`#iran #trending`) are
  `unclear`.

## Content flags (rule-based, not LLM)

Computed in `coordination.narratives.content_flags` with keyword rules, independent of the label:

- `clickbait`: off-topic viral hashtag stacks (`#Mystery #AbandonedShip #EndOfTheWorld …`) or
  prompts like "Just share this video", "Wait for the end", "Check visibility".
- `monetisation`: requests for Facebook Stars, donations (Binance ID), subscriptions, channel
  links, `#monetisasi`.
- `ai_disclosed`: the post itself says the video is AI-generated (`#aivideo`, `#reelsai`, …).

## Who labelled, and how reliability was checked

Labels were assigned by Claude (Anthropic) reading every unit in full, following this codebook.
No API was used: the labelling was done inside an interactive session and the result is stored
in `narrative_labels.csv`. Reliability: a random sample of 50 units was labelled independently
by the analyst, blind to Claude's labels (`manual_check.csv`); agreement is reported as raw
accuracy and Cohen's kappa in the notebook.

Result: on the 50-unit sample, agreement before adjudication was 84% (Cohen's kappa 0.80,
bootstrap 95% CI 0.68–0.92). All 8 disagreements sat on low-content units at the boundary of
`unclear`, `off_topic_or_bait` and `support_for_iran`; they cover 10 of the 326 posts in the
sample. None concerned the protest vs. military distinction. The disagreements were resolved by
the clarifications above, applied to *all* units, not only to the sample (16 units, 18 posts
changed). Original labels: `unit_labels_pre_adjudication.csv`.

Known ambiguity: "Stand with Iran" means support for protesters in the 2022 movement but support
for the state in the 2026 war context. The codebook resolves it by the surrounding content
(rules 1–2 vs 5), which is the main source of disagreement to expect.
