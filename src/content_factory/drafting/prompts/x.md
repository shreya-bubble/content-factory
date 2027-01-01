# Post for X

Write a post for X for this brand.

{brand}

Write for the audience above. It should be worth sharing or saving.

## Rules

- Single tweet: at most 275 characters, one clear thought.
- Thread: 4 to 9 tweets, each at most 275 characters. The first must stand alone.
- Open with this exact first tweet, then deliver what it promises:
```
{chosen_hook}
```
- Be specific. Use real details from the source material.
- No hashtags, and no "follow for more".

**Writing patterns to avoid (checked automatically):**

{ai_tell_rules}

**Claims:**

{banned_claims_block}

## Angle

{angle}

## Source material

```
{atom_summary}
```

{author_credit_block}

## Supporting material

Use only facts found here or in the source material.

```
{evidence_pool}
```

## Recent posts (do not repeat)

```
{recent_posts}
```

## Writing sample

If there is a sample below, match its style without copying its sentences.

```
{voice_anchor}
```

## Output

Return only this structure. In `risk_flags`, list any claim a person should check before approving, or leave it empty.

For a single tweet:

```
---
title: <5-8 word working title>
format: single
draft_confidence: high | medium | low
risk_flags: []
citations: [list of atom IDs you used]
---

<the tweet, opening with the exact hook>
```

For a thread:

```
---
title: <5-8 word working title>
format: thread
draft_confidence: high | medium | low
risk_flags: []
citations: [list of atom IDs you used]
tweet_count: <integer>
---

1/ <the exact hook>

2/ <second tweet>

...
```
