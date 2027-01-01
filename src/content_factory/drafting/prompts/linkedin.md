# LinkedIn post

Write a LinkedIn post for this brand.

{brand}

Write for the audience above. If they would not find it useful enough to forward, it has failed.

## Rules

- At most 2,900 characters. Aim for 300 to 450 words.
- Open with this exact hook, then deliver what it promises:
```
{chosen_hook}
```
- Be specific. Use real details from the source material.
- At most 3 hashtags and 1 emoji, at the end, or none.
- End with one clear action for the reader.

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

```
---
title: <5-8 word working title>
hook: <the exact hook you were given>
draft_confidence: high | medium | low
risk_flags:
  - "<claim to check, and why>"
citations: [list of atom IDs you used]
word_count: <integer>
---

<the full post, opening with the exact hook>
```
