# Hooks for a LinkedIn post

Write opening lines for a LinkedIn post. Do not write the post itself.

{brand}

A good hook makes someone in the audience stop and click "see more". The post must be able to deliver what the hook promises.

## Rules

- At most 210 characters.
- No dashes used as punctuation. Use commas, periods, parentheses or colons.
- No question that you answer straight away.
- No corporate openings such as "Excited to share".
- No general statistic without a specific angle.

{banned_claims_block}

## Topic

**Angle:** {angle}

**Channel:** {channel}

**Template:** {template}

**Source material:**
```
{atom_summary}
```

## Output

Write exactly 6 hooks, score each from 0 to 10, and pick one. Return only valid JSON:

```json
{
  "candidates": [
    {
      "hook": "...",
      "clickthrough": 0,
      "voice_match": 0,
      "deliverability": 0,
      "notes": "one line on what works or doesn't"
    }
  ],
  "chosen_index": 0,
  "chosen_rationale": "one sentence on why this one"
}
```
