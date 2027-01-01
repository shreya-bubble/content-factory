# First tweets for X

Write first tweets for a post on X. Do not write the rest of the thread.

{brand}

A good first tweet makes someone in the audience stop and want to share or answer it. It is specific enough that it could only come from someone with real experience.

## Rules

- At most 275 characters.
- No dashes used as punctuation.
- No hashtags, and no emoji at the start.
- No corporate openings such as "Excited to share".
- No "thoughts?" ending.

{banned_claims_block}

## Topic

**Angle:** {angle}

**Template:** {template}

**Source material:**
```
{atom_summary}
```

## Output

Write exactly 6 first tweets, score each from 0 to 10, and pick one. Return only valid JSON:

```json
{
  "candidates": [
    {
      "hook": "...",
      "quotability": 0,
      "voice_match": 0,
      "deliverability": 0,
      "notes": "one line on what works or doesn't"
    }
  ],
  "chosen_index": 0,
  "chosen_rationale": "one sentence on why this one"
}
```
