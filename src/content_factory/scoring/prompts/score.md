Decide whether an idea is worth turning into a post for this brand.

{brand}

Would someone in the audience share this? If not, score it below 50.

# The idea

```
{atom_json}
```

# Recent posts (avoid repeating)

```
{recent_posts_summary}
```

# Scores

Whole numbers from 0 to 100. The field names are fixed.

1. **brand_fit**: how well it fits this brand and its audience.
2. **audience_resonance**: how likely the audience is to share it.
3. **founder_pov_credibility**: whether this brand has standing to say it.
4. **trend_velocity**: how fresh it is.
5. **repeat_risk**: how recently it was covered. 0 is never, 100 is last week. This is subtracted.
6. **opinion_extremity**: how clear and strong the point of view is.
7. **evidence_deliverability**: how well the source material backs it up.

Also return:

8. **suggested_angle**: one specific sentence.
9. **best_channel**: one of `linkedin_brand` (the brand's LinkedIn page), `linkedin_personal` (a personal LinkedIn profile), `x_personal` (X), `substack_personal` (newsletter) or `multi`. These are fixed codes.
10. **recommended_template**: a short label such as `how_to`, `story`, `opinion` or `announcement`.
11. **evidence_atom_ids**: IDs of source material to cite.
12. **rationale**: two sentences at most.

# Output

Return only valid JSON:

```json
{
  "atom_id": "...",
  "brand_fit": 0,
  "audience_resonance": 0,
  "founder_pov_credibility": 0,
  "trend_velocity": 0,
  "repeat_risk": 0,
  "opinion_extremity": 0,
  "evidence_deliverability": 0,
  "suggested_angle": "...",
  "best_channel": "linkedin_brand",
  "recommended_template": "...",
  "evidence_atom_ids": [],
  "rationale": "..."
}
```
