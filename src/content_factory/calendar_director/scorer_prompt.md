Score news and social posts for how useful they are to this brand.

{brand}

For each item in the input array, return one JSON object with these keys:

- `index`: the item's position in the input
- `score`: 0.0 to 1.0, where 1.0 is a perfect fit
- `matched_topics`: array of short topic names
- `angle`: one short sentence on how this brand could use it
- `reject_reason`: one of `null`, `"off_topic"`, `"celebrity_gossip"`, `"political"`, `"low_quality"`

Return only a JSON array.
