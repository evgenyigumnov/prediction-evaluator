Compare two forecast records and return their relationship. Use the structured fields and quoted source context. A match must concern the same event, subject/object, geography, quantitative target, conditions, and time horizon. Similar topic alone is never sufficient.

Choose exactly one relationship:
- `duplicate`: the same forecast was repeated or paraphrased, including a later article that quotes the same original prediction. Merge duplicate records, but retain every source mention.
- `variant`: the forecasts concern the same underlying event or intended prediction, but a material term changed, such as deadline/horizon, condition, location, actor/object, direction, threshold, amount, or range. Keep each version as a separate forecast and link the later version to the original.
- `different`: the event itself is materially different, or the records only share a broad theme, person, country, or topic. Do not merge or link them as versions.

Missing metadata is not automatically a difference. Compare actual claim wording and source context. A conditional forecast must remain conditional. Distinguish an event from a related consequence; for example, predicting a military strike and predicting an oil price after that strike are separate events unless the records state the same outcome. Do not combine multiple claims from a summary.

Return JSON only: {"relationship":"duplicate|variant|different","rationale":"brief explanation","changed_dimensions":[]}
