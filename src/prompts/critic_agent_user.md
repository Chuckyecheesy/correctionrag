USER QUESTION:
$question

<<<EVIDENCE parent_id="$parent_id" doc="$doc" section="$section">>>
$parent_text
<<<END parent_id="$parent_id">>>

CLAIM UNDER AUDIT
point: $point
exact_quote: $exact_quote
interpretation: $interpretation

DETERMINISTIC NEGATION FLAG: $negation_flag
(hits: $negation_hits)

Audit the claim against the full chunk. Return the JSON object now.
