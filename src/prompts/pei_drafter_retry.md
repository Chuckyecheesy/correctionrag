VERIFICATION FEEDBACK (attempt $attempt of $max_attempts)
These claims were REJECTED. Do not restate them unchanged. Each entry names the exact
defect and the repair the verifier expects.
$packets_json

CLAIMS ALREADY VERIFIED - DO NOT RE-EMIT, DO NOT MODIFY, DO NOT DUPLICATE
$locked_claims_json

REPAIR RULES
- Fix the named defect only. Do not reword verified claims.
- If the defect says the quote was not found, copy a contiguous span that you can see in
  the parent chunk, character for character.
- If the defect says a number or name is missing, find that exact form in the parent chunk
  and copy it, or drop the claim.
- If the defect says the point is not entailed, narrow the point until the quote alone
  proves it.
- If the defect is UNSUPPORTED_INTERPRETATION or names a logic flaw, rewrite the
  interpretation to analyze how or why the evidence connects to the point (the "so
  what") without describing the evidence ("The report states ...") or repeating the
  point, or drop the claim. Dropping a claim is always allowed and never penalised.
- You may return fewer claims than before. You may not return a claim that repeats a
  rejected claim verbatim.
