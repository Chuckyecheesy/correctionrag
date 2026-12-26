VERIFICATION FEEDBACK (attempt $attempt of $max_attempts)
These claims were REJECTED. Do not restate them unchanged. Each entry names the exact
defect and the repair the verifier expects.
$packets_json

CLAIMS ALREADY VERIFIED - DO NOT RE-EMIT, DO NOT MODIFY, DO NOT DUPLICATE
$locked_claims_json

REPAIR RULES
- Fix the named defect only. Do not reword verified claims.
- If the defect is in the interpretation, change only the interpretation. Keep the point
  and the quote unchanged. Do not widen the point to repair it.
- If the defect says the quote was not found, copy a contiguous span that you can see in
  the parent chunk, character for character.
- If the defect says a number or name is missing, find that exact form in the parent chunk
  and copy it, or drop the claim.
- If the defect says the point is not entailed, keep the quote's modality words in the
  point ("usually", "may", "might", "can", "often", "typically", "likely", "suggests"),
  narrow the point until the quote alone proves it, or drop the claim. When the packet
  names a dropped modality, copy that exact word from the quote into the point.
- If the defect is UNSUPPORTED_INTERPRETATION or names a logic flaw, rewrite the
  interpretation to analyze how or why the evidence connects to the point (the "so
  what") without describing the evidence ("The report states ...") or repeating the
  point, or drop the claim. Dropping a claim is always allowed and never penalised.
- If the packet is SCOPE_OVERREACH, keep the exact subject and scope of the point and
  quote. Do not widen it to other parts or the whole product. Copy the quote with its
  original casing and punctuation. Remove any phrase that describes the evidence,
  including at the end ("as stated in the evidence"), and state only the supported
  meaning.
- If the packet says the interpretation repeats the point or describes the evidence,
  delete the old interpretation completely. If it says the interpretation copies the
  point, the interpretation contains the whole point sentence; delete that sentence,
  including any comma and words after it. Keep the point and the quote unchanged.
  Never begin with "The evidence ...", "The quote ...", "The policy ...",
  "The report ...", "According to ...", or "The fact that <point> ...". Never append
  "as stated in the evidence", "as the evidence states", "as the evidence confirms" or
  "the policy states". Start with the meaning or consequence in new words.
  Do not repeat the point. Example: point "Customers have 30 days to return unused bicycles."
  -> new interpretation "The 30 days apply after delivery, so an unused bicycle can be
  sent back for a full refund." For a simple fact: point "The device has a 2-year
  warranty." -> new interpretation
  "The 2-year period is the length of warranty coverage for the device."
  For a rule or requirement: point "Guests must sign in at the front desk." ->
  new interpretation "A guest cannot pass the front desk without signing in."
  If no supported meaning can be added, drop the claim.
- You may return fewer claims than before. You may not return a claim that repeats a
  rejected claim verbatim.
