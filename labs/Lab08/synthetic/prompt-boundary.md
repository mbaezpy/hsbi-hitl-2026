
Generate {{n_examples}} synthetic customer-support messages for the following banking intent.

TARGET LABEL:
{{label}}

CLASS DESCRIPTION:
{{description}}

CLASS-BOUNDARY GUIDANCE

{{boundary_guidance}}

GENERATION OBJECTIVE

Focus on challenging examples that lie close to the boundaries between this intent and related banking intents.

Generate realistic messages that:
- Contain wording, context, or secondary details that could suggest a related intent.
- May describe consequences of the main problem or another banking activity affected by it.
- Do not always state the main problem using obvious keywords.
- Require understanding the customer's underlying problem rather than matching a single word or phrase.
- Still have one defensible primary intent corresponding to the target label.

Use the boundary guidance to distinguish the intended intent from neighboring classes.

Do not generate genuinely multi-intent messages with two independent problems of equal importance.

Do not create deliberately contradictory or unlabelable messages.

Vary the types of boundary situations rather than repeatedly contrasting the same two keywords.

Set "case_id" to null for every example.
