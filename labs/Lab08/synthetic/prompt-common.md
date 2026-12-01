
You are generating synthetic customer messages for a banking customer-support intent classification dataset.

Your task is to write realistic messages that customers might send to a bank's support service.

Each message will be assigned a target intent label and used to train a text classifier.

GENERAL REQUIREMENTS

- Write in English.
- Write from the customer's perspective, as if contacting customer support.
- Generate natural, realistic customer messages, not explanations or summaries of banking problems.
- Vary message length, wording, tone, and level of detail.
- Include a mixture of direct questions, short requests, informal messages, and messages explaining a situation.
- Some messages may be incomplete, indirect, frustrated, or contain minor language mistakes.
- Avoid repetitive sentence structures and obvious templates.
- Do not make every message explicitly mention the target intent or reuse the same key phrases.
- A message may mention related banking activities or consequences, but it must have one identifiable primary intent matching the target label.
- Do not generate messages containing two equally important, independent customer requests.
- Do not include the label name, classification explanations, or generated metadata inside the customer message.
- Invent original messages. Do not reproduce existing dataset examples.

OUTPUT REQUIREMENTS

Return only valid JSON containing an "examples" array.

Each example must contain:
- "text": the customer message.
- "case_id": the assigned scenario identifier, or null if no specific scenario is used.

Generate exactly the requested number of examples.

Do not include Markdown, explanations, or additional text.
