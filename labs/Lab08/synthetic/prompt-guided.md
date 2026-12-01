
Generate {{n_examples}} synthetic customer-support messages for the following banking intent.

TARGET LABEL:
{{label}}

CLASS DESCRIPTION:
{{description}}

SCENARIO COVERAGE

Generate messages across the following predefined scenarios.

{{cases_with_counts}}

For each scenario:
- Generate exactly the specified number of messages.
- Represent different customer situations and different ways of expressing the problem.
- Avoid producing several near-identical paraphrases.
- Preserve the target intent even when related banking problems are mentioned.

CLASS-BOUNDARY GUIDANCE

{{boundary_guidance}}

Use the boundary guidance to keep the intended label meaningful and to include realistic near-boundary situations.

Do not simply repeat the scenario descriptions in the messages.

Set "case_id" to the identifier of the scenario used for each example.

Return exactly {{n_examples}} examples in total.
