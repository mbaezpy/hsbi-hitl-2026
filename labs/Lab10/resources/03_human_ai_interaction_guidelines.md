# Guidelines for Designing AI-Assisted Decisions
Student reference sheet | Based on Amershi et al. (2019)

## 1. Why these guidelines matter

A technically accurate model does not automatically make a useful AI-assisted system. A person must understand what the system offers, assess its output in the context of a task, and be able to respond when the output is unsuitable.

Amershi et al. proposed 18 guidelines for Human–AI Interaction, synthesizing earlier research and validating the guidelines through a multi-stage study. The guidelines provide a vocabulary for designing and critiquing AI-enabled interfaces. They are not a complete design process, nor do they guarantee that a particular interface will improve human performance.

**Our focus in Week 10:** How can we help a person make an informed judgment about AI-generated information? The goal is appropriate reliance: using assistance when it is useful and questioning or rejecting it when it is not.

## 2. Where the guidelines fit

The original framework groups guidelines by four broad moments of interaction. The following descriptions are paraphrased; the Week 10 selection is a course-specific emphasis.

| Stage | Guidelines emphasized in Week 10 | Other guidelines in the original framework |
| --- | --- | --- |
| Initially | **G1** Capabilities; **G2** Expected performance | — |
| During interaction | **G4** Relevant information | G3 Timing; G5 Social norms; G6 Social bias |
| When wrong | **G9** Correction; **G10** Limited assistance under uncertainty; **G11** Reasons for system behavior | G7 Invoking assistance; G8 Dismissing assistance |
| Over time | — | G12 Recent interaction history; G13 Learning from behavior; G14 Cautious adaptation; G15 Granular feedback; G16 Consequences of actions; G17 Global controls; G18 Changes to the system |

Week 11 will extend our perspective to initiative, control and coordination. The selection above does not imply that the other guidelines are unimportant or mutually exclusive.

## 3. Six guidelines for supporting human judgment

The explanations, design questions, examples and cautions below are teaching interpretations and applications of the published guidelines, not additional claims or findings from the original paper.

### G1 — Communicate system capabilities

**Meaning.** Help people understand what the AI can and cannot do, including the scope of the task and the kind of output it produces.

**Why it matters.** A user may attribute capabilities to the system that it does not have. An interface that looks like a complete answer may actually present only a limited prediction or extraction.

**Design questions**

- What task does the user believe the AI is performing? Is that belief accurate?
- Is it clear which inputs, categories or documents the system covers?
- Can the user distinguish the AI's contribution from the judgment they still need to make?

**Example.** A banking classifier identifies the likely intent of a request; it does not resolve the banking problem. An extraction tool may summarize selected documents without establishing a complete or current patient history.

**Watch out:** A capability statement is not a performance guarantee. G1 concerns the scope of assistance; G2 concerns how reliably that assistance works.

### G2 — Communicate expected performance and limitations

**Meaning.** Help users form realistic expectations about the reliability of AI assistance and the possibility of mistakes.

**Why it matters.** Users may accept a plausible output too readily or reject useful assistance because of a previous error. Both overreliance and underreliance can reduce the benefit of the system.

**Design questions**

- What kinds of mistakes should users expect?
- Does the interface imply greater reliability or completeness than the evidence supports?
- If confidence is shown, what does the score mean, and is it meaningful for this task?

**Example.** A classifier reports a predicted class probability of 90%. This is not automatically a 90% probability of correctness. Reliability should be assessed on appropriate validation data; even well-calibrated predictions can be wrong.

**Watch out:** Overall model accuracy can conceal poor performance on particular inputs or groups. A disclaimer or confidence score alone does not establish appropriate reliance.

### G4 — Present information relevant to the current task

**Meaning.** Select information according to what the person is trying to accomplish, rather than displaying everything the model can produce.

**Why it matters.** Additional information can consume attention without improving a decision. A model developer and a person using the model's output may have very different information needs.

**Design questions**

- What judgment must the human make, and what information would help?
- What context or independent evidence is necessary to assess the output?
- Which information should be prominent, optional or omitted?

**Example.** For a request-routing operator, alternative intent labels and category definitions may help distinguish ambiguous requests. Feature contributions might instead be useful to a developer investigating why the classifier makes errors.

**Watch out:** Relevance is not the same as visual attractiveness or amount of detail. A compact, convincing explanation may still omit the information required to verify a claim.

### G9 — Facilitate correction and recovery

**Meaning.** Make it straightforward for people to recover from erroneous AI output and express a different judgment.

**Why it matters.** Identifying an error is not sufficient if the person cannot correct, reject or otherwise act on it. The cost of correction can influence whether users accept unsuitable assistance.

**Design questions**

- What can the person do when the AI is wrong?
- Can they express the correct result, or indicate that none of the available options is suitable?
- Is the effort required to correct a result proportionate to the task?

**Example.** A reviewer can replace an incorrectly suggested intent with another category or indicate that the request needs clarification. An extraction reviewer can correct an incorrectly transcribed value rather than accepting it unchanged.

**Watch out:** Correcting an output is not necessarily the same as retraining the model. How feedback changes subsequent system behavior is a separate design question for Week 11.

### G10 — Limit assistance when uncertain

**Meaning.** When the system cannot reliably interpret a user's goal, narrow its assistance or seek clarification rather than acting as though the interpretation were established. In our decision-support context, we also apply this idea to uncertain predictions.

**Why it matters.** A forced prediction can create an impression of certainty and anchor the user's judgment even when the evidence is ambiguous.

**Design questions**

- What happens when several outputs are plausible or the available information is insufficient?
- Would it be preferable to present alternatives, ask for clarification, withhold a prediction or request review?
- What are the consequences of withholding useful assistance versus providing misleading assistance?

**Example.** A banking request could describe either a pending or failed transfer. Rather than automatically choosing a destination, the system could indicate ambiguity and offer candidate categories for review.

**Watch out:** A threshold is one possible implementation, not the guideline itself. Evaluate the error–coverage trade-off and the reliability of the score. High-confidence errors and missing outputs remain possible. Deferral requires a real route for handling the deferred case, not just a warning.

### G11 — Make system behavior understandable

**Meaning.** Enable users to obtain an explanation of the AI's behavior that is appropriate to their needs.

**Why it matters.** People may need to understand a particular output, diagnose unexpected behavior or decide whether further verification is necessary.

**Design questions**

- What question does the user need answered about the AI's behavior?
- Would a feature attribution, example, model rule or another form of explanation answer that question?
- Is the explanation understandable and useful for the intended task? Could it create unjustified confidence?

**Example.** A developer inspecting a banking classifier can use local feature contributions to discover that a particular phrase strongly influences a class score. A physician checking an extracted fact may instead need the original source passage to verify whether the fact is supported.

**Watch out:** Source evidence and model explanations are not interchangeable. Evidence helps check whether a claim is supported; an explanation describes aspects of how the model produced its output. Neither alone establishes correctness or completeness.

## 4. Using the guidelines together

Consider a document-extraction tool that presents an extracted fact without its date or source. The user must decide whether to reuse the fact.

| Design concern | Relevant guideline(s) | What to investigate |
| --- | --- | --- |
| The user assumes every relevant document was processed | G1, G2 | Scope, processing coverage and limitations |
| The fact is correct but may be outdated | G4 | Temporal context and relevance to the current task |
| The user notices an incorrect value | G9 | Available correction and rejection actions |
| Documents contain conflicting values | G10 | Representation of uncertainty and unresolved conflicts |
| The user wants to understand an unexpected extraction | G11 | Whether a model explanation would answer their question |
| The user needs to check whether the fact is supported | G4, potentially G11 | Access to source evidence and the distinction from model reasoning |

These are example design concerns, not a prescribed interface layout. Several guidelines can apply to the same problem, and satisfying one can introduce costs elsewhere. For example, requiring extensive verification may reduce errors but also increase workload and undermine the benefit of automation.

## 5. Applying the reference sheet

When critiquing a decision-support interface, begin with a concrete human judgment. Identify a plausible failure, select the relevant guideline(s), and state what the design needs to enable. Consider alternative ways of satisfying the requirement and their costs. This is a suggested course exercise, not a separate published framework.

A useful design justification connects **human task → failure or information need → guideline → design requirement → expected benefit and trade-off**.

Do not treat the guidelines as a checklist of widgets. A confidence indicator, explanation, correction control or abstention threshold is only useful if it serves the human task. Whether a design actually improves decisions must be investigated using appropriate evidence, such as task accuracy, detection of AI errors, appropriate acceptance and rejection, or review effort.

**Takeaway:** Start with the human judgment, not the explanation algorithm.

## References and further reading

- Amershi, S., et al. (2019). *Guidelines for Human-AI Interaction*. Proceedings of the 2019 CHI Conference on Human Factors in Computing Systems, Article 3, 1–13. [Original paper and publication details](https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/). DOI: [10.1145/3290605.3300233](https://doi.org/10.1145/3290605.3300233). See Table 1 for the original wording of all 18 guidelines.
- Microsoft Research. [HAX Toolkit — Guidelines for Human-AI Interaction](https://www.microsoft.com/en-us/haxtoolkit/ai-guidelines/). Companion resource for understanding and applying the guidelines.
- Microsoft Research. [HAX Toolkit — Design Pattern Library](https://www.microsoft.com/en-us/haxtoolkit/library/). Explore design patterns and concrete examples of how the guidelines can be applied in human–AI interfaces. Use this resource for inspiration when developing decision-support mechanisms for your project.

*Course adaptation: the guideline numbering and four-stage organization follow Amershi et al. (2019). The selected emphasis, paraphrased headings, examples, questions and decision-support cautions are pedagogical material for Week 10.*