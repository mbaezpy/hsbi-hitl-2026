# Case Study: Designing AI-Assisted Decision Support with Prepper


## Objective

This case study demonstrates how to move from understanding an ML model to designing an application that supports human judgment.

It follows the five steps of the **Decision-Support Design Guide**, using Prepper as a worked example:

1. Define the human judgment.
2. Investigate failures and reliance.
3. Identify information needs.
4. Derive design requirements using the guidelines.
5. Design and prototype decision support.

The analysis builds on Amershi et al. (2019) and the accompanying reference sheet, *Guidelines for Designing AI-Assisted Decisions*.

Focus on the guiding questions, the reasoning behind the design requirements and the exploration of possible designs. You are not expected to reproduce the application background, every requirement or every form of assistance discussed here.

The examples illustrate possible answers and design directions, rather than definitive solutions.



## Case Study Context — Prepper

Prepper is a research prototype designed to support healthcare professionals in preparing patient information before a clinical encounter.

Relevant information is often distributed across multiple medical documents. These documents may contain outdated, incomplete or conflicting information, making manual preparation time-consuming.

In the **Preparation workspace**, healthcare professionals organize information into structured sections, such as medication lists, clinical histories and examination findings.

The Preparation workspace can support this task in different ways. The table includes both manual mechanisms and potential AI assistance; it does not imply that all AI capabilities have been implemented or evaluated:

| Form of assistance | AI or system contribution | Human contribution |
|---|---|---|
| Automatic information extraction | Identifies information and proposes values. | Assesses, accepts or corrects the proposals. |
| Assisted information finding | Identifies potentially relevant documents or passages. | Examines the evidence and determines what to record. |
| Manual evidence capture | Helps associate selected passages with preparation fields. | Finds, interprets and selects the information. |
| Manual information entry | Organizes and preserves the information. | Directly records relevant information. |

These forms of assistance are complementary. A user might begin with an automatic extraction, inspect the original source, find additional information manually and revise the proposed value.

The objective is to reduce preparation effort while preserving the human's ability to assess, supplement and correct the resulting information.

In this case study, we focus on one representative task: **preparing a patient's medication list from available medical records**.

The scenario and AI outputs are synthetic examples. They illustrate potential design problems rather than evaluated extraction capabilities of Prepper. The integration of AI into actual medical systems is more complex than portrayed here.


## 1. Define the human judgment

Before deciding what information to display or which explanation methods to implement, we need to understand the human task.

### Questions to guide our analysis

| Question | Prepper example |
|---|---|
| Who is the intended user? What expertise do they have? | A healthcare professional preparing for a clinical encounter. Depending on the task, this may be a medical clerk trained in medical terminology or a doctor. |
| What is the user's goal? | Prepare an accurate and sufficiently complete medication list based on available medical records. |
| What does the ML component provide? | Extracted medication names, dosages and associated source information. |
| What exactly must the person judge or decide? | Whether the proposed information is accurate, relevant, sufficiently current and supported by evidence. |
| What can the person do after making that judgment? | Accept, correct or reject proposed values, add missing medications, seek additional evidence or leave questions unresolved. |
| How could the assistance improve the task compared with working without it? | Reduce the effort required to find and transcribe information while maintaining preparation quality. |

The allocation of tasks between medical clerks and doctors depends on their expertise and responsibilities. For this example, we focus on reviewing and preparing documented information rather than making clinical treatment decisions.

### Information need: the current medication list

Consider the following fictional medical documents:

| Source | Document | Relevant content |
|---|---|---|
| A | Medication plan — January 2026 | "Medication A: 10 mg daily." |
| B | Hospital discharge letter — March 2026 | "Medication A increased to 20 mg daily." |
| C | Outpatient letter — June 2026 | "Medication B added to treatment." |

The documents establish a sequence of medication changes:

- In January, Medication A was documented at 10 mg daily.
- In March, its dosage was increased to 20 mg daily.
- In June, Medication B was added.

The dosage of Medication B is not documented in the available information.

The task is to prepare the medication list based on the available evidence. The documents alone do not establish with certainty what the patient is actually taking today.

No medical expertise is required to analyze this simplified scenario. We focus on information correctness, source context, chronology and completeness.

### Distinguishing the AI task from the human task

| AI task | Human task |
|---|---|
| Extract medication information from documents. | Determine what medication information is appropriate to include in the preparation. |

The human judgment is the starting point for our design analysis.



## 2. Investigate failures and reliance

Before designing explanations or interface components, we need to understand what could go wrong and how those failures affect the human task.

### Questions to guide our analysis

- How can the AI output be incorrect, misleading or incomplete?
- What happens if the human relies on it?
- How easily could the human recognize the problem?
- What happens if the human rejects useful AI assistance?

### Representative cases

Consider five possible AI outputs based on the same document collection.

These are constructed cases, not actual outputs from a trained extraction model. In your own project, you should begin by inspecting actual model outputs and supplement them with constructed cases where necessary.

| Case / model output | What could go wrong? | Can the user detect it? What would they need? | Consequence of an unsuitable human response |
|---|---|---|---|
| **C1 — Correct and useful:** Medication A: 20 mg daily; Medication B: dosage not documented. | The proposal may still be treated as a verified account of what the patient is currently taking. Alternatively, the user may reject useful information unnecessarily. | Source evidence and awareness of the limits of the available records. | Unjustified certainty or unnecessary repetition of preparation work. |
| **C2 — Incorrect extraction:** Medication A: 200 mg daily. | The extracted dosage does not match the March discharge letter. | Comparing the value against the original source. | An incorrect dosage enters the preparation. |
| **C3 — Outdated information:** Medication A: 10 mg daily. | The extraction is correct, but the dosage has subsequently changed. | Access to document dates and subsequent medication changes. | Outdated information enters the preparation. |
| **C4 — Incomplete information:** Medication A: 20 mg daily. | Medication B has been omitted. | Difficult to detect from the extracted value alone; requires access to additional evidence. | The medication list appears more complete than it is. |
| **C5 — Unsupported information:** Medication A: 20 mg daily; Medication B: 10 mg daily. | The system proposes a dosage for Medication B that is not supported by the available documents. | Inspection of the source and recognition that dosage information is missing. | Unsupported information enters the preparation. |

Each case emphasizes a particular problem. C2 and C3 show only the affected Medication A entry; assume Medication B is correctly included with its dosage unresolved in these two cases. C4 shows the entire proposed list. The problems are not mutually exclusive: a single output may contain several types of failure. For this illustrative comparison, the cited sources are B for C2, A for C3, B for C4, and B and C for C1 and C5 (for Medication A and B respectively).

Here we are focusing on extraction-related issues. If we use LLMs, we can also have cases where the evidence produced by the model is hallucinated. In that case we can consider evidence-related issues.

### Correctness, suitability and sufficiency

The first three failure cases illustrate important distinctions.

**Incorrect extraction — C2**

The system proposes 200 mg, but the original document states 20 mg.

The problem can be identified by comparing the extracted value against its source.

**Outdated information — C3**

The system proposes 10 mg, which faithfully represents the January medication plan.

Comparing the value against that source would confirm extraction correctness. However, the March discharge letter documents a dosage increase.

The problem concerns the suitability of the extracted information for the current task.

**Incomplete information — C4**

The system correctly extracts 20 mg from the March discharge letter.

However, it fails to identify Medication B in the June outpatient letter.

The user could successfully verify every displayed value and still fail to recognize that relevant information is missing.

| Judgment | Central question |
|---|---|
| **Correctness** | Does the proposed information faithfully represent its source? |
| **Task suitability** | Does the information appropriately address the current information need? |
| **Sufficiency** | Is enough information available to reach the intended conclusion? |

A correct extraction does not guarantee a useful or complete result.

### Missing information versus missed information

Compare Cases C4 and C5.

In C4, Medication B is present in the available documents, but the system fails to identify it.

In C5, Medication B is identified, but its dosage is not documented. The system proposes an unsupported value.

These are different problems:

- **Missed information:** the evidence exists, but the system has not identified it.
- **Missing information:** the available evidence does not establish the required value.

Improving the extraction model might address the first problem. It cannot recover information that is genuinely absent from the available sources.

### Human reliance

The consequences of automation depend on how people respond to it.

| AI output | Human response | Interpretation |
|---|---|---|
| Correct and useful | Uses the information appropriately. | Appropriate reliance |
| Incorrect or unsuitable | Rejects or corrects the information. | Appropriate rejection |
| Incorrect or unsuitable | Accepts the information. | Overreliance |
| Correct and useful | Rejects the information or unnecessarily repeats the task. | Underreliance |

In Case C1, for example, the user receives a useful proposal that preserves the unresolved dosage of Medication B.

If the user unnecessarily reconstructs the entire medication list manually, the potential efficiency benefit is lost.

Conversely, accepting Cases C2–C5 without recognizing their limitations may introduce errors or omissions into the preparation.

The objective is not to maximize trust or encourage maximum skepticism. It is to support appropriate reliance.

### Design implication

Error detectability depends not only on the model but also on the information available to the human.

A problem that is easy to recognize when all evidence is available may be difficult to identify through a particular interface.

This motivates our next step: identifying what information could help the human.


## 3. Identify information needs

Given the human judgment and the potential failures identified above, we now investigate what information could support the user.

### Questions to guide our design

- What does the human need to know to assess the AI output?
- What information is already available?
- What additional information could the system provide?
- Which mechanisms discussed in the lecture could help?
- What would remain difficult to assess?

### Investigating different forms of assistance

| Information to consider | Question it could answer | Application to Prepper | What it cannot establish |
|---|---|---|---|
| Prediction, recommendation or extracted value | What does the system propose? | Provides a candidate medication name and dosage. | Whether the value is correct, current or complete. |
| Confidence, uncertainty or alternative candidates | How strong is the model's preference? What else is plausible? | Could indicate uncertainty about whether a dosage was extracted correctly or which value was selected. | Whether an accurately extracted dosage remains current or whether other medications have been missed. |
| Model explanation (e.g., feature attribution or input perturbation) | Why did the model produce this output? | Could reveal which passages or documents influence the extracted dosage. For example, removing the March discharge letter might cause the model to propose 10 mg instead of 20 mg. | Whether the selected dosage is appropriate, whether the supporting evidence is sufficient, or whether relevant information has been overlooked. |
| Original input, source evidence or contextual information | Is the output supported and suitable for the task? | Enables comparison with original passages and consideration of subsequent medication changes. | Whether all relevant evidence has been identified or whether the medical record reflects the patient's actual current treatment. |
| Processing scope or known limitations | What might be missing or outside the system's capabilities? | Could indicate which documents were considered, which could not be processed and where information may be missing. | Whether every relevant fact was successfully extracted. |

These different types of information may originate from different components of the application.

For example, an extraction model might provide candidate values, a separate uncertainty-estimation component might provide reliability information, and a retrieval component might identify additional supporting evidence.

The application combines these contributions according to the requirements of the human task.

### Example 1 — Source evidence and incorrect extraction

Consider Case C2.

| Extracted value | Original source passage |
|---|---|
| Medication A: 200 mg daily | "Medication A increased to 20 mg daily." |

The original source provides direct evidence that the extraction is incorrect.

Providing the relevant passage may therefore be useful for verification.

A model explanation might additionally reveal which words or features influenced the extraction. However, the healthcare professional does not necessarily need to understand the internal behavior of the model to recognize this particular error.

The direct comparison between the candidate and the source may be more useful.

### Example 2 — Context and outdated information

Consider Case C3.

| Extracted value | Original source passage |
|---|---|
| Medication A: 10 mg daily | "Medication A: 10 mg daily." |

The original source confirms that the extraction is correct.

However, the dosage was subsequently increased:

| January medication plan | March discharge letter |
|---|---|
| Medication A: 10 mg daily. | Medication A increased to 20 mg daily. |

Recognizing the problem requires additional contextual information about the medication history.

Source evidence alone does not necessarily address task suitability.

### Example 3 — Coverage and incomplete information

Consider Case C4.

The system proposes:

> Medication A: 20 mg daily.

The user cannot determine from this value alone that Medication B has been overlooked.

Possible forms of assistance include:

- Access to the available document collection.
- Information about which documents were processed.
- Additional retrieval of potentially relevant passages.
- The ability to search and add information independently of the AI.

These mechanisms may help the user discover missing information.

However, successfully processing every available document does not establish that every relevant fact has been extracted.

**Processing coverage is not equivalent to extraction completeness.**

### Example 4 — Uncertainty and unsupported information

Consider Case C5.

Medication B is identified, but the available documents do not establish its dosage.

One possible representation is:

| Medication | Most recent documented information | Supporting evidence |
|---|---|---|
| Medication A | 20 mg daily | March discharge letter |
| Medication B | Added to treatment; dosage not documented | June outpatient letter |

Open questions:

- What is the current dosage of Medication B?
- Does the documented medication list correspond to what the patient is currently taking?

This allows the system to provide useful partial information without claiming that the preparation is complete.

A single confidence score would not adequately represent these different uncertainties.

For example:

- Extraction uncertainty concerns whether a value was extracted correctly.
- Temporal uncertainty concerns whether the documented value is still applicable.
- Coverage uncertainty concerns whether relevant information is available and has been identified.

The unknown dosage of Medication B is a limitation of the available evidence, not necessarily uncertainty in the extraction model.

### Investigating an explanation approach

Suppose we investigate a local feature attribution method to explain why an extraction model selected a particular dosage.

Such an explanation might highlight words or features associated with the extracted value.

Consider its potential usefulness:

| Case | What a model explanation might reveal | What remains unresolved |
|---|---|---|
| C2 — Incorrect extraction | Which features influenced the selection of 200 mg. | Whether the selected value actually matches the source. |
| C3 — Outdated information | Why the model selected 10 mg from the January document. | Whether a subsequent medication change exists. |
| C4 — Incomplete information | Why the model extracted Medication A. | Why relevant information about Medication B was missed; an explanation of the displayed output may not reveal the omission. |

An explanation of the system's source selection could also be useful.

For example:

> The March discharge letter was selected because it explicitly describes a dosage increase after the January medication plan.

Such an explanation would only be appropriate if it faithfully reflects the actual selection process. A plausible justification is not necessarily a faithful explanation of system behavior.

For this case study, no actual attribution outputs or validated confidence estimates are available. We are therefore examining their potential usefulness conceptually, not reporting results from an explanation method.

In your own project, investigate actual explanation outputs wherever a suitable method is available.

### Resulting information needs

Based on this analysis, we would prioritize:

| Information | Rationale |
|---|---|
| Extracted medication values | Provides the proposed information for review. |
| Original source evidence | Supports verification of extraction correctness. |
| Relevant dates and medication changes | Supports assessment of whether information is current. |
| Access to additional documents | Supports investigation of potentially overlooked information. |
| Explicit unresolved information | Distinguishes documented values from missing or unsupported values. |
| Processing scope and limitations | Helps users understand what the automatic assistance has considered. |

We would not initially prioritize displaying feature attribution explanations for every extracted value. Direct source evidence appears more relevant to the immediate verification task.

We would also avoid presenting numerical confidence scores whose interpretation and reliability have not been established.

These are provisional design decisions motivated by the information needs identified above. They do not establish that explanations or confidence information would be useless in Prepper.

Their usefulness could be investigated further if appropriate model outputs become available.


## 4. Derive design requirements using the guidelines

We now use the selected Human–AI Interaction guidelines from Amershi et al. (2019) to turn our observations into design requirements.

The guidelines help us examine, extend and refine our initial design ideas.

They should not be treated simply as a checklist for evaluating a finished interface.

### Applying the guidelines

| Guideline | Question for your design | Application to Prepper |
|---|---|---|
| **G1 — Capabilities** | What must users understand about the scope of assistance? | The system extracts information from available documents. It cannot necessarily establish what the patient is actually taking. |
| **G2 — Expected performance** | What limitations and reliability information matter? | Extraction confidence does not establish that information is current or complete. Automatic proposals should be distinguishable from reviewed information. |
| **G4 — Relevant information** | What evidence or context does this judgment require? | Original source passages, document dates, medication changes and access to additional evidence. |
| **G9 — Efficient correction** | How can users act when the output is unsuitable? | Correct an extracted dosage, replace outdated information, add missing medications and preserve relevant source evidence. |
| **G10 — Assistance under uncertainty** | When should assistance be limited, qualified or withheld? | When the system cannot reliably determine a value, it can leave the value unresolved while identifying potentially relevant evidence for human assessment. If the required information is absent from the available documents, this limitation should be communicated. |
| **G11 — Reasons for behavior** | When would understanding the model's behavior help? | Understanding why the system selected one medication value or source rather than another may support assessment. A detailed feature attribution may be less useful for direct verification. |


### Example: assistance under uncertainty

When the system cannot provide a reliable value, it does not necessarily need to withhold all assistance.

Consider two different situations.

#### Situation 1 — The information is unavailable

Medication B is mentioned in the available documents, but its dosage is unknown.

Consider three possible representations.

| Omit the entry | Leave the dosage blank | Explicitly mark the dosage unknown |
|---|---|---|
| Medication A: 20 mg daily | Medication A: 20 mg daily | Medication A: 20 mg daily |
| Medication B omitted | Medication B: empty dosage field | Medication B: dosage unknown; requires clarification |

Omitting the entry withholds useful information. Leaving the dosage blank provides partial information but may leave the meaning of the empty field unclear. Explicitly marking the dosage as unknown provides the available information while representing the unresolved information need.

#### Situation 2 — The system cannot reliably determine the value

Suppose the system identifies documents containing relevant information about Medication A but cannot reliably determine which dosage should be recorded.

For example, it identifies the following passages:

- January medication plan: "Medication A: 10 mg daily."
- March discharge letter: "Medication A increased to 20 mg daily."

Rather than proposing a potentially unsuitable dosage, the system could present these passages and allow the healthcare professional to determine and record the appropriate value.

| Automatic information extraction | Assisted information finding |
|---|---|
| Proposes a medication dosage. | Identifies potentially relevant evidence without proposing a dosage. |
| The human assesses and verifies the proposed value. | The human interprets the evidence and determines the value. |

In this situation, the system limits the scope of its assistance rather than withholding it entirely. Although it cannot reliably complete the extraction task, it may still reduce the effort required to locate relevant information.

#### Implications for design

The appropriate form of assistance depends on what the system can reliably achieve and what information is available.

The system might:

- Propose a value when it can provide a sufficiently reliable extraction.
- Present a qualified proposal when important uncertainty remains.
- Identify potentially relevant evidence without proposing a value when extraction or interpretation is unreliable.
- Leave the information need explicitly unresolved when the available evidence is insufficient.

This illustrates how G10 can motivate different forms of assistance, rather than simply determining whether a prediction should be displayed or withheld.

The challenge is to determine when each form of assistance is appropriate and to communicate its limitations to the user.

These are exploratory design options for G10, not the two presentation alternatives selected in Step 5.


### Resulting design requirements

The following requirements represent one possible outcome of our analysis.

| Requirement (what the design must achieve) | Case / problem addressed | Guideline(s) | Expected benefit and possible cost |
|---|---|---|---|
| **R1:** Users must understand the scope and limitations of automatic extraction, including which documents were considered and any known processing limitations, and distinguish proposed information from reviewed information. | C1–C5: unsupported assumptions about reliability, completeness or clinical validity. | G1, G2 | More informed reliance; additional information may increase cognitive effort. |
| **R2:** Users must be able to verify proposed values against their original source evidence. | C2: incorrect dosage; C5: unsupported dosage. | G4 | Easier verification; inspecting evidence introduces additional effort. |
| **R3:** Users must be able to access relevant contextual information and investigate additional evidence. | C3: outdated dosage; C4: omitted medication. | G4 | Supports recognition of outdated or incomplete information; may increase information complexity. |
| **R4:** Users must be able to correct, reject and supplement proposed information while preserving relevant source evidence. | C2–C5: incorrect, outdated, omitted or unsupported information. | G9 | Makes identified problems actionable; introduces additional interaction and information-management requirements. |
| **R5:** When a value cannot be reliably determined, the system should provide useful partial assistance where possible. Missing or unsupported information must be distinguishable from established values and may remain explicitly unresolved. | C5: unknown dosage of Medication B; situations where the system identifies relevant evidence but cannot reliably determine a value. | G4, G10 | Preserves useful assistance without forcing unsupported conclusions; may require additional human interpretation and effort. |


Not every requirement has the same priority.

For the medication verification task, R2 and R4 are particularly relevant. G11 has been considered, but we defer a separate requirement for explaining model behavior: source evidence addresses the immediate verification need more directly, and no actual explanation outputs are available for this example. We could revisit G11 if investigation of the extraction or source-selection mechanism reveals a specific need. This is a reasoned exclusion, not a claim that explanations are generally unhelpful.

The guidelines help identify meaningful requirements, but they do not establish which mechanisms should ultimately be implemented.

### Requirements are not interface solutions

Consider requirement R2:

> Users must be able to verify proposed values against their original source evidence.

This requirement does not specify whether evidence should be presented through a side-by-side document view, a highlighted passage, an expandable section or another interaction.

Those are possible interface solutions.

The same distinction applies to contextual information:

| Level | Prepper example |
|---|---|
| Problem | An extracted medication dosage may be outdated. |
| Requirement | The user must be able to assess whether a more recent dosage change exists. |
| Possible solution | Display a chronological history of medication changes. |

Different solutions can satisfy the same requirement while introducing different benefits and costs.


## 5. Design and prototype design support


## 5. Design and prototype decision support

We now explore how the identified design requirements could be addressed in an interactive application.

### Questions to guide our design

- What alternative ways of addressing a requirement can we imagine?
- What benefits and limitations might each alternative have?
- Which approach would be most appropriate for our human task?
- How could we implement it in our application?


### Selected requirement

For this example, we focus on R2:

> Users must be able to verify proposed values against their original source evidence.

We can imagine two possible designs.

### Alternative A — Access to the original document

The application presents:

- Medication A: 20 mg daily.
- Source: March discharge letter.
- An option to open the original document.

The healthcare professional can inspect the document and locate the relevant information.

### Alternative B — Directly presented source evidence

The application presents:

- Medication A: 20 mg daily.
- Source: March discharge letter.
- Supporting passage: "Medication A increased to 20 mg daily."
- An option to open the original document.

The healthcare professional can compare the extracted value with the selected source passage immediately.

### Comparing the alternatives

| | Alternative A — baseline | Alternative B — proposed support |
|---|---|---|
| **Information presented** | Extracted medication, dosage and source document identity. | The same information, plus the relevant source passage. |
| **How the information is presented** | Proposed value with access to the original document. | Proposed value and source passage displayed together, with access to the original document. |
| **Available human actions** | Inspect documents, accept, correct or reject values, add missing information and leave questions unresolved. | The same actions. |
| **Requirements addressed** | R2: verification against the source. R3–R5 through access to additional information, correction and explicit unresolved states. | The same requirements, with an alternative way of addressing R2. |
| **Expected benefit or disadvantage** | Compact presentation, but finding the relevant passage requires additional effort. | Potentially faster verification, but additional information may increase visual complexity or focus attention too narrowly (e.g., reinforcing inappropriate reliance). |

Both alternatives support the same human judgment.

Both provide access to the original document collection and the same mechanisms for responding to proposed information. Both also communicate the same processing scope and distinguish AI proposals from reviewed information (R1). The immediately displayed passage may support, contradict or fail to substantiate the candidate; it is not assumed to be proof of correctness.

The main difference is whether the supporting passage is immediately visible.

The underlying extraction model and its proposed values can remain unchanged.

### Potential benefits and limitations

We might expect Alternative B to make it easier to recognize an incorrect dosage, such as 200 mg instead of 20 mg.

However, directly presenting the supporting passage might also encourage users to focus on that passage rather than explore other relevant documents.

For example, a passage from the January medication plan might faithfully support the extracted dosage of 10 mg without revealing the subsequent dosage change.

| Design dimension | Alternative A | Alternative B |
|---|---|---|
| Verification effort | Requires opening and inspecting the document. | Relevant passage is immediately available. |
| Information complexity | More compact interface. | Additional information is visible. |
| Source context | May encourage inspection of the original document. | May focus attention on a selected passage. |
| Reliance | Users may skip verification because it requires effort. | Users may assume the selected passage is sufficient. |

These are expected benefits and potential limitations, not established empirical findings.


### Selecting and prototyping a design

Based on our analysis, we might initially select Alternative B, which presents the relevant source passage alongside the proposed medication value.

This design directly addresses the need to verify extracted information against its original source. However, access to the original document collection remains important because the displayed passage may not reveal outdated or omitted information.

This is a justified initial design decision, not an empirically validated conclusion.

For your own project, select and implement a form of decision support that addresses your identified requirements. Use your existing model and the Lab 10 demonstrations and implementation patterns.

Work through a few representative cases to check whether the implemented assistance provides the intended information and supports the necessary human actions.

A more systematic comparison of alternative designs could subsequently help determine their effects on human decisions, task quality and effort. Such an evaluation is not required at this stage.



## Deliverables and scope

The activities described here contribute to the M3 deliverable. They do not constitute a separate project deliverable for Week 10.

Build on your existing model and the model interpretation work from Week 9. Focus on one concrete human judgment within your application.

By the end of this activity, you should have:

- Identified the human judgment and relevant model limitations.
- Identified information and forms of assistance that could support the user.
- Justified your design decisions using relevant Human–AI Interaction guidelines.
- Implemented an initial version of the selected decision-support mechanisms in your application.

Briefly document your design decisions and their rationale as part of your existing project documentation.

You do not need to reproduce every analysis table, implement multiple presentation alternatives or conduct a user evaluation.

The technical demonstrations and implementation patterns provide examples that you can adapt to your project.


## References

### Academic reference

Amershi, S., et al. (2019). *Guidelines for Human-AI Interaction*. Proceedings of the 2019 CHI Conference on Human Factors in Computing Systems.

https://doi.org/10.1145/3290605.3300233

Microsoft HAX Toolkit — Guidelines for Human–AI Interaction:

https://www.microsoft.com/en-us/haxtoolkit/ai-guidelines/

### Accompanying course resources

- Guidelines for Designing AI-Assisted Decisions.
- Decision-Support Design Guide.
- Streamlit Interface Basics.
- Decision-Support Implementation Patterns.
- Lab 10 technical demonstrations.

### Prepper project sources

The application context is based on the following internal project syntheses:

- `Prepper_HITL_case_background.md`
- `Prepper_Preparation_Workspace_Case_Study_Supplement.md`

The medication scenario is a simplified teaching example developed to illustrate decision-support problems within the Preparation workspace.

All patient-related examples and AI outputs are synthetic. The proposed design requirements, presentation alternatives and evaluation questions are pedagogical applications of the cited literature and project material, not established findings about Prepper's performance.
