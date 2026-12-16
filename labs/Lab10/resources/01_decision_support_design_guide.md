
# Decision-Support Design Guide

## Objective

Design how your ML system can support a specific human judgment. Start with the human task, not with an explanation technique.

Your aim is to help the user make an informed decision while avoiding inappropriate reliance and unnecessary effort.

Build on your existing project model and the interpretation work from Week 9. Consult the *Guidelines for Designing AI-Assisted Decisions* and the *Prepper Case Study* as references.

The following steps provide a course-specific design guide informed by Amershi et al. (2019).

**Expected outcome:** an initial implementation of decision support in your application, accompanied by a brief rationale for your design decisions.

| Project activity | Steps |
|---|---|
| Analyze the human task | 1–3 |
| Derive design requirements | 4 |
| Design and implement assistance | 5 |

Use the following questions and tables to guide your design. You do not need to reproduce every table in your project documentation.

## 1. Define the human judgment

Choose **one specific point in your project** where a person needs to assess, select, verify or correct ML-generated information.

Do not redesign the entire workflow.

| Question | Your project |
|---|---|
| Who is the intended user? What expertise do they have? | |
| What is the user's goal? | |
| What does the ML component provide? | |
| What exactly must the person judge or decide? | |
| What can the person do after making that judgment? | |
| How could the assistance improve the task compared with working without it? | |

**Example:** In Prepper, a healthcare professional assesses whether a proposed medication list accurately represents the available records, reflects the most recent documented medication changes and includes relevant information. The person can accept, correct or reject proposed values, add missing medications, seek additional evidence or leave questions unresolved.

Be specific: "the user checks the prediction" is not enough. Explain what makes the prediction suitable for the task and what follows from the user's judgment.

## 2. Investigate failures and reliance

Build on your model interpretation work from Week 9.

Consider a few representative cases, including useful outputs, errors and difficult or uncertain cases. Focus on the implications for the human task.

| Case / model output | What could go wrong? | Can the user detect it? What would they need? | Consequence of an unsuitable human response |
|---|---|---|---|
| | | | |
| | | | |
| | | | |

Consider both **overreliance** (using unsuitable assistance) and **underreliance** (rejecting useful assistance or unnecessarily repeating work).

Where relevant, also consider information that the user might never see because the system missed it.

## 3. Identify information needs

Given the human judgment and potential failures, consider what information could help the user.

| Information to consider | Question it could answer |
|---|---|
| Prediction, recommendation or extracted value | What does the system propose? |
| Confidence, uncertainty or alternative candidates | How strong is the model's preference? What else is plausible? |
| Model explanation (e.g., feature attribution or input perturbation) | Why did the model produce this output? |
| Original input, source evidence or contextual information | Is the output supported and suitable for the task? |
| Processing scope or known limitations | What might be missing or outside the system's capabilities? |

Build on the explanation methods and model outputs investigated in Week 9.

Consider which information would help the intended user, what it cannot establish and whether it might introduce unnecessary complexity.

You do not need to present every type of information. An explanation may be useful for understanding the model but not necessarily for supporting the intended human judgment.

If you decide not to include a model explanation, briefly justify this decision.

## 4. Derive design requirements using the guidelines

Use the selected Human–AI Interaction guidelines from Amershi et al. (2019) to examine and refine your design ideas.

| Guideline | Question for your design |
|---|---|
| G1 — Capabilities | What must users understand about the scope of assistance? |
| G2 — Expected performance | What limitations and reliability information matter? |
| G4 — Relevant information | What evidence or context does this judgment require? |
| G9 — Efficient correction | How can users act when the output is unsuitable? |
| G10 — Assistance under uncertainty | When should assistance be limited, qualified or withheld? |
| G11 — Reasons for behavior | When would understanding the model's behavior help? |

Identify a few concrete requirements relevant to your chosen task.

| Requirement (what the design must achieve) | Case / problem addressed | Guideline(s) | Expected benefit and possible cost |
|---|---|---|---|
| R1: | | | |
| R2: | | | |
| R3: | | | |

Focus on the requirements that matter for your application. Not every guideline needs to result in a separate requirement.

A requirement is not a widget.

For example, "the reviewer must be able to check a proposed value against its original source" is a requirement. A highlighted passage or side-by-side document reader is a possible solution.

## 5. Design and prototype decision support

Explore how the identified requirements could be addressed in your application.

Consider the following questions:

- What information should the application provide?
- How should this information be presented?
- What actions should the user be able to perform?
- What should happen when the information is uncertain or insufficient?
- What are the potential benefits and limitations of the proposed design?

Consider different ways of addressing your requirements before selecting a design.

For example, you might provide a model explanation directly, make it available on demand, present source evidence instead, or provide alternative predictions when the model is uncertain.

Select and implement the form of assistance that is most relevant to your human task.

Use your existing model, application and the Lab 10 technical resources.

Work through a few representative cases to check whether the implemented assistance provides the intended information and supports the necessary human actions.

You do not need to implement multiple alternatives, train a new model or conduct a user evaluation.

## Deliverables and scope

The activities in this guide contribute to the M3 deliverable. They do not constitute a separate project deliverable for Week 10.

By the end of this activity, you should have:

- Designed and implemented initial decision support for a specific human judgment.
- Briefly documented your design decisions and their rationale, drawing on your model interpretation work and relevant Human–AI Interaction guidelines.

Include this work in your existing project application and documentation.

You do not need to reproduce every analysis table, implement every decision-support mechanism or demonstrate improved human performance through a user study.

Use the *Prepper Case Study* as a worked example and the Streamlit demonstrations, *Streamlit Interface Basics* and *Decision-Support Implementation Patterns* as implementation resources.

**Boundary with Week 11:** for now, focus on what information and actions support the human judgment. In Week 11, we will extend this design by considering how humans and AI coordinate their contributions.

## References

- Amershi, S., et al. (2019). *Guidelines for Human-AI Interaction*. CHI 2019. https://doi.org/10.1145/3290605.3300233
- Week 10 course resources: *Guidelines for Designing AI-Assisted Decisions*, *Prepper Decision-Support Case Study*, and Lab 10 technical demonstrations.
