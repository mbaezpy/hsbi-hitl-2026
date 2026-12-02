# Project Deliverable 2 — Human Annotation and Quality Evaluation

**Deadline:** Saturday, 19 December 2026 (hard deadline)  
**Submission:** ILIAS -> Project Deliverables

## Goal

Design and implement an annotation task for your semester project, collect a small sample of human annotations, and evaluate their quality.

## 1. Annotation Task Design (Week 6)

- Define your annotation goal, unit, labels, decision rules, exceptions, and guidelines, including examples.
- Use the banking intent-classification task specification from Lab 06 as a reference.
- Implement your task in **Label Studio**, including the annotation interface and instructions.
- Pilot the task (small pilot), identify problems, and refine your guidelines or interface.
- Collect approximately **20–30 annotated examples** from your project dataset. Where possible, obtain overlapping annotations from multiple annotators (3-5 judgements per item).

Check the materials from [Lab 06 — Annotation Design and Label Studio](https://github.com/mbaezpy/hsbi-hitl-2026/tree/main/labs/Lab06) for templates, and guidance on how to approach the task. 

## 2. Annotation Quality Evaluation (Week 7)

- Evaluate annotation quality using methods appropriate for your task and available data (e.g., accuracy with respect to the reference label).
- Measure annotator agreement where multiple judgments are available. Use one method (e.g., raw pairwise agreement, Cohen K).
- Identify and examine disagreements, ambiguous items, and possible annotation errors.
- Explore relevant quality checks, annotator reliability, or review procedures. Implement at least one quality check.
- Implement at least one aggregation strategy.
- Summarize your findings, limitations, and proposed improvements.

The analysis and reporting can be done in a jupyter notebook. You don't need an external report. Just make sure that results are properly explained and documented. 

Check the materials from [Lab 07 — Annotation Quality](https://github.com/mbaezpy/hsbi-hitl-2026/blob/main/labs/Lab07/annotation_quality.ipynb) for concrete guidance on how to approach these points. 

## 3. Optional — ML-Assisted Annotation (Week 8)

You may extend your project with one of the following:

- **Model-assisted annotation:** Use model suggestions that annotators can accept, correct, or reject. Compare human-only and assisted annotation.
- **Hybrid annotation pipelines:** If your original dataset includes multiple human judgments, simulate a pipeline combining model predictions and human annotations, such as confidence-based routing or alternative aggregation strategies.

This task is optional, so you can also be creative and come up with your own experiments on the topics discussed during class. 

Check the demos from [Lab 08 — Human–ML Annotation Pipelines](https://github.com/mbaezpy/hsbi-hitl-2026/blob/main/labs/Lab08/) as reference examples. 


## 4. Expected Deliverables

Include the following in your GitHub repository:

- **Annotation specification:** Task definition, guidelines, decision rules, and examples (with our specification template).
- **Label Studio implementation:** Link to your LabelStudio project, containing the interface configuration,  instructions, and resulting annotations.
- **Annotation sample:** Collected annotations, exported and placed in your GitHub repo.
- **Quality evaluation:** A Jupyter notebook presenting your analysis, results, and brief conclusions.

Update your repository's `README.md` with direct links to the relevant files.

You may reuse and adapt code from the course labs. Keep your results clearly organized and commit notebook outputs so they can be reviewed without rerunning the experiments.

No separate report is required.

## 5. Submission Through ILIAS

**Submission through ILIAS is mandatory. Uploading code to GitHub alone or sending materials via email will not count as a submission.**

Submit one entry per team in **ILIAS → Project Deliverables**, including:

- Project name and team members.
- GitHub repository URL.
- Direct links to your annotation specification and quality-evaluation notebook.


Make sure all code, configurations, and results are committed to GitHub and accessible before submitting.

If you want to keep your project private, add the lecturer as Contributor. 

No additional PDF or ZIP file is required.

## References

- [Lab 06 — Annotation Design and Label Studio](https://github.com/mbaezpy/hsbi-hitl-2026/tree/main/labs/Lab06)
- [Lab 07 — Annotation Quality](https://github.com/mbaezpy/hsbi-hitl-2026/blob/main/labs/Lab07/annotation_quality.ipynb)
- [Lab 08 — Human–ML Annotation Pipelines](https://github.com/mbaezpy/hsbi-hitl-2026/blob/main/labs/Lab08/demo2-pipelines.ipynb)
