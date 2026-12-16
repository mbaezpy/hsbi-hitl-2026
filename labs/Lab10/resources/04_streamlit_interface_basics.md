# Extending `Hello World` to an Interactive ML Interface

**Human-in-the-Loop Machine Learning — Lab 10**

## Learning objectives

In this tutorial, we will progressively improve a simple Streamlit application that integrates our banking intent classifier.

You will learn how to:

- Understand Streamlit's execution model.
- Organize information using headings, text and containers.
- Present predictions and numerical model scores.
- Display structured information using tables and progress bars.
- Organize an interface using columns.
- Integrate charts and images.
- Reveal additional information when needed.
- Trigger computationally expensive operations on demand.

We will continue using the classifier introduced in the previous labs. The focus is not on developing a better ML model, but on presenting its outputs through an interactive interface.

---

## 1. Starting point: Hello Streamlit

Our first application connects a previously trained classifier to a simple interface.

You can find the complete implementation in:

`demo1_hello_streamlit/app.py`

```python
"""Connect the saved banking classifier to a first Streamlit interface.

Streamlit reruns this file from top to bottom when a widget changes.
The cached model survives those reruns, so it does not need to be
loaded each time.
"""

from pathlib import Path

import joblib
import streamlit as st


# Streamlit reruns the script when the user interacts with it.
# Cache the trained model so that we do not load it on every rerun.

@st.cache_resource
def load_model():
    """Load and cache the fitted vectorizer and classifier pipeline."""

    model_path = (
        Path(__file__).resolve().parents[1]
        / "models/text_classifier.joblib"
    )

    return joblib.load(model_path)


# 1. Load the model prepared in the notebook.

model = load_model()


# 2. A change to this input reruns the script and updates the prediction.

st.title("Banking intent classifier")

text = st.text_area(
    "Customer request",
    "My card was charged twice."
)


# 3. Generate a prediction and its associated model probability.

prediction = model.predict([text])[0]

probabilities = model.predict_proba([text])[0]

confidence = probabilities.max()


# 4. Present the model output to the user.

st.subheader("Model prediction")

st.write("Intent:", prediction.replace("_", " ").capitalize())

st.write(f"Confidence: {confidence:.1%}")

st.caption(
    "Confidence is a model score, not a guarantee of correctness."
)
```

### Running the application

From the `Lab10` directory, run:

```bash
streamlit run demo1_hello_streamlit/app.py
```

Streamlit starts a local web server and opens the application in your browser.

Try changing the customer request.

For example:

```text
I cannot access my account.
```

```text
My bank transfer is still pending.
```

```text
My card payment appears twice.
```

The application automatically updates its prediction.

---

## 2. Understanding how Streamlit works

Unlike traditional web applications, Streamlit allows us to construct an interactive interface using a Python script.

There is no need to write HTML, CSS or JavaScript for our examples.

### 2.1 Displaying information

Streamlit functions create visible elements in the application.

For example:

```python
st.title("Banking intent classifier")

st.write("Welcome to the application.")
```

These elements normally appear in the order in which the functions are executed.

### 2.2 Receiving user input

Widgets allow users to interact with the application.

```python
text = st.text_area(
    "Customer request",
    "My card was charged twice."
)
```

The widget displays a text input and returns its current value.

We can use that value directly in Python:

```python
prediction = model.predict([text])[0]
```

There is no need to explicitly define an event handler for the text input.

### 2.3 Rerunning the script

When a user changes a widget value, Streamlit normally reruns the application script from top to bottom.

Conceptually:

```text
User changes input
        ↓
Streamlit reruns the script
        ↓
Read current widget values
        ↓
Execute model prediction
        ↓
Render updated interface
```

This is why the prediction automatically updates when the customer request changes.

### 2.4 Caching expensive resources

Loading a trained model every time the script reruns would be inefficient.

We therefore use:

```python
@st.cache_resource
def load_model():
    return joblib.load(model_path)
```

Streamlit can reuse the previously loaded model instead of executing the loading function on every rerun.

In our application, the model is loaded once and reused for subsequent predictions, provided the cache remains valid.

Caching is particularly useful for:

- Trained ML models.
- Tokenizers and encoders.
- Large pretrained neural networks.
- Other expensive resources.

Do not confuse caching with application state.

Caching allows us to reuse resources. Application state allows us to remember information about the user's ongoing interaction.

We will encounter application state in the decision-support implementation patterns.

---

## 3. Improving the information hierarchy

Our first application uses `st.write()` to present most of its information.

Although this works, different kinds of information should have different visual importance.

A user should be able to identify the main result without reading every element of the interface.

### 3.1 Headings and supporting text

Streamlit provides several functions for organizing text.

| Function | Typical purpose |
|---|---|
| `st.title()` | Main application title |
| `st.header()` | Major section |
| `st.subheader()` | Smaller section |
| `st.markdown()` | Formatted text |
| `st.write()` | General information |
| `st.caption()` | Supporting information or qualifications |

For example:

```python
st.title("Explainable banking intent classifier")

st.subheader("Model prediction")

st.markdown("**Suggested intent**")

st.write(prediction)

st.caption("Automatically generated by the classifier.")
```

### 3.2 Making class labels readable

Our classifier uses identifiers such as:

```text
card_payment_duplicated
```

These identifiers are convenient for processing and evaluation, but they are not necessarily appropriate for presentation.

We can create a more readable representation:

```python
readable_prediction = prediction.replace("_", " ").capitalize()
```

The result becomes:

```text
Card payment duplicated
```

We can then emphasize the predicted intent:

```python
st.markdown("**Suggested intent**")

st.markdown(f"### {readable_prediction}")
```

The `###` Markdown syntax creates a heading.

Notice that we have not changed the original prediction.

We have only changed how it is presented to the user.

This distinction is important. Internal model labels should remain suitable for computation, while their displayed representation should be suitable for the human task.

---

## 4. Presenting numerical information with metrics

In our baseline application, confidence is displayed as ordinary text:

```python
st.write(f"Confidence: {confidence:.1%}")
```

The formatting expression `.1%` converts a value between 0 and 1 into a percentage with one decimal place.

For example:

```python
confidence = 0.836
```

is displayed as:

```text
83.6%
```

### 4.1 Using `st.metric()`

Streamlit provides a dedicated component for displaying important numerical values.

Replace the confidence output with:

```python
st.metric(
    "Model confidence",
    f"{confidence:.1%}"
)
```

The label appears above a prominently displayed value.

This can make important numerical information easier to identify.

Other examples of metrics include:

```python
st.metric("Reviewed cases", 15)

st.metric("Model accuracy", "87.5%")

st.metric("Documents processed", 24)
```

### 4.2 Presenting several metrics

Multiple metrics can be displayed next to each other using columns.

For example:

```python
col1, col2 = st.columns(2)

with col1:
    st.metric("Model confidence", f"{confidence:.1%}")

with col2:
    st.metric("Number of classes", len(model.classes_))
```

We will examine columns in more detail later.

### Design consideration

Visual prominence communicates importance.

A large confidence score may attract more attention than the original customer request or supporting evidence.

We should therefore consider whether emphasizing confidence is appropriate for the intended human task.

A metric changes the presentation of a numerical value. It does not improve the reliability or calibration of that value.

---

## 5. Presenting alternative predictions

Our baseline application presents only the predicted class and its confidence.

However, the classifier provides a probability for every class.

```python
probabilities = model.predict_proba([text])[0]
```

The corresponding class labels are available through:

```python
model.classes_
```

Presenting alternative predictions can help users identify competing interpretations of a request.

### 5.1 Organizing class probabilities

First, import Pandas:

```python
import pandas as pd
```

Create a DataFrame containing the model output:

```python
class_scores = pd.DataFrame({
    "intent": model.classes_,
    "probability": probabilities
})
```

Each row associates a class with its predicted probability.

We can sort the classes according to their probabilities:

```python
class_scores = class_scores.sort_values(
    "probability",
    ascending=False
)
```

The first row now contains the highest-scoring class.

### 5.2 Displaying a simple table

The simplest way to display this information is:

```python
st.table(class_scores.head(5))
```

`st.table()` displays a static table.

For example, the table might contain the following illustrative results:

| Intent | Probability |
|---|---:|
| card_payment_duplicated | 0.63 |
| card_payment_wrong_exchange_rate | 0.12 |
| card_payment_fee_charged | 0.08 |
| pending_card_payment | 0.06 |
| reverted_card_payment | 0.04 |

The actual values depend on the trained model and input text.

### 5.3 Selecting alternative predictions

Since the predicted class is already displayed separately, we only need the next three highest-scoring classes.

```python
alternatives = class_scores[
    class_scores["intent"] != prediction
].head(3).copy()
```

This operation:

1. Excludes the predicted class.
2. Selects the first three remaining classes.
3. Creates a separate DataFrame for presentation.

We can then display the alternatives:

```python
st.subheader("Alternative intents")

st.table(alternatives)
```

We use `.copy()` because we will modify this presentation-specific DataFrame without modifying the original class scores.

### 5.4 Formatting table contents

We can improve the readability of the class labels:

```python
alternatives["intent"] = (
    alternatives["intent"]
    .str.replace("_", " ")
    .str.capitalize()
)
```

We can also create a percentage column:

```python
alternatives["percentage"] = (
    alternatives["probability"] * 100
)
```

Select only the columns we want to display:

```python
display_scores = alternatives[
    ["intent", "percentage"]
]
```

Display the result:

```python
st.dataframe(
    display_scores,
    hide_index=True
)
```

`st.dataframe()` provides an interactive table, with support for sorting, scrolling and customized column presentation.

### 5.5 Visualizing probabilities with progress bars

Streamlit allows us to configure how individual DataFrame columns are presented.

For numerical scores, a `ProgressColumn` provides a compact visual representation.

```python
st.dataframe(
    display_scores,
    column_config={
        "intent": "Alternative intent",

        "percentage": st.column_config.ProgressColumn(
            "Model score",
            format="%.1f%%",
            min_value=0,
            max_value=100
        )
    },
    hide_index=True
)
```

The percentage values remain numeric, but Streamlit represents them using horizontal bars.

The parameters have the following meaning:

| Parameter | Purpose |
|---|---|
| `min_value` | Numerical value corresponding to an empty bar |
| `max_value` | Numerical value corresponding to a full bar |
| `format` | Formatting of the displayed numerical value |
| `hide_index` | Hides the unnecessary DataFrame row index |

Using a consistent range from 0 to 100 makes the bars comparable.

### Design consideration

The alternative scores are the original model probabilities expressed as percentages.

We should not normalize the three alternative predictions again simply to make their bars fill more space. Doing so would change their interpretation.

Also, displaying the top three alternatives does not mean that these are the only plausible classes.

The interface is displaying a selected subset of the model's output.

---

## 6. Organizing the interface layout

Until now, Streamlit has displayed our interface elements vertically.

This is appropriate for simple applications, but an interface containing predictions, numerical scores, tables and explanations can become unnecessarily long.

We can organize related information into separate visual areas.

### 6.1 Configuring the page

Add the following configuration near the beginning of the application, after the imports and before rendering other interface elements:

```python
st.set_page_config(
    page_title="Explainable Intent Classifier",
    layout="wide"
)
```

The `wide` layout allows the application to use more of the available browser width.

This is particularly useful for interfaces that compare information or display visualizations alongside text.

We can also control the initial height of the text input:

```python
text = st.text_area(
    "Customer request",
    "My card was charged twice.",
    height=90
)
```

### 6.2 Using columns

The `st.columns()` function creates horizontal layout areas.

```python
left_column, right_column = st.columns(2)
```

We can add content to each column using a `with` block.

```python
with left_column:
    st.subheader("Model prediction")

    st.write(readable_prediction)

with right_column:
    st.subheader("Model information")

    st.metric("Model confidence", f"{confidence:.1%}")
```

Conceptually, the resulting layout is:

```text
┌──────────────────────┬──────────────────────┐
│ Model prediction     │ Model information    │
│                      │                      │
│ Suggested intent     │ Confidence           │
└──────────────────────┴──────────────────────┘
```

The two columns contain independent interface elements, but they are rendered next to each other.

### 6.3 Controlling relative column widths

The columns do not need to have equal widths.

```python
prediction_column, explanation_column = st.columns([1, 1.5])
```

The second column receives approximately one and a half times the width of the first column.

This is useful when one area contains compact numerical information and another contains a larger visualization.

### 6.4 Organizing predictions and explanations

For our explainable classifier, a useful layout is:

```text
┌─────────────────────────────────────────────────┐
│ Customer request                                │
├──────────────────────┬──────────────────────────┤
│ Model prediction     │ Explanation              │
│                      │                          │
│ Suggested intent     │ Feature contributions    │
│ Confidence           │                          │
│ Alternative intents  │ Interpretation           │
└──────────────────────┴──────────────────────────┘
```

The customer request appears above both columns because it provides the context for the prediction and explanation.

The prediction and explanation are displayed next to each other because they describe the same input.

### 6.5 Using containers

A container groups multiple interface elements.

```python
with st.container(border=True):

    st.markdown("**Suggested intent**")

    st.write(readable_prediction)

    st.metric("Model confidence", f"{confidence:.1%}")
```

The border is optional.

Containers are useful for grouping elements that belong together, such as:

- A prediction and its confidence.
- A document and its source information.
- A candidate value and its supporting evidence.
- A human decision and its available actions.

Avoid adding containers merely to decorate the interface. Grouping should help users understand relationships between information.

### 6.6 Organizing controls in a sidebar

Some controls affect the application without being part of the main task.

For example:

```python
with st.sidebar:

    st.header("Display settings")

    number_of_alternatives = st.slider(
        "Number of alternative intents",
        min_value=1,
        max_value=5,
        value=3
    )
```

We can use the selected number when preparing the table:

```python
alternatives = class_scores[
    class_scores["intent"] != prediction
].head(number_of_alternatives).copy()
```

A sidebar is useful for configuration options, experimental conditions and other controls that do not need to occupy the main information area.

Important task information should not be hidden in the sidebar simply to reduce visual clutter.

---

## 7. Integrating charts

In Lab 09, we used Matplotlib to visualize local feature contributions.

We can reuse these visualizations in Streamlit.

The general process is:

```text
Generate model information
        ↓
Create a Matplotlib figure
        ↓
Display the figure in Streamlit
```

### 7.1 Creating a simple chart

Import Matplotlib:

```python
import matplotlib.pyplot as plt
```

Create a chart of the five highest-scoring classes:

```python
top_classes = class_scores.head(5).copy()

top_classes["intent"] = (
    top_classes["intent"]
    .str.replace("_", " ")
    .str.capitalize()
)

top_classes = top_classes.sort_values("probability")
```

Create the figure:

```python
fig, ax = plt.subplots(figsize=(6, 3))

ax.barh(
    top_classes["intent"],
    top_classes["probability"]
)

ax.set_xlabel("Model probability")

ax.set_xlim(0, 1)

fig.tight_layout()
```

Display the figure:

```python
st.pyplot(fig)

plt.close(fig)
```

`st.pyplot()` renders the Matplotlib figure inside the Streamlit interface.

We close the figure after displaying it because Streamlit may create a new figure each time the script reruns.

### 7.2 Integrating a local explanation

In Demo 2, the explanation calculation is implemented separately from the Streamlit application.

The function:

```python
contributions = explain(model, text, prediction)
```

returns a DataFrame containing:

| Feature | Contribution |
|---|---:|
| charged | 0.82 |
| twice | 1.15 |
| card | 0.31 |

The values above are illustrative.

The explanation function calculates the feature contributions. The Streamlit application decides how to present them.

To reuse the explanation function from Demo 2, the following snippets assume that the application's `explainer.py` module is available in the same directory.

```python
from explainer import explain
```

### 7.3 Selecting features to display

A text classifier may use many features.

Displaying every contribution can produce a difficult-to-read chart.

We can select the ten features with the largest absolute contributions.

```python
contributions = explain(model, text, prediction)

contributions["absolute_contribution"] = (
    contributions["contribution"].abs()
)

top_contributions = contributions.sort_values(
    "absolute_contribution",
    ascending=False
).head(10)

top_contributions = top_contributions.sort_values(
    "contribution"
)
```

The absolute contribution is used to select important features.

The original signed contribution is preserved for the visualization.

### 7.4 Displaying positive and negative contributions

Positive and negative contributions have different interpretations.

We can distinguish them visually using two colors.

```python
colors = [
    "steelblue" if value >= 0 else "indianred"
    for value in top_contributions["contribution"]
]
```

Create the explanation chart:

```python
fig, ax = plt.subplots(figsize=(6, 4))

ax.barh(
    top_contributions["feature"],
    top_contributions["contribution"],
    color=colors
)

ax.axvline(0, color="gray", linewidth=1)

ax.set_xlabel("Contribution to class score")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

st.pyplot(fig)

plt.close(fig)
```

Add a short explanation of the visual encoding:

```python
st.caption(
    "Blue bars increase the selected class score. "
    "Red bars decrease it."
)
```

Remember that these contributions refer to the classifier's linear class score, not directly to changes in the predicted probability.

### 7.5 Handling an empty explanation

Some customer requests may contain no features known to the fitted vectorizer.

In that situation, there is no useful feature contribution chart to display.

```python
if top_contributions.empty:

    st.info("No known features were found in this request.")

else:

    # Create and display the explanation chart.
```

This provides meaningful feedback rather than presenting an empty visualization.

In the complete Demo 2 implementation, place the chart creation code inside the `else` block.

### Design consideration

Selecting the ten largest contributions is a presentation decision.

The explanation algorithm has calculated all active feature contributions. We are choosing a subset to reduce visual complexity.

An explanation containing fewer features may be easier to inspect, but it does not necessarily communicate the complete model behavior.

---

## 8. Displaying images

Some ML applications use images as inputs or produce visual explanations.

Streamlit provides the `st.image()` function for displaying image data.

For example:

```python
from PIL import Image

image = Image.open("example.jpg")

st.image(
    image,
    caption="Original image",
    width=280
)
```

The image path must refer to an available file.

Streamlit can also display image arrays, which is useful when working with NumPy, OpenCV or image explanation libraries.

### 8.1 Receiving an image from the user

The `st.file_uploader()` widget allows the user to upload an image.

```python
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)
```

The widget returns `None` when no file has been uploaded.

```python
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        width=280
    )
```

This image can then be passed to an existing image classification model.

### 8.2 Comparing images

Columns are particularly useful when comparing an original image with an explanation.

Assuming that an explanation function has already generated an image called `highlighted_image`:

```python
original_column, explanation_column = st.columns(2)

with original_column:

    st.image(
        image,
        caption="Original image"
    )

with explanation_column:

    st.image(
        highlighted_image,
        caption="Highlighted regions"
    )
```

This allows users to compare corresponding visual information without repeatedly switching between views.

Demo 3 applies this approach to image classification and LIME explanations.

### Design consideration

When comparing images, make sure that the visual explanation corresponds to the image actually processed by the model.

If the model resizes or crops an image, the explanation may refer to a different representation than the original uploaded image.

Showing these representations clearly helps prevent incorrect interpretations.

---

## 9. Managing additional information

Not every piece of information needs to be visible at all times.

A user may need a prediction immediately, while only occasionally requiring a detailed explanation or additional model information.

Streamlit provides several mechanisms for controlling the visibility of interface elements.

### 9.1 Expandable sections

An expander allows the user to reveal or hide additional information.

```python
with st.expander("Inspect all class scores"):

    st.dataframe(
        class_scores,
        hide_index=True
    )
```

The table is initially hidden inside a collapsible section.

An expander is useful for:

- Additional model scores.
- Detailed explanations.
- Supporting technical information.
- Supplementary source material.
- Information that is useful for occasional inspection.

However, hiding information does not, by default, prevent the Python code inside the expander from executing.

For example:

```python
with st.expander("Inspect explanation"):

    contributions = explain(model, text, prediction)

    st.dataframe(contributions)
```

The explanation is still calculated when the script executes, even if the expander is closed.

An expander primarily controls information visibility.

### 9.2 Conditional display with a checkbox

A checkbox returns a Boolean value indicating whether it is selected.

```python
show_explanation = st.checkbox(
    "Show feature explanation",
    value=False
)
```

We can use this value to control whether the explanation is calculated and displayed.

```python
if show_explanation:

    contributions = explain(
        model,
        text,
        prediction
    )

    st.dataframe(
        contributions,
        hide_index=True
    )
```

Unlike the default expander example, this code only executes the explanation function when the checkbox is selected.

Because the checkbox retains its selected value across ordinary reruns, the explanation updates automatically when the customer request changes while the checkbox remains selected.

### 9.3 On-demand computation with a button

Some explanation methods are computationally expensive.

For example, generating a LIME explanation may require many additional model predictions.

Instead of calculating the explanation whenever the input changes, we can allow the user to request it explicitly.

```python
generate_explanation = st.button(
    "Generate explanation"
)
```

The button returns `True` on the rerun triggered by clicking it.

```python
if generate_explanation:

    contributions = explain(
        model,
        text,
        prediction
    )

    st.dataframe(contributions)
```

For the text classifier, on-demand computation may not be necessary because calculating linear feature contributions is inexpensive.

For more computationally expensive methods, it can be useful.

### 9.4 Providing feedback during computation

A spinner communicates that an operation is being performed.

```python
if st.button("Generate explanation"):

    with st.spinner("Generating explanation..."):

        contributions = explain(
            model,
            text,
            prediction
        )

    st.dataframe(contributions)
```

The spinner disappears when the computation finishes.

Demo 3 uses this pattern for LIME explanations.

### 9.5 Choosing an appropriate mechanism

| Mechanism | Controls visibility | Can avoid unnecessary computation | Typical behavior |
|---|---|---|---|
| Expander | Yes | Not by default | Reveal or hide existing information |
| Checkbox | Yes | Yes, using a conditional block | Maintain an enabled or disabled option |
| Button | Indirectly | Yes, using a conditional block | Request an operation once |

A button does not remain `True` on subsequent unrelated reruns.

Consequently, a result displayed only inside an `if st.button(...)` block may disappear when the user interacts with another widget.

For more persistent interactions, we need to preserve the result using application state. This is addressed in the separate implementation patterns resource.

### Design consideration

Progressive disclosure can reduce information complexity.

However, hiding information can also make it less likely that users inspect it.

If information is essential for assessing a prediction, placing it inside an optional section may undermine the intended decision support.

---

## 10. Integrating predictions, explanations and interaction

In the previous examples, we have seen how to present predictions, confidence scores and explanations through an interactive interface.

As discussed in the lecture, these different types of information do not necessarily originate from the same component.

An AI-assisted application may integrate several sources of information:

| Component | Information provided |
|---|---|
| Predictive model | Predictions, class scores and candidate outputs |
| Uncertainty estimation | Information about the reliability of predictions |
| Explanation method | Information about model behavior |
| Retrieval component | Relevant examples, documents or supporting evidence |
| Application | Task context and information about the ongoing interaction |

The application combines and presents this information according to the requirements of the human task.

```text
                    Input / Task
                         │
                         ▼
                  Predictive model
                         │
                    Prediction
                         │
                         ▼
  Uncertainty ─────► Application ◄───── Explanation
  estimation             ▲              method
                         │
                 Supporting evidence
                         │
                         ▼
                  Human interaction
```

This is a conceptual architecture. Depending on the application, some components may be combined, omitted or implemented independently.

For example, a classifier may directly provide class probabilities, while a separate explanation method uses the classifier and its input to calculate local feature contributions.

### 10.1 Example: combining prediction and explanation

For our banking intent classifier, we can distinguish three responsibilities:

- **Prediction:** Determine the most likely intent and provide class scores.
- **Explanation:** Calculate how individual features contribute to the selected class score.
- **Interaction:** Receive the customer request and determine which information to present.

One possible implementation is to organize these responsibilities into separate Python modules.

This is the approach used in Demo 2:

```text
demo2_text_explanations/
├── app.py
├── model.py
└── explainer.py
```

| Module | Responsibility |
|---|---|
| `model.py` | Load the trained classifier and generate predictions and class scores |
| `explainer.py` | Generate local explanations for a selected prediction |
| `app.py` | Coordinate the components and present information to the user |

The application imports the corresponding functions:

```python
from model import load_model, predict
from explainer import explain
```

It first obtains the prediction and associated model information:

```python
prediction, confidence, class_scores = predict(
    model,
    text
)
```

It can then request additional information from the explanation component:

```python
contributions = explain(
    model,
    text,
    prediction
)
```

The explanation component uses the trained classifier, the input text and the selected class to generate a local explanation.

The application decides which of the available information to present and how to organize it.

```text
Customer request
       │
       ▼
 Predictive model ─────► Prediction and class scores
       │                            │
       ▼                            │
 Explanation method ───► Feature contributions
                                    │
                                    ▼
                               Application
                                    │
                                    ▼
                                  Human
```

### 10.2 Adapting the information to the human task

Having access to an explanation does not mean that the application must always generate or display it.

Depending on the task, the application might:

- Present only the prediction.
- Include confidence and alternative predictions.
- Generate an explanation when requested.
- Present supporting evidence instead of a model explanation.
- Withhold a recommendation when uncertainty is too high.

These decisions belong to the design of the human–AI interaction.

Separating information generation from its presentation also allows us to investigate different forms of decision support without changing the underlying predictive model.

For example, we could compare an interface that presents predictions and confidence with an interface that additionally presents local explanations.

See `demo2_text_explanations/` for an example of this architecture applied to our banking intent classifier.

---

## 11. Practical exercises

The following exercises allow you to explore the interface mechanisms introduced in this tutorial.

Use the existing trained classifier. You do not need to train a new model.

### Exercise 1 — Improve the prediction presentation

Starting from Demo 1:

- Convert the predicted class into a readable label.
- Present confidence using `st.metric()`.
- Add a short qualification explaining the meaning of confidence.

Consider whether the resulting interface gives too much or too little visual importance to the confidence score.

### Exercise 2 — Present alternative interpretations

Extend the application to display the three highest-scoring alternative classes.

Use:

- A Pandas DataFrame.
- Readable class labels.
- A `ProgressColumn`.

Try several customer requests and observe how the distribution of class probabilities changes.

### Exercise 3 — Make the number of alternatives configurable

Add a slider:

```python
number_of_alternatives = st.slider(
    "Number of alternative intents",
    min_value=1,
    max_value=5,
    value=3
)
```

Use the selected value when preparing the alternative predictions.

Consider whether displaying more alternatives necessarily provides better decision support.

### Exercise 4 — Organize information into columns

Create a two-column interface.

Place the prediction and confidence in one column and the alternative predictions in the other.

Experiment with different column widths.

Consider which information needs to be visible together.

### Exercise 5 — Explore explanation presentation

Use Demo 2 and modify the explanation visualization.

Try displaying:

- The five largest feature contributions.
- The ten largest feature contributions.
- Only positive contributions.
- Both positive and negative contributions.

Observe what information is lost or emphasized by each presentation.

### Exercise 6 — Compare information disclosure mechanisms

Modify Demo 2 so that explanations are:

1. Always visible.
2. Available inside an expander.
3. Enabled using a checkbox.
4. Generated after pressing a button.

Observe how the application behaves when the customer request changes.

In particular, distinguish between hiding information and avoiding its computation.

### Exercise 7 — Inspect the image explanation interface

Explore Demo 3.

Identify how the application uses:

- File uploads.
- Columns.
- Image presentation.
- Confidence metrics.
- Alternative predictions.
- On-demand computation.
- Progress feedback.

Consider why explanations are generated automatically in Demo 2 but on demand in Demo 3.

---

## 12. Streamlit quick reference

| Function | Purpose |
|---|---|
| `st.set_page_config()` | Configure the application page |
| `st.title()` | Display the main title |
| `st.header()` | Display a major heading |
| `st.subheader()` | Display a section heading |
| `st.markdown()` | Display formatted text |
| `st.write()` | Display general information |
| `st.caption()` | Display supporting text |
| `st.text_area()` | Receive multiline text input |
| `st.metric()` | Emphasize a numerical value |
| `st.table()` | Display a static table |
| `st.dataframe()` | Display an interactive table |
| `st.column_config.ProgressColumn()` | Visualize numerical values as bars |
| `st.columns()` | Arrange elements horizontally |
| `st.container()` | Group interface elements |
| `st.sidebar` | Place supplementary controls in a sidebar |
| `st.pyplot()` | Display a Matplotlib figure |
| `st.image()` | Display an image |
| `st.file_uploader()` | Receive uploaded files |
| `st.expander()` | Reveal or hide additional information |
| `st.checkbox()` | Enable or disable an option |
| `st.slider()` | Select a numerical value |
| `st.button()` | Trigger an action |
| `st.spinner()` | Communicate ongoing computation |
| `st.info()` | Present informational feedback |
| `st.cache_resource` | Cache expensive resources such as trained models |

You do not need to use every component in your project.

Select the components that support the intended interaction.


## Further reading

Official Streamlit documentation:

- [Get started with Streamlit](https://docs.streamlit.io/get-started)
- [Streamlit execution model](https://docs.streamlit.io/get-started/fundamentals/main-concepts)
- [Streamlit API reference](https://docs.streamlit.io/develop/api-reference)
- [Layout and containers](https://docs.streamlit.io/develop/api-reference/layout)
- [Data display elements](https://docs.streamlit.io/develop/api-reference/data)
- [Chart elements](https://docs.streamlit.io/develop/api-reference/charts)
- [Input widgets](https://docs.streamlit.io/develop/api-reference/widgets)
- [Caching](https://docs.streamlit.io/develop/concepts/architecture/caching)

### Accompanying lab materials

- `demo1_hello_streamlit/` — Connecting a trained model to Streamlit.
- `demo2_text_explanations/` — Presenting text predictions and local feature contributions.
- `demo3_image_explanations/` — Presenting image predictions and LIME explanations.