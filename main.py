
# ==========================================================
# INTERACTIVE NEURAL NETWORK FORMULA SIMULATOR V2
# Customer Purchase Prediction | Single Artificial Neuron
# ==========================================================

# STEP 1 - Import Libraries

import matplotlib

matplotlib.use("TkAgg")

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider, Button, RadioButtons


# STEP 2 - Activation and Loss Functions

def sigmoid(z):

    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def binary_cross_entropy(y, z):

    return np.logaddexp(0, z) - y * z


# STEP 3 - Dashboard Layout

plt.style.use("dark_background")

fig = plt.figure(figsize=(16, 10))

fig.canvas.manager.set_window_title(
    "Neural Network Formula Simulator V2"
)

fig.text(
    0.5, 0.965,
    "INTERACTIVE NEURAL NETWORK FORMULA SIMULATOR",
    ha="center",
    fontsize=19,
    fontweight="bold"
)

fig.text(
    0.5, 0.930,
    "Customer Purchase Prediction | Single Artificial Neuron",
    ha="center",
    fontsize=11,
    color="cyan"
)


# STEP 3.1 - Formula Panels

ax_forward = fig.add_axes([
    0.05, 0.66, 0.43, 0.22
])

ax_loss = fig.add_axes([
    0.53, 0.66, 0.42, 0.22
])

ax_back = fig.add_axes([
    0.05, 0.40, 0.43, 0.21
])

ax_gradient = fig.add_axes([
    0.53, 0.40, 0.42, 0.21
])


# STEP 3.2 - Comparison Graphs

ax_probability = fig.add_axes([
    0.09, 0.09, 0.18, 0.23
])

ax_comparison = fig.add_axes([
    0.34, 0.09, 0.18, 0.23
])


# STEP 4 - Adjustable Parameters

ax_input = fig.add_axes([
    0.68, 0.335, 0.22, 0.018
])

ax_weight = fig.add_axes([
    0.68, 0.285, 0.22, 0.018
])

ax_bias = fig.add_axes([
    0.68, 0.235, 0.22, 0.018
])

ax_lr = fig.add_axes([
    0.68, 0.185, 0.22, 0.018
])


# STEP 4.1 - Input Slider

input_slider = Slider(
    ax_input,
    "Ad Clicks",
    0,
    10,
    valinit=2,
    valstep=1,
    valfmt="%d",
    color="steelblue"
)


# STEP 4.2 - Weight Slider

weight_slider = Slider(
    ax_weight,
    "Weight",
    -5,
    5,
    valinit=-0.70,
    valfmt="%.4f",
    color="mediumpurple"
)


# STEP 4.3 - Bias Slider

bias_slider = Slider(
    ax_bias,
    "Bias",
    -5,
    5,
    valinit=0.90,
    valfmt="%.4f",
    color="orange"
)


# STEP 4.4 - Learning Rate Slider

lr_slider = Slider(
    ax_lr,
    "Learning Rate",
    0.01,
    0.50,
    valinit=0.25,
    valstep=0.01,
    valfmt="%.2f",
    color="mediumseagreen"
)


# STEP 5 - Actual Purchase Selection

radio_axis = fig.add_axes([
    0.59, 0.075, 0.17, 0.075
])

radio_axis.set_title(
    "Actual Purchase",
    fontsize=10,
    pad=8
)

purchase_radio = RadioButtons(
    radio_axis,
    [
        "No Purchase (0)",
        "Purchase (1)"
    ],
    active=0,
    activecolor="cyan"
)


# STEP 6 - Helper Functions

def prepare_panel(ax, title):

    ax.clear()

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():

        spine.set_color("#444444")

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold",
        pad=10
    )


def formula(
        ax,
        text,
        ypos,
        size=15,
        color="white"
):

    ax.text(
        0.5,
        ypos,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=color
    )


# STEP 7 - Store Updated Parameters

state = {
    "new_weight": -0.70,
    "new_bias": 0.90,
    "training_steps": 0
}


# STEP 8 - Main Live Simulator

def update(value=None):

    # Read adjustable parameters

    x = float(input_slider.val)

    w = float(weight_slider.val)

    b = float(bias_slider.val)

    lr = float(lr_slider.val)

    y = int(
        purchase_radio.value_selected
        == "Purchase (1)"
    )


    # ======================================================
    # STEP 8.1 - FORWARD PROPAGATION
    # ======================================================

    # Weighted input

    z = w * x + b

    # Sigmoid activation

    probability = sigmoid(z)

    prepare_panel(
        ax_forward,
        "STEP 1 - FORWARD PROPAGATION"
    )

    formula(
        ax_forward,
        r"$z=wx+b$",
        0.83
    )

    formula(
        ax_forward,
        rf"$z=({w:.4f}\times{x:.0f})"
        rf"+({b:.4f})={z:.4f}$",
        0.63,
        size=14
    )

    formula(
        ax_forward,
        rf"$\hat{{y}}=\frac{{1}}"
        rf"{{1+e^{{-({z:.4f})}}}}$",
        0.36,
        size=17
    )

    formula(
        ax_forward,
        f"Purchase Probability: {probability:.2%}",
        0.10,
        size=15,
        color="cyan"
    )


    # ======================================================
    # STEP 8.2 - LOSS FUNCTION
    # ======================================================

    loss = binary_cross_entropy(y, z)

    prepare_panel(
        ax_loss,
        "STEP 2 - LOSS FUNCTION"
    )

    formula(
        ax_loss,
        r"$L=-[y\ln(\hat{y})"
        r"+(1-y)\ln(1-\hat{y})]$",
        0.78
    )

    # Stable probability expressions for display

    p_positive = sigmoid(z)

    p_negative = sigmoid(-z)

    formula(
        ax_loss,
        rf"$L=-[{y}\ln({p_positive:.4g})"
        rf"+{1-y}\ln({p_negative:.4g})]$",
        0.48,
        size=13
    )

    formula(
        ax_loss,
        f"Binary Cross-Entropy Loss: {loss:.4f}",
        0.15,
        size=16,
        color="orange"
    )


    # ======================================================
    # STEP 8.3 - BACKPROPAGATION
    # ======================================================

    # Prediction error gradient

    delta = probability - y

    # Weight gradient

    dw = delta * x

    # Bias gradient

    db = delta

    prepare_panel(
        ax_back,
        "STEP 3 - BACKPROPAGATION"
    )

    formula(
        ax_back,
        rf"$\delta=\hat{{y}}-y"
        rf"={probability:.4f}-{y}"
        rf"={delta:.4f}$",
        0.78
    )

    formula(
        ax_back,
        rf"$\frac{{\partial L}}{{\partial w}}"
        rf"=\delta x=({delta:.4f})"
        rf"({x:.0f})={dw:.4f}$",
        0.48
    )

    formula(
        ax_back,
        rf"$\frac{{\partial L}}{{\partial b}}"
        rf"=\delta={db:.4f}$",
        0.18,
        color="violet"
    )


    # ======================================================
    # STEP 8.4 - GRADIENT DESCENT
    # ======================================================

    # Update weight

    new_weight = w - lr * dw

    # Update bias

    new_bias = b - lr * db

    state["new_weight"] = new_weight

    state["new_bias"] = new_bias

    prepare_panel(
        ax_gradient,
        "STEP 4 - GRADIENT DESCENT"
    )

    formula(
        ax_gradient,
        r"$w_{new}=w-\alpha"
        r"\frac{\partial L}{\partial w}$",
        0.85
    )

    formula(
        ax_gradient,
        rf"$w_{{new}}={w:.4f}"
        rf"-{lr:.2f}({dw:.4f})"
        rf"={new_weight:.4f}$",
        0.62,
        size=13
    )

    formula(
        ax_gradient,
        rf"$b_{{new}}={b:.4f}"
        rf"-{lr:.2f}({db:.4f})"
        rf"={new_bias:.4f}$",
        0.38,
        size=13
    )

    formula(
        ax_gradient,
        f"New Weight: {new_weight:.4f}   |   "
        f"New Bias: {new_bias:.4f}",
        0.12,
        size=13,
        color="lime"
    )


    # ======================================================
    # STEP 8.5 - PREDICTION AFTER TRAINING
    # ======================================================

    new_z = new_weight * x + new_bias

    new_probability = sigmoid(new_z)

    new_loss = binary_cross_entropy(
        y,
        new_z
    )


    # ======================================================
    # STEP 8.6 - PROBABILITY COMPARISON GRAPH
    # ======================================================

    ax_probability.clear()

    probabilities = [
        probability * 100,
        new_probability * 100
    ]

    bars = ax_probability.bar(
        ["Before", "After"],
        probabilities,
        color=[
            "steelblue",
            "mediumseagreen"
        ],
        width=0.55
    )

    ax_probability.set_title(
        "Purchase Probability",
        fontsize=12,
        pad=10
    )

    ax_probability.set_ylabel(
        "Probability (%)"
    )

    ax_probability.set_ylim(
        0,
        115
    )

    ax_probability.set_yticks(
        [0, 20, 40, 60, 80, 100]
    )

    ax_probability.grid(
        axis="y",
        alpha=0.20
    )

    for bar, val in zip(
            bars,
            probabilities
    ):

        ax_probability.text(
            bar.get_x()
            + bar.get_width() / 2,
            val + 3,
            f"{val:.2f}%",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )


    # ======================================================
    # STEP 8.7 - LOSS COMPARISON GRAPH
    # ======================================================

    ax_comparison.clear()

    losses = [
        float(loss),
        float(new_loss)
    ]

    bars = ax_comparison.bar(
        ["Before", "After"],
        losses,
        color=[
            "orange",
            "mediumseagreen"
            if new_loss <= loss
            else "tomato"
        ],
        width=0.55
    )

    ax_comparison.set_title(
        "Before vs After Loss",
        fontsize=12,
        pad=10
    )

    ax_comparison.set_ylabel(
        "Binary Cross-Entropy"
    )

    # CORRECTED CODE
    # Prevent comparison between list and float.

    max_loss = max(
        max(losses),
        0.000001
    )

    ax_comparison.set_ylim(
        0,
        max_loss * 1.25
    )

    ax_comparison.grid(
        axis="y",
        alpha=0.20
    )

    for bar, val in zip(
            bars,
            losses
    ):

        ax_comparison.text(
            bar.get_x()
            + bar.get_width() / 2,
            val + max_loss * 0.04,
            f"{val:.4f}",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )


    # ======================================================
    # STEP 8.8 - LOSS REDUCTION
    # ======================================================

    reduction = (
        (loss - new_loss) / loss * 100
        if loss > 0
        else 0
    )

    summary.set_text(
        f"Loss Reduction: {reduction:.2f}%"
    )

    summary.set_color(
        "lime"
        if reduction >= 0
        else "tomato"
    )

    step_counter.set_text(
        f"Applied Training Steps: "
        f"{state['training_steps']}"
    )

    fig.canvas.draw_idle()


# STEP 9 - Loss Reduction Summary

summary = fig.text(
    0.75,
    0.035,
    "",
    ha="center",
    fontsize=13,
    fontweight="bold",
    color="lime"
)


# STEP 9.1 - Training Step Counter

step_counter = fig.text(
    0.50,
    0.902,
    "Applied Training Steps: 0",
    ha="center",
    fontsize=10,
    color="lightgray"
)


# STEP 10 - Train Next Step Button

train_axis = fig.add_axes([
    0.79, 0.115, 0.16, 0.04
])

train_button = Button(
    train_axis,
    "TRAIN NEXT STEP",
    color="darkgreen",
    hovercolor="seagreen"
)


def train_next(event):

    new_w = state["new_weight"]

    new_b = state["new_bias"]

    # Expand slider limits when necessary.

    for slider, new_value in [
        (weight_slider, new_w),
        (bias_slider, new_b)
    ]:

        if new_value < slider.valmin:

            slider.valmin = new_value - 1

        if new_value > slider.valmax:

            slider.valmax = new_value + 1

        slider.ax.set_xlim(
            slider.valmin,
            slider.valmax
        )

    # Temporarily disable slider events.

    weight_slider.eventson = False

    bias_slider.eventson = False

    # Apply updated parameters.

    weight_slider.set_val(new_w)

    bias_slider.set_val(new_b)

    # Enable slider events again.

    weight_slider.eventson = True

    bias_slider.eventson = True

    # Increase training step count.

    state["training_steps"] += 1

    update()


train_button.on_clicked(
    train_next
)


# STEP 11 - Reset Button

reset_axis = fig.add_axes([
    0.79, 0.065, 0.16, 0.035
])

reset_button = Button(
    reset_axis,
    "RESET",
    color="dimgray",
    hovercolor="gray"
)


def reset(event):

    sliders = [
        input_slider,
        weight_slider,
        bias_slider,
        lr_slider
    ]

    # Temporarily disable events.

    for slider in sliders:

        slider.eventson = False

    purchase_radio.eventson = False

    # Restore original slider limits.

    for slider in [
        weight_slider,
        bias_slider
    ]:

        slider.valmin = -5

        slider.valmax = 5

        slider.ax.set_xlim(-5, 5)

    # Restore default values.

    input_slider.reset()

    weight_slider.reset()

    bias_slider.reset()

    lr_slider.reset()

    purchase_radio.set_active(0)

    state["training_steps"] = 0

    # Re-enable events.

    for slider in sliders:

        slider.eventson = True

    purchase_radio.eventson = True

    update()


reset_button.on_clicked(reset)


# STEP 12 - Connect Live Controls

input_slider.on_changed(update)

weight_slider.on_changed(update)

bias_slider.on_changed(update)

lr_slider.on_changed(update)

purchase_radio.on_clicked(update)


# STEP 13 - Dashboard Instructions

fig.text(
    0.30,
    0.025,
    "Adjust inputs to observe live mathematical calculations.",
    ha="center",
    fontsize=9,
    color="lightgray"
)


# STEP 14 - Terminal Information

print("=" * 65)

print(
    "INTERACTIVE NEURAL NETWORK FORMULA SIMULATOR V2"
)

print("=" * 65)

print("Business Application: Customer Purchase Prediction")

print("Architecture: Single Artificial Neuron")

print("Activation Function: Sigmoid")

print("Loss Function: Binary Cross-Entropy")

print("Optimization Algorithm: Gradient Descent")

print("-" * 65)

print("Default Input: 2 Ad Clicks")

print("Initial Weight: -0.70")

print("Initial Bias: 0.90")

print("Actual Purchase: 0")

print("Learning Rate: 0.25")

print("=" * 65)


# STEP 15 - Launch Simulator

update()

plt.show()
