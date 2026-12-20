"""
Web interface (Gradio) for the GBARD model.

It calls the same GBARDPredictor as the API, so the interface and the API always return the same prediction.
"""

import gradio as gr

from app.predictor import InputError


def build_ui(get_predictor):
    """get_predictor is a function returning the loaded predictor (it is loaded when the server starts)."""

    def options():
        p = get_predictor()
        if p is None:
            return [], []
        countries = sorted(f"{name} ({code})" for code, name in p.countries.items())
        objectives = [f"{name} ({code})" for code, name in sorted(p.objectives.items())]
        return countries, objectives

    def code_of(choice):
        # "Canada (CAN)" -> "CAN"
        return choice.rsplit("(", 1)[-1].rstrip(")") if choice else choice

    def fill_from_data(country, objective, year):
        """Look up the 3 past budgets in the OECD data."""
        p = get_predictor()
        try:
            b1, b2, b3 = p.lookup_past_budgets(p.resolve_country(code_of(country)),
                                               p.resolve_objective(code_of(objective)), int(year))
            return b1, b2, b3, ""
        except (InputError, TypeError, ValueError) as e:
            return None, None, None, f"⚠️ {e}"

    def run(country, objective, year, b1, b2, b3):
        p = get_predictor()
        if p is None:
            return "⚠️ The model is not loaded. Please try again later."
        if not country or not objective:
            return "⚠️ Please choose a country and an objective."
        if any(v is None for v in (year, b1, b2, b3)):
            return "⚠️ Please fill in the year and the 3 past budgets (or click 'Fill from OECD data')."
        try:
            r = p.predict(code_of(country), code_of(objective), int(year), float(b1), float(b2), float(b3))
        except InputError as e:
            # Show the field names as they appear on the screen
            msg = (str(e).replace("budget_1y_ago", "Budget 1 year before")
                   .replace("budget_2y_ago", "Budget 2 years before")
                   .replace("budget_3y_ago", "Budget 3 years before"))
            return f"⚠️ {msg}"
        except Exception:
            return "⚠️ Something went wrong on the server. Please try again."

        lines = [
            f"### Predicted {r['year']} budget: **{r['predicted_budget_musd']:,.1f} M USD**",
            f"{r['country_name']}, {r['objective_name']}",
            "",
            "| | Million USD PPP (2020 prices) |",
            "|---|---|",
            f"| Model prediction | {r['predicted_budget_musd']:,.1f} |",
            f"| Baseline (last year's budget) | {r['baseline_last_year_musd']:,.1f} |",
            f"| Predicted change vs last year | {r['predicted_change_pct']:+.1f}% |",
        ]
        if r["actual_budget_musd"] is not None:
            lines.append(f"| Actual budget (OECD) | {r['actual_budget_musd']:,.1f} |")
        for w in r["warnings"]:
            lines.append(f"\n⚠️ {w}")
        return "\n".join(lines)

    countries, objectives = options()

    with gr.Blocks(title="GBARD Budget Predictor") as demo:
        gr.Markdown(
            "# Government R&D Budget Predictor\n"
            "Predicts next year's government R&D budget for a country and research area, "
            "from its 3 previous budgets (OECD GBARD data, million USD PPP at 2020 prices). "
            "Model: tuned XGBoost from Assignment #1. API documentation: [/docs](/docs)."
        )
        with gr.Row():
            country = gr.Dropdown(countries, label="Country", value="Canada (CAN)" if countries else None)
            objective = gr.Dropdown(objectives, label="Research objective",
                                    value=next((o for o in objectives if "NABS07" in o), None))
            year = gr.Number(label="Year to predict", value=2021, precision=0)
        fill_btn = gr.Button("Fill past budgets from OECD data")
        with gr.Row():
            b1 = gr.Number(label="Budget 1 year before (M USD)")
            b2 = gr.Number(label="Budget 2 years before (M USD)")
            b3 = gr.Number(label="Budget 3 years before (M USD)")
        fill_msg = gr.Markdown()
        predict_btn = gr.Button("Predict", variant="primary")
        output = gr.Markdown()

        fill_btn.click(fill_from_data, [country, objective, year], [b1, b2, b3, fill_msg])
        predict_btn.click(run, [country, objective, year, b1, b2, b3], output)

    return demo
