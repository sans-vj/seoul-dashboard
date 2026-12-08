# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.4.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "pingouin==0.7.0",
#     "scipy==1.18.1",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    return alt, mo, np, pd, sm


@app.cell
def _(pd):

    url = "https://archive.ics.uci.edu/static/public/560/data.csv"

    df = pd.read_csv(url)
    return (df,)


@app.cell
def _(df, pd):
    bike_df = df.copy()

    # Convert date column
    bike_df["Date"] = pd.to_datetime(
        bike_df["Date"], dayfirst=True
    )

    # Remove non-functioning hours
    bike_df = bike_df[
        bike_df["Functioning Day"] == "Yes"
    ].copy()

    # Rename columns
    bike_df = bike_df.rename(columns={
        "Rented Bike Count": "bike_count",
        "Wind speed": "Wind_speed",
        "Solar Radiation": "Solar_Radiation",
        "Dew point temperature": "Dew_point_temperature"
    })

    # Create time variables
    bike_df["Month"] = bike_df["Date"].dt.month
    bike_df["Weekday"] = bike_df["Date"].dt.day_of_week
    return (bike_df,)


@app.cell
def _(bike_df, np, pd):
    day_df = bike_df.copy()

    _is_weekday = day_df["Weekday"] < 5
    _is_holiday = day_df["Holiday"] == "Holiday"

    day_df["day_type"] = np.select(
        [
            _is_weekday & ~_is_holiday,
            _is_weekday & _is_holiday,
            ~_is_weekday & ~_is_holiday,
            ~_is_weekday & _is_holiday,
        ],
        ["weekday", "weekday_holiday", "weekend", "weekend_holiday"],
        default="other",
    )

    # night 0-5, morning rush 6-9, daytime 10-16, evening rush 17-19, evening 20-23
    day_df["time_of_day"] = pd.cut(
        day_df["Hour"],
        bins=[-1, 5, 9, 16, 19, 23],
        labels=["night", "morning_rush", "daytime", "evening_rush", "evening"],
    ).astype(str)
    return (day_df,)


@app.cell
def _(day_df, pd):
    numeric_predictors = [
        "Temperature",
        "Humidity",
        "Wind_speed",
        "Solar_Radiation",
        "Rainfall",
        "Snowfall",
    ]

    model_dummies = pd.get_dummies(
        day_df[["Seasons", "day_type", "time_of_day"]],
        dtype=int,
    )

    model_dummies = model_dummies.drop(
        columns=["Seasons_Autumn", "day_type_weekday", "time_of_day_daytime"]
    )

    dummy_columns = model_dummies.columns.tolist()

    model_df = pd.concat([day_df, model_dummies], axis=1)

    predictor_columns = numeric_predictors + dummy_columns
    return dummy_columns, model_df, predictor_columns


@app.cell
def _(model_df, predictor_columns, sm):
    y = model_df["bike_count"]

    X = model_df[predictor_columns].astype(float)

    X = sm.add_constant(X)

    pois_model = sm.GLM(
        y,
        X,
        family=sm.families.Poisson()
    ).fit()
    return X, pois_model


@app.cell
def _(pois_model):
    poisson_dispersion = pois_model.deviance / pois_model.df_resid


@app.cell
def _(model_df, np, predictor_columns, sm):
    nb_features = model_df[predictor_columns].astype(float)

    nb_means = nb_features.mean()
    nb_stds = nb_features.std()

    nb_scaled = (nb_features - nb_means) / nb_stds

    nb_X = sm.add_constant(nb_scaled)

    nb_y = model_df["bike_count"]

    nb_initial = sm.GLM(
        nb_y,
        nb_X,
        family=sm.families.NegativeBinomial(alpha=1.0)
    ).fit()

    nb_start = np.append(nb_initial.params, 1.0)

    nb_alpha_fit = sm.NegativeBinomial(
        nb_y,
        nb_X
    ).fit(
        start_params=nb_start,
        method="bfgs",
        maxiter=2000,
        disp=False
    )

    alpha_hat = nb_alpha_fit.params["alpha"]
    return alpha_hat, nb_alpha_fit, nb_means, nb_stds, nb_y


@app.cell
def _(
    X,
    alpha_hat,
    nb_alpha_fit,
    nb_means,
    nb_stds,
    nb_y,
    np,
    predictor_columns,
    sm,
):
    _nb_beta = nb_alpha_fit.params[predictor_columns]

    _nb_original_beta = _nb_beta / nb_stds

    _nb_intercept = (
        nb_alpha_fit.params["const"]
        - (_nb_original_beta * nb_means).sum()
    )

    _nb_start_original = np.append(
        _nb_intercept,
        _nb_original_beta
    )

    nb_model = sm.GLM(
        nb_y,
        X,
        family=sm.families.NegativeBinomial(
            alpha=alpha_hat
        )
    ).fit(
        start_params=_nb_start_original,
        maxiter=500,
        tol=1e-6
    )
    return (nb_model,)


@app.cell
def _(nb_model, np, pd, pois_model):
    nb_dispersion = (
        nb_model.pearson_chi2 / nb_model.df_resid
    )

    comparison_df = pd.DataFrame({
        "Model": ["Poisson", "Negative Binomial"],
        "AIC": [pois_model.aic, nb_model.aic + 2],
        "Deviance per df": [
            pois_model.deviance / pois_model.df_resid,
            nb_model.deviance / nb_model.df_resid,
        ],
        "Residuals outside ±2 (%)": [
            (np.abs(pois_model.resid_pearson) > 2).mean() * 100,
            (np.abs(nb_model.resid_pearson) > 2).mean() * 100,
        ],
    }).round(2)
    return (comparison_df,)


@app.cell
def _(alt, nb_model, np, pd):
    weather_effects = pd.DataFrame({
        "Variable": [
            "Temperature",
            "Humidity",
            "Wind_speed",
            "Solar_Radiation",
            "Rainfall",
            "Snowfall"
        ]
    })

    weather_effects["Multiplier"] = np.exp(
        nb_model.params[
            weather_effects["Variable"]
        ].values
    )

    weather_effects["Percentage_change"] = (
        weather_effects["Multiplier"] - 1
    ) * 100

    weather_effect_chart = alt.Chart(
        weather_effects
    ).mark_bar().encode(
        x=alt.X(
            "Percentage_change:Q",
            title="Change in expected bike rentals (%)"
        ),
        y=alt.Y(
            "Variable:N",
            sort="-x",
            title="Weather condition"
        ),
        color=alt.condition(
            alt.datum.Percentage_change > 0,
            alt.value("steelblue"),
            alt.value("tomato")
        ),
        tooltip=[
            "Variable",
            "Multiplier",
            "Percentage_change"
        ]
    ).properties(
        width=750,
        height=350,
        title="How Weather Conditions Affect Bike Rentals"
    ).interactive()
    return (weather_effect_chart,)


@app.cell
def _(alt, dummy_columns, nb_model, np, pd):
    category_effects = pd.DataFrame({
        "Variable": dummy_columns,
        "Multiplier": np.exp(
            nb_model.params[dummy_columns].values
        )
    })

    category_effects["Percentage_change"] = (
        category_effects["Multiplier"] - 1
    ) * 100

    category_effect_chart = alt.Chart(
        category_effects
    ).mark_bar(color="steelblue").encode(
        x=alt.X(
            "Percentage_change:Q",
            title="Change in expected bike rentals (%)"
        ),
        y=alt.Y(
            "Variable:N",
            sort="-x",
            title="Season and day type"
        ),
        tooltip=[
            "Variable",
            "Multiplier",
            "Percentage_change"
        ]
    ).properties(
        width=750,
        height=350,
        title="Season and Day Type Effects on Bike Rentals"
    ).interactive()
    return (category_effect_chart,)


@app.cell
def _(mo):
    model_selector = mo.ui.dropdown(
        options=["Poisson", "Negative Binomial"],
        value="Negative Binomial",
        label="Select regression model"
    )
    return (model_selector,)


@app.cell
def _(alt, model_selector, nb_model, np, pd, pois_model, predictor_columns):
    selected_model = (
        pois_model
        if model_selector.value == "Poisson"
        else nb_model
    )

    interactive_effects = pd.DataFrame({
        "Variable": predictor_columns,
        "Multiplier": np.exp(
            selected_model.params[predictor_columns].values
        ),
        "P_value": selected_model.pvalues[
            predictor_columns
        ].values
    })

    interactive_effects["Percentage_change"] = (
        interactive_effects["Multiplier"] - 1
    ) * 100

    interactive_model_chart = alt.Chart(
        interactive_effects
    ).mark_bar().encode(
        x=alt.X(
            "Percentage_change:Q",
            title="Change in expected bike rentals (%)"
        ),
        y=alt.Y("Variable:N", sort="-x"),
        color=alt.condition(
            alt.datum.Percentage_change > 0,
            alt.value("steelblue"),
            alt.value("tomato")
        ),
        tooltip=[
            "Variable",
            "Multiplier",
            "Percentage_change",
            "P_value"
        ]
    ).properties(
        width=750,
        height=450,
        title=model_selector.value + " - Rental Demand"
    )
    return (interactive_model_chart,)


@app.cell
def _(comparison_df, mo):
    ## partly written by AI
    _p = comparison_df.set_index("Model").loc["Poisson"]
    _n = comparison_df.set_index("Model").loc["Negative Binomial"]

    a = mo.md(f"""
    ## Part 1: What drives bike rental demand?

    ### Main findings

    - Higher temperatures are associated with more bike rentals.
    - Rainfall and snowfall are associated with fewer rentals.
    - Wind speed and sunshine have no clear effect once the other conditions are included.
    - Winter has lower expected bike rentals compared with autumn.
    - Weekend holidays have fewer expected rentals compared with normal weekdays.

    ### Model comparison

    The Poisson model shows severe overdispersion.
    The Negative Binomial model performs better on the observed data:

    - Deviance per degree of freedom decreases from {_p["Deviance per df"]:.1f} to {_n["Deviance per df"]:.2f}.
    - Residuals outside ±2 decrease from {_p["Residuals outside ±2 (%)"]:.1f}% to {_n["Residuals outside ±2 (%)"]:.1f}%.
    - AIC decreases from {_p["AIC"]:,.0f} to {_n["AIC"]:,.0f}.

    ### Conclusion

    The Negative Binomial model is more suitable for this dataset because it accounts for
    extra variation in bicycle rentals. Use the dropdown below to compare both models.

    The results show statistical associations, not causation. Each bar refers to a different
    step (per 10 °C, per mm of rain, and so on), so compare bars with care.
    """)
    return (a,)


@app.cell
def _(alt, model_df):
    hourly_demand = (
        model_df.groupby(["Hour", "day_type"])["bike_count"]
        .mean()
        .reset_index()
    )

    hourly_demand_chart = alt.Chart(
        hourly_demand
    ).mark_line(point=True).encode(
        x=alt.X("Hour:O", title="Hour of the day"),
        y=alt.Y(
            "bike_count:Q",
            title="Average rented bikes"
        ),
        color=alt.Color("day_type:N", title="Day type"),
        tooltip=["Hour", "day_type", "bike_count"]
    ).properties(
        width=750,
        height=350,
        title="Average Hourly Bike Rentals by Day Type"
    ).interactive()
    return hourly_demand, hourly_demand_chart


@app.cell
def _(hourly_demand, mo):
    ## partly written by AI
    _wd = hourly_demand[hourly_demand["day_type"] == "weekday"].set_index("Hour")["bike_count"]
    _am = int(_wd.loc[5:11].idxmax())
    _pm = int(_wd.loc[14:21].idxmax())
    _lowest = hourly_demand.groupby("day_type")["bike_count"].mean().idxmin()

    b= mo.md(f"""
    ### Hourly rental patterns

    - Normal weekdays have two rental peaks, at {_am}:00 and {_pm}:00.
    - At {_pm}:00, weekday rentals reach about {_wd[_pm]:.0f} bicycles per hour.
    - Weekend rentals increase gradually during the day.
    - The day type with the lowest average rentals is **{_lowest.replace("_", " ")}**.

    Transport planners should prepare more bicycles during weekday morning and evening
    rush hours.

    These are observed rental averages, not adjusted model estimates.
    """)
    return (b,)


@app.cell(hide_code=True)
def _(mo):

    mo.md("""
    ---
    ## Part 2: When is demand hardest to predict?

    The negative binomial model is used for everything below.
    A **Pearson residual** is the miss of the model (observed minus
    expected rentals), divided by the spread the model itself expects
    for that hour. Values beyond ±2 are surprising misses.
    """)


@app.cell
def _(model_df, nb_model, pois_model):
    res_df = model_df[[
        "Hour", "day_type", "Seasons", "Temperature", "Humidity",
        "Wind_speed", "Rainfall", "Snowfall", "bike_count"
    ]].copy()

    res_df["fitted_nb"] = nb_model.fittedvalues
    res_df["fitted_pois"] = pois_model.fittedvalues
    res_df["pearson_nb"] = nb_model.resid_pearson
    res_df["abs_pearson"] = res_df["pearson_nb"].abs()
    res_df["outside_2"] = (res_df["abs_pearson"] > 2).astype(float) * 100
    res_df["abs_error"] = (
        res_df["bike_count"] - res_df["fitted_nb"]
    ).abs()
    return (res_df,)


@app.cell
def _(res_df):
    res_hour = res_df.groupby("Hour").agg(
        avg_rentals=("bike_count", "mean"),
        avg_predicted=("fitted_nb", "mean"),
        mean_abs_pearson=("abs_pearson", "mean"),
        share_outside_2=("outside_2", "mean"),
        avg_abs_error=("abs_error", "mean"),
    ).reset_index().round(2)
    return (res_hour,)


@app.cell
def _(mo):
    metric_options = {
        "Typical miss (size of Pearson residual)": "mean_abs_pearson",
        "Hours with a surprising miss (outside ±2, %)": "share_outside_2",
        "Typical miss in number of bikes": "avg_abs_error",
    }

    metric_selector = mo.ui.dropdown(
        options=metric_options,
        value="Typical miss (size of Pearson residual)",
        label="How to measure the miss"
    )
    return metric_options, metric_selector


@app.cell
def _(alt, metric_options, metric_selector, res_hour):
    _metric = metric_selector.value
    _label = next(k for k, v in metric_options.items() if v == _metric)
    _worst = int(res_hour.loc[res_hour[_metric].idxmax(), "Hour"])

    hour_residual_chart = alt.Chart(res_hour).mark_bar().encode(
        x=alt.X("Hour:O", title="Hour of the day"),
        y=alt.Y(f"{_metric}:Q", title=_label),
        color=alt.condition(
            alt.datum.Hour == _worst,
            alt.value("tomato"),
            alt.value("steelblue")
        ),
        tooltip=[
            "Hour",
            alt.Tooltip("avg_rentals:Q", format=".0f"),
            alt.Tooltip("avg_predicted:Q", format=".0f"),
            alt.Tooltip("mean_abs_pearson:Q", format=".2f"),
            alt.Tooltip("share_outside_2:Q", format=".1f"),
            alt.Tooltip("avg_abs_error:Q", format=".0f"),
        ]
    ).properties(
        width=750,
        height=320,
        title="Where the model misses, by hour of the day (worst hour in red)"
    )
    return (hour_residual_chart,)


@app.cell
def _(mo):
    weather_selector = mo.ui.dropdown(
        options=[
            "Temperature", "Humidity", "Wind_speed", "Rainfall", "Snowfall"
        ],
        value="Rainfall",
        label="Weather condition"
    )
    return (weather_selector,)


@app.cell
def _(alt, metric_options, metric_selector, pd, res_df, weather_selector):
    _var = weather_selector.value
    _metric = metric_selector.value
    _label = next(k for k, v in metric_options.items() if v == _metric)
    _tmp = res_df.copy()

    if _var in ("Rainfall", "Snowfall"):
        _unit = "mm" if _var == "Rainfall" else "cm"
        _labels = ["None", f"Up to 1 {_unit}", f"Above 1 {_unit}"]
        _tmp["bin"] = pd.cut(
            _tmp[_var], [-0.01, 0, 1, float("inf")], labels=_labels
        ).astype(str)
        _order = _labels
    else:
        _cut = pd.qcut(_tmp[_var], 5, duplicates="drop")
        _order = [
            f"{c.left:.1f} to {c.right:.1f}" for c in _cut.cat.categories
        ]
        _tmp["bin"] = _cut.map(
            lambda c: f"{c.left:.1f} to {c.right:.1f}"
        ).astype(str)

    _weather_res = _tmp.groupby("bin").agg(
        hours=("bike_count", "size"),
        avg_rentals=("bike_count", "mean"),
        mean_abs_pearson=("abs_pearson", "mean"),
        share_outside_2=("outside_2", "mean"),
        avg_abs_error=("abs_error", "mean"),
    ).reset_index()

    weather_residual_chart = alt.Chart(_weather_res).mark_bar(
        color="steelblue"
    ).encode(
        x=alt.X("bin:N", sort=_order, title=_var + " (groups of hours)"),
        y=alt.Y(f"{_metric}:Q", title=_label),
        tooltip=[
            "bin",
            "hours",
            alt.Tooltip("avg_rentals:Q", format=".0f"),
            alt.Tooltip("mean_abs_pearson:Q", format=".2f"),
            alt.Tooltip("share_outside_2:Q", format=".1f"),
            alt.Tooltip("avg_abs_error:Q", format=".0f"),
        ]
    ).properties(
        width=600,
        height=300,
        title="Where the model misses, by " + _var
    )
    return (weather_residual_chart,)


@app.cell
def _(mo, res_df, res_hour):
    _top_hours = (
        res_hour.sort_values("mean_abs_pearson", ascending=False)
        .head(5)[[
            "Hour", "avg_rentals", "avg_predicted",
            "mean_abs_pearson", "share_outside_2", "avg_abs_error"
        ]]
        .round(2)
        .reset_index(drop=True)
    )

    _combo = res_df.groupby(["Hour", "day_type"]).agg(
        hours=("bike_count", "size"),
        avg_rentals=("bike_count", "mean"),
        mean_abs_pearson=("abs_pearson", "mean"),
        share_outside_2=("outside_2", "mean"),
    ).reset_index()

    _top_combo = (
        _combo[_combo["hours"] >= 30]
        .sort_values("mean_abs_pearson", ascending=False)
        .head(5)
        .round(2)
        .reset_index(drop=True)
    )

    c = mo.vstack([
        mo.md("### Hours where the model performs worst"),
        mo.md("**By hour of the day** (all days together)"),
        _top_hours,
        mo.md("**By hour and type of day** (only groups with at least 30 hours)"),
        _top_combo,
    ])
    return (c,)


@app.cell
def _(alpha_hat, nb_model, pois_model, res_df):
    from scipy import stats

    _mu_nb = nb_model.fittedvalues.to_numpy()
    _mu_p = pois_model.fittedvalues.to_numpy()
    _n = 1 / alpha_hat
    _p = 1 / (1 + alpha_hat * _mu_nb)

    interval_df = res_df[["Hour", "day_type", "Seasons", "bike_count"]].copy()
    interval_df["nb_mean"] = _mu_nb
    interval_df["nb_low"] = stats.nbinom.ppf(0.05, _n, _p)
    interval_df["nb_high"] = stats.nbinom.ppf(0.95, _n, _p)
    interval_df["pois_mean"] = _mu_p
    interval_df["pois_low"] = stats.poisson.ppf(0.05, _mu_p)
    interval_df["pois_high"] = stats.poisson.ppf(0.95, _mu_p)
    return (interval_df,)


@app.cell
def _(interval_df, pd):
    def _summary(low, high):
        _inside = (
            (interval_df["bike_count"] >= low)
            & (interval_df["bike_count"] <= high)
        )
        return (
            (high - low).mean(),
            _inside.mean() * 100
        )

    _nb_w, _nb_c = _summary(interval_df["nb_low"], interval_df["nb_high"])
    _po_w, _po_c = _summary(interval_df["pois_low"], interval_df["pois_high"])

    coverage_df = pd.DataFrame({
        "Model": ["Poisson", "Negative Binomial"],
        "Average width of 90% range (bikes)": [_po_w, _nb_w],
        "Observed hours inside the range (%)": [_po_c, _nb_c],
    }).round(1)
    return (coverage_df,)


@app.cell
def _(interval_df, mo):
    season_selector = mo.ui.dropdown(
        options=sorted(interval_df["Seasons"].unique().tolist()),
        value="Spring",
        label="Season"
    )

    daytype_selector = mo.ui.dropdown(
        options=sorted(interval_df["day_type"].unique().tolist()),
        value="weekday",
        label="Type of day"
    )

    d = mo.hstack([season_selector, daytype_selector], justify="start")
    return d, daytype_selector, season_selector


@app.cell
def _(alt, daytype_selector, interval_df, mo, pd, season_selector):
    _sub = interval_df[
        (interval_df["Seasons"] == season_selector.value)
        & (interval_df["day_type"] == daytype_selector.value)
    ]

    if _sub.empty:
        interval_output = mo.md(
            "No hours in the data for this combination. Pick another."
        )
    else:
        _g = _sub.groupby("Hour").mean(numeric_only=True).reset_index()

        _bands = pd.concat([
            pd.DataFrame({
                "Hour": _g["Hour"], "Model": "Negative Binomial",
                "low": _g["nb_low"], "high": _g["nb_high"]
            }),
            pd.DataFrame({
                "Hour": _g["Hour"], "Model": "Poisson",
                "low": _g["pois_low"], "high": _g["pois_high"]
            }),
        ])

        _area = alt.Chart(_bands).mark_area(opacity=0.35).encode(
            x=alt.X("Hour:Q", title="Hour of the day",
                    axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("low:Q", title="Rented bikes per hour"),
            y2="high:Q",
            color=alt.Color("Model:N", title="90% range of")
        )

        _line = alt.Chart(_g).mark_line(
            color="black", point=True
        ).encode(
            x="Hour:Q",
            y="bike_count:Q",
            tooltip=[
                "Hour",
                alt.Tooltip("bike_count:Q", title="Observed average", format=".0f"),
                alt.Tooltip("nb_low:Q", title="NB low", format=".0f"),
                alt.Tooltip("nb_high:Q", title="NB high", format=".0f"),
            ]
        )

        interval_output = (_area + _line).properties(
            width=750,
            height=350,
            title=(
                "Plausible rentals per hour: "
                + season_selector.value + ", " + daytype_selector.value
                + " (black = observed average)"
            )
        )
    return (interval_output,)


@app.cell
def _(mo, res_df):
    _by_day = res_df.groupby("day_type").agg(
        hours=("bike_count", "size"),
        mean_abs_pearson=("abs_pearson", "mean"),
        share_outside_2=("outside_2", "mean"),
    ).round(2)

    _by_season = res_df.groupby("Seasons").agg(
        hours=("bike_count", "size"),
        mean_abs_pearson=("abs_pearson", "mean"),
        share_outside_2=("outside_2", "mean"),
    ).round(2)

    e = mo.vstack([
        mo.md("**Model misses by type of day**"),
        _by_day.reset_index(),
        mo.md("**Model misses by season**"),
        _by_season.reset_index(),
    ])
    return (e,)


@app.cell
def _(coverage_df, interval_df, mo, res_hour):
    ### AI-written cell (Part 2)
    _width = (interval_df["nb_high"] - interval_df["nb_low"])
    _width_by_hour = _width.groupby(interval_df["Hour"]).mean()
    _widest = int(_width_by_hour.idxmax())
    _narrowest = int(_width_by_hour.idxmin())

    _w = res_hour.loc[res_hour["mean_abs_pearson"].idxmax()]
    _b = res_hour.loc[res_hour["avg_abs_error"].idxmax()]
    _nb = coverage_df.set_index("Model").loc["Negative Binomial"]
    _po = coverage_df.set_index("Model").loc["Poisson"]

    _wcol = "Average width of 90% range (bikes)"
    _ccol = "Observed hours inside the range (%)"

    f = mo.md(f"""
    ### Verdict: when is demand hardest to predict?

    - In **bikes**, the largest typical miss is at **{int(_b["Hour"])}:00**
      (about {_b["avg_abs_error"]:.0f} bikes). Busy hours are uncertain
      in absolute numbers because the spread grows with the expected count.
    - Relative to what the model expects, the **worst-fitting hour** is
      **{int(_w["Hour"])}:00** (average Pearson residual size
      {_w["mean_abs_pearson"]:.2f}, {_w["share_outside_2"]:.1f}% of hours
      outside ±2). On average the model expects {_w["avg_predicted"]:.0f} bikes
      at that hour, the real average is {_w["avg_rentals"]:.0f}. Our time-of-day
      groups are broad, so a sharp peak at one hour gets smoothed out.
    - The 90% range of plausible rentals is **widest at {_widest}:00**
      ({_width_by_hour[_widest]:.0f} bikes wide on average) and
      **narrowest at {_narrowest}:00** ({_width_by_hour[_narrowest]:.0f} bikes).
      Plan more spare bikes for the wide hours.
    - Negative binomial 90% ranges contain **{_nb[_ccol]:.1f}%** of the observed
      hours (average width {_nb[_wcol]:.0f} bikes). Poisson ranges contain
      only **{_po[_ccol]:.1f}%** (average width {_po[_wcol]:.0f} bikes):
      they look precise but are too narrow to plan with.

    **Limits:** the data count rentals, not demand. In busy hours with
    empty stations, true demand may be higher than the count. The data
    cover one year and city totals only, so this cannot say which stations
    need spare bikes.
    """)
    return (f,)


@app.cell
def _(mo):
    g = mo.md("""
    # Group 7 · Seoul's shared bikes: what drives demand, and how sure can we be?

    **Members:** Sumitsinh Dharmendra Rahevar · Sana Ullah Khan · Sanskriti Vijayvargiya
    """)
    return (g,)


@app.cell
def _(mo):
    tab_names = [
        "1 · What drives demand?",
        "2 · Hardest to predict",
        "3 · Poisson vs negative binomial",
    ]
    tabs = mo.ui.tabs({name: mo.md("") for name in tab_names})
    return tab_names, tabs


@app.cell
def _(
    a,
    b,
    c,
    category_effect_chart,
    comparison_df,
    coverage_df,
    d,
    e,
    f,
    hour_residual_chart,
    hourly_demand_chart,
    interactive_model_chart,
    interval_df,
    interval_output,
    metric_selector,
    mo,
    model_selector,
    nb_model,
    np,
    pd,
    pois_model,
    predictor_columns,
    res_hour,
    tab_names,
    weather_effect_chart,
    weather_residual_chart,
    weather_selector,
):
    _cov = coverage_df.set_index("Model")
    _ccol = "Observed hours inside the range (%)"
    _wcol = "Average width of 90% range (bikes)"

    # numbers for the summary tab
    _pct = lambda v, step=1: (np.exp(nb_model.params[v] * step) - 1) * 100

    _width = interval_df["nb_high"] - interval_df["nb_low"]
    _width_by_hour = _width.groupby(interval_df["Hour"]).mean()
    _widest = int(_width_by_hour.idxmax())
    _worst = res_hour.loc[res_hour["mean_abs_pearson"].idxmax()]
    _best = (_cov[_ccol] - 90).abs().idxmin()

    summary = mo.vstack([
        mo.md("""

    We model the number of bike rentals per hour in Seoul with two count models
    (Poisson and negative binomial) and use them to answer the three questions of
    the transport department. Use the tabs above for the details.
    """),
        mo.hstack([
            mo.stat(
                value=f"{_pct('time_of_day_evening_rush'):+.0f}%",
                label="Evening rush vs daytime",
                caption="same weather and day",
            ),
            mo.stat(
                value=f"{_pct('Seasons_Winter'):+.0f}%",
                label="Winter vs autumn",
                caption="same temperature",
            ),
            mo.stat(
                value=f"{_pct('Rainfall'):+.0f}%",
                label="Per mm of rain",
                caption="in that hour",
            ),
        ], justify="space-around"),
        mo.md(f"""
    **1 · What drives demand?** Time of day, season and temperature move demand
    the most. Rain and snow lower it. Every extra 10 °C gives
    {_pct('Temperature', 10):+.0f}% rentals.

    **2 · When is it hardest to predict?** Busy hours: the 90% range of plausible
    rentals is widest at **{_widest}:00**. The model also misses most at
    **{int(_worst["Hour"])}:00**, where our broad time-of-day groups smooth out a
    sharp peak.

    **3 · Does the model choice matter?** Yes for planning. The Poisson 90% range
    holds only {_cov.loc["Poisson", _ccol]:.0f}% of the real hours, the negative
    binomial range {_cov.loc["Negative Binomial", _ccol]:.0f}%.
    **Use the {_best.lower()} model to plan spare bikes.**

    **Keep in mind:** the data count rentals, not demand (an empty station hides
    demand), and cover one year, one city, no single stations.
    """),
    ])

    #Poisson and negative binomial effects
    _effects = pd.DataFrame({
        "Variable": predictor_columns,
        "Poisson (%)": ((np.exp(pois_model.params[predictor_columns]) - 1) * 100).values,
        "Negative binomial (%)": ((np.exp(nb_model.params[predictor_columns]) - 1) * 100).values,
    }).round(1)
    _effects["Gap (points)"] = (
        _effects["Poisson (%)"] - _effects["Negative binomial (%)"]
    ).abs().round(1)

    _big = _effects.loc[_effects["Gap (points)"].idxmax()]
    _flip = _effects[
        np.sign(_effects["Poisson (%)"]) != np.sign(_effects["Negative binomial (%)"])
    ]["Variable"].tolist()
    _flip_text = (
        "the models disagree on the direction of: " + ", ".join(_flip)
        if _flip else "the models agree on the direction of every effect"
    )

    _model_tab = mo.vstack([
        mo.md("## Does the choice of model matter?"),
        mo.md("### Do the effects change?"),
        _effects,
        mo.md(f"""
    Percent change in expected rentals per 1 unit of each variable (per °C, per mm,
    or 0 → 1 for a group). Reference groups: daytime, autumn, normal weekday.
    {_flip_text.capitalize()}. The biggest difference in size is **{_big["Variable"]}**:
    {_big["Poisson (%)"]:.1f}% (Poisson) against {_big["Negative binomial (%)"]:.1f}%
    (negative binomial).
    """),
        mo.md("### How wide is the range of plausible rentals?"),
        d,
        interval_output,
        mo.md("**How good are the 90% ranges? (all hours)**"),
        coverage_df,
        mo.md("### How well does each model fit?"),
        comparison_df,
        mo.md(f"""
    ### Verdict: which model for planning spare bikes?

    The Poisson 90% range is only {_cov.loc["Poisson", _wcol]:.0f} bikes wide on
    average and holds {_cov.loc["Poisson", _ccol]:.0f}% of the real hours. The
    negative binomial range is {_cov.loc["Negative Binomial", _wcol]:.0f} bikes wide
    and holds {_cov.loc["Negative Binomial", _ccol]:.0f}%. **We would use the
    {_best.lower()} model**: its range is the one that holds about 90% of the real
    hours, so the department can trust it when it decides how many spare bikes to
    keep.

    **Limits:** the data count rentals, not demand. If a station is empty, nobody
    can rent, so true demand in busy hours may be higher than the count. The data
    cover one year and city totals only.
    """),
    ])

    tab_content = {
        tab_names[0]: mo.vstack([
            a,
            hourly_demand_chart,
            b,
            mo.md("### How much does each condition change demand?"),
            model_selector,
            interactive_model_chart,
            mo.md(
                "Each bar is the change for an otherwise identical hour, per 1 unit "
                "(per °C, per mm of rain, or 0 → 1 for a group). Reference groups: "
                "**daytime (10-16 h)**, **autumn**, **normal weekday**."
            ),
            mo.accordion({
                "Weather effects (negative binomial)": weather_effect_chart,
                "Season and day type effects (negative binomial)": category_effect_chart,
            }),
        ]),
        tab_names[1]: mo.vstack([
            mo.md("""
    ## When is demand hardest to predict?

    The negative binomial model is used for everything in this tab. A **Pearson
    residual** is the miss of the model (observed minus expected rentals) divided by
    the spread the model itself expects for that hour. Values beyond ±2 are
    surprising misses.
    """),
            metric_selector,
            hour_residual_chart,
            weather_selector,
            weather_residual_chart,
            c,
            e,
            f,
        ]),
        tab_names[2]: _model_tab,
    }
    return summary, tab_content


@app.cell
def _(g, mo, summary, tab_content, tabs):
    mo.vstack([
        g,
        summary,
        tabs,
        tab_content[tabs.value],
    ])


if __name__ == "__main__":
    app.run()
