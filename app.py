from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="BR28 consumption")
st.title("Electricity consumption prediction")
st.caption("Bareilly / BR28 / Simple linear regression")

file = Path(__file__).with_name("Bareilly-1H.csv")
df = pd.read_csv(file, usecols=["Timestamp", "BR28"], parse_dates=["Timestamp"])
data = df.set_index("Timestamp").sort_index().asfreq("h")
data["Yesterday"] = data["BR28"].shift(24)
data = data.dropna()

split = int(len(data) * 0.8)
train = data.iloc[:split]
test = data.iloc[split:]
model = LinearRegression()
model.fit(train[["Yesterday"]], train["BR28"])

st.write("Enter yesterday's reading to estimate consumption at the same hour today.")
with st.form("prediction"):
    reading = st.number_input("Yesterday's BR28 reading", min_value=0.0,
                              value=float(data["BR28"].iloc[-1]), step=0.001, format="%.3f")
    submitted = st.form_submit_button("Predict consumption", type="primary")

if submitted:
    prediction = model.predict(pd.DataFrame({"Yesterday": [reading]}))[0]
    st.metric("Predicted consumption", f"{prediction:.4f}")
    if not train["Yesterday"].min() <= reading <= train["Yesterday"].max():
        st.warning("This reading is outside the range used to train the model.")

score = model.score(test[["Yesterday"]], test["BR28"])
st.caption(f"Test R² = {score:.4f}. The model explains little of the variation, so treat the estimate as approximate. Units are unspecified in the CSV.")

line, comparison = st.tabs(["Regression line", "Actual vs predicted"])
with line:
    x = train[["Yesterday"]].sort_values("Yesterday")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(train["Yesterday"], train["BR28"], alpha=0.15, s=10)
    ax.plot(x["Yesterday"], model.predict(x), color="tomato", label="Regression line")
    if submitted:
        ax.scatter(reading, prediction, color="black", s=65, label="Your estimate", zorder=3)
    ax.set(xlabel="Yesterday at the same hour", ylabel="Today's consumption")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

with comparison:
    week = test.tail(168)
    st.caption("Last seven days of the test data")
    chart = pd.DataFrame({"Actual": week["BR28"], "Predicted": model.predict(week[["Yesterday"]])})
    st.line_chart(chart, y_label="Consumption")
