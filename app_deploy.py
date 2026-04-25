import streamlit as st
import pandas as pd
import random
import matplotlib.pyplot as plt
import subprocess
import sys
import json
import os
import datetime

# -------- PAGE (ONLY ONCE) --------
st.set_page_config(page_title="AI Gym Assistant", layout="wide")

# -------- SIDEBAR --------
menu = st.sidebar.selectbox("Select Feature", [
    "🏠 Home",
    "🥗 Diet & BMI",
    "💪 Workout",
    "📊 Progress Tracker",
    "🔥 Motivation",
    "🏋️ Gym Recommender",
    "🤖 AI Chatbot",
    "🧍 Pose Detection"
])

# -------- DATA STORAGE --------
DATA_FILE = "user_data.json"

def load_user_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {"weights": []}

def save_user_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f)

if "data" not in st.session_state:
    st.session_state.data = load_user_data()

# -------- LOAD CSV --------
@st.cache_data
def load_data():
    try:
        nutrition = pd.read_csv("data/nutrition.csv")
        nutrition.columns = nutrition.columns.str.strip()
    except:
        nutrition = None

    try:
        workout = pd.read_csv("data/workout.csv")
        workout.columns = workout.columns.str.strip()
    except:
        workout = None

    try:
        quotes = pd.read_csv("data/quotes.csv")
        quotes.columns = quotes.columns.str.strip()
    except:
        quotes = None

    return nutrition, workout, quotes

nutrition_df, workout_df, quotes_df = load_data()

# -------- HOME --------
if menu == "🏠 Home":

    st.markdown("""
    <div style="text-align:center;">
    <h1>🏋️ AI Gym & Fitness Assistant</h1>
    <p style="color:gray;">Your personal trainer powered by AI</p>
    </div>
    """, unsafe_allow_html=True)

    st.image(
        "https://images.unsplash.com/photo-1558611848-73f7eb4001a1",
        use_container_width=True
    )

    hour = datetime.datetime.now().hour
    greeting = "Good Morning ☀️" if hour < 12 else "Good Afternoon 🌤️" if hour < 18 else "Good Evening 🌙"
    st.success(f"{greeting}! Ready for your workout?")

# -------- BMI --------
elif menu == "🥗 Diet & BMI":

    weight = st.number_input("Weight (kg)")
    height = st.number_input("Height (cm)")

    if st.button("Calculate BMI") and weight > 0 and height > 0:
        bmi = round(weight / ((height / 100) ** 2), 2)

        if bmi < 18.5:
            category = "Underweight"
        elif bmi < 25:
            category = "Normal"
        elif bmi < 30:
            category = "Overweight"
        else:
            category = "Obese"

        st.success(f"BMI: {bmi} ({category})")

        if nutrition_df is not None:
            st.dataframe(nutrition_df.sample(5))

# -------- WORKOUT --------
elif menu == "💪 Workout":

    st.subheader("Exercises")

    if workout_df is not None:
        workout_df.columns = workout_df.columns.str.lower()

        col = [c for c in workout_df.columns if "exercise" in c or "name" in c][0]

        for _, row in workout_df.sample(5).iterrows():
            ex = row[col]
            st.markdown(f"### {ex}")
            st.markdown(f"[▶ Watch](https://www.youtube.com/results?search_query={ex})")

# -------- PROGRESS --------
elif menu == "📊 Progress Tracker":

    weight = st.number_input("Enter weight", min_value=0.0)

    if st.button("Add"):
        st.session_state.data["weights"].append(weight)
        save_user_data(st.session_state.data)

    if st.session_state.data["weights"]:
        fig, ax = plt.subplots()
        ax.plot(st.session_state.data["weights"])
        st.pyplot(fig)

# -------- MOTIVATION --------
elif menu == "🔥 Motivation":

    if quotes_df is not None:
        st.success(random.choice(quotes_df["quote"].dropna()))

# -------- GYM --------
elif menu == "🏋️ Gym Recommender":

    city = st.text_input("Enter city")

    gyms = {
        "mangalore": ["Ocean Gym", "Fitness Arena"],
        "bangalore": ["Cult Fit", "Gold Gym"]
    }

    if city.lower() in gyms:
        for g in gyms[city.lower()]:
            st.write(g)

# -------- SIMPLE CHATBOT --------
elif menu == "🤖 AI Chatbot":

    query = st.text_input("Ask something")

    if query:
        if "weight" in query:
            st.success("Eat healthy and exercise daily.")
        elif "muscle" in query:
            st.success("Do strength training + protein diet.")
        else:
            st.info("Stay consistent and active.")

# -------- POSE --------
elif menu == "🧍 Pose Detection":

    st.warning("Pose detection works only locally")

    if st.button("Start Camera"):
        subprocess.Popen([sys.executable, "modules/pose_detection.py"])