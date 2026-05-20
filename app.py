import streamlit as st
import pandas as pd
import random
import matplotlib.pyplot as plt
import subprocess
import sys
import json
import os

# RAG + LLM
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline

# -------- PAGE --------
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

# =========================
# ✅ ADDED (DATA STORAGE)
# =========================
DATA_FILE = "user_data.json"

def load_user_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {"weights": [], "chats": []}

def save_user_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f)

# ✅ ADDED SESSION INIT
if "data" not in st.session_state:
    st.session_state.data = load_user_data()

# -------- LOAD DATA --------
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

# -------- SESSION --------
if "weights" not in st.session_state:
    st.session_state.weights = []

# -------- HOME --------
import streamlit as st
import datetime

# 🔥 Page config (MUST be at top of file)
st.set_page_config(layout="wide")

# 🔥 Remove extra top spacing
st.markdown("""
<style>
.block-container {
    padding-top: 1rem;
    padding-bottom: 0rem;
}
</style>
""", unsafe_allow_html=True)


# ================= HOME PAGE =================
if menu == "🏠 Home":
    import streamlit as st
    import datetime

    # 🔥 FIX: remove top spacing (prevents heading cut)
    st.markdown("""
    <style>
    .block-container {
        padding-top: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

    # 🔥 CLEAN HEADER (fixed properly)
    st.markdown("""
    <div style="text-align:center; margin-top:10px;">
    <h1 style="margin-bottom:5px; font-size:55px;">
    🏋️ AI Gym & Fitness Assistant
    </h1>

    <p style="color:gray; font-size:15px; margin-top:0;">
    Your personal trainer, dietician & motivator powered by AI!
    </p>
    </div>        
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)


    # ✅ ADDED: Animated heading (same as yours, just spacing fixed)
    st.markdown("""
    <h2 style="animation: fadeIn 2s ease-in-out; text-align:center; margin-top:5px;">
    💪 Transform Your Body, Transform Your Life
    </h2>

    <style>
    @keyframes fadeIn {
        from {opacity: 0;}
        to {opacity: 1;}
    }
    </style>
    """, unsafe_allow_html=True)

    # ✅ EXISTING IMAGE (unchanged)
    st.image(
        "https://images.unsplash.com/photo-1558611848-73f7eb4001a1",
        caption="Train Hard 💪 Stay Strong",
        use_container_width=True
    )

    # ✅ ADDED: Smart greeting (unchanged)
    hour = datetime.datetime.now().hour

    if hour < 12:
        greeting = "Good Morning ☀️"
    elif hour < 18:
        greeting = "Good Afternoon 🌤️"
    else:
        greeting = "Good Evening 🌙"

    st.success(f"{greeting}! Ready for your workout today?")
# -------- BMI + DIET --------
elif menu == "🥗 Diet & BMI":
    
    st.write("")
    st.subheader("🥗 BMI & Diet Recommendation")

    weight = st.number_input("Enter Weight (kg)", min_value=1.0, step=1.0)
    height = st.number_input("Enter Height (cm)", min_value=1.0, step=1.0)

    if st.button("Calculate BMI"):

        bmi = round(weight / ((height / 100) ** 2), 2)

        # BMI Category
        if bmi < 18.5:
            category = "Underweight"
            diet_msg = "High calorie + protein rich diet recommended."
        elif bmi < 25:
            category = "Normal"
            diet_msg = "Balanced healthy diet recommended."
        elif bmi < 30:
            category = "Overweight"
            diet_msg = "Low calorie + high protein diet recommended."
        else:
            category = "Obese"
            diet_msg = "Strict fat-loss and healthy diet recommended."

        # Display Results
        st.success(f"✅ Your BMI is: {bmi}")
        st.info(f"📌 Category: {category}")
        st.warning(f"🥗 Diet Suggestion: {diet_msg}")

        # Food Recommendation
        if nutrition_df is not None:

            nutrition_df["Calories"] = pd.to_numeric(
                nutrition_df["Calories"], errors="coerce"
            )

            nutrition_df["Protein"] = pd.to_numeric(
                nutrition_df["Protein"], errors="coerce"
            )

            # Food Filtering
            recommended_foods = nutrition_df[
                (nutrition_df["Calories"] < 400) &
                (nutrition_df["Protein"] > 5)
            ]

            st.subheader("🍎 Recommended Foods")

            if len(recommended_foods) > 0:
                st.dataframe(
                    recommended_foods.sample(min(5, len(recommended_foods))),
                    use_container_width=True
                )
            else:
                st.error("No suitable food recommendations found.")

# -------- WORKOUT --------
elif menu == "💪 Workout":

    st.write("")
    st.subheader("💪 Recommended Exercises")

    if workout_df is None or workout_df.empty:
        st.error("No workout data found")

    else:
        # 🔥 clean column names
        workout_df.columns = workout_df.columns.str.strip().str.lower()


        # ✅ find correct column
        col_name = None

        for col in workout_df.columns:
            if "exercise" in col or "workout" in col or "name" in col:
                col_name = col
                break

        if col_name is None:
            st.error("❌ No valid exercise column found in dataset")

        else:
            sample_df = workout_df.sample(min(5, len(workout_df)))

            for _, row in sample_df.iterrows():

                ex = str(row[col_name]).strip()

                if ex.lower() in ["", "nan", "none"]:
                    continue

                yt = f"https://www.youtube.com/results?search_query={ex.replace(' ','+')}"

                st.markdown(f"### 🏋️ {ex}")
                st.markdown(f"[▶ Watch Video]({yt})")
                st.divider()
# -------- PROGRESS --------
elif menu == "📊 Progress Tracker":

    import matplotlib.pyplot as plt
    import streamlit as st

    # ✅ Initialize session state
    if "weights" not in st.session_state:
        st.session_state.weights = []
    st.write("")
    st.subheader("📊 Weight Progress Tracker")

    weight = st.number_input("Enter current weight (kg)", min_value=0.0)

    # ✅ Add weight
    if st.button("Add Weight"):
        if weight > 0:
            st.session_state.weights.append(weight)
            st.success("Weight added successfully!")

            weights = st.session_state.data["weights"]

    # ✅ Show graph
    if st.session_state.weights:
        days = list(range(1, len(st.session_state.weights) + 1))

        fig, ax = plt.subplots()
        ax.plot(days, st.session_state.weights, marker='o')

        ax.set_title("Weight Progress")
        ax.set_xlabel("Days")
        ax.set_ylabel("Weight (kg)")

        st.pyplot(fig)
    else:
        st.info("No data yet. Add weight to see progress.")

# -------- MOTIVATION --------
elif menu == "🔥 Motivation":

    if quotes_df is not None:
        st.write("")
        st.subheader("🔥 Stay Motivated")
        st.success(random.choice(quotes_df["quote"].dropna().tolist()))

# -------- GYM RECOMMENDER --------

elif menu == "🏋️ Gym Recommender":

    import streamlit as st

    st.write("")
    st.subheader("🏋️ Gym Recommender")

    # Input box
    city = st.text_input("Enter your city", placeholder="e.g., Mangalore")

    # Data
    gyms_data = {
        "bangalore": ["Gold Gym", "Cult Fit", "Anytime Fitness"],
        "mangalore": ["Ocean Gym", "Fitness Arena", "Power House"],
        "delhi": ["Fit Club", "Muscle Factory", "Gold Gym Delhi"]
    }

    if city:
        city_lower = city.strip().lower()

        if city_lower in gyms_data:
            st.success(f"Top gyms in {city.title()} 💪")

            for i, gym in enumerate(gyms_data[city_lower], 1):
                st.markdown(f"**{i}. {gym}**")

        else:
            st.warning("⚠️ No data available for this city yet.")

# -------- 🤖 AI CHATBOT ---------
elif menu == "🤖 AI Chatbot":

    import streamlit as st
    import time
    import difflib
    import ollama
    import re

    st.write("")
    st.subheader("🤖 AI Fitness Chatbot")

    # =========================
    # SESSION STORAGE
    # =========================
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # DISPLAY OLD MESSAGES
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # =========================
    # USER INPUT
    # =========================
    query = st.chat_input("Ask your fitness question...")

    if not query:
        st.stop()

    query = query.strip()

    # =========================
    # LOAD RAG
    # =========================
    @st.cache_resource
    def load_rag():

        from langchain_community.document_loaders import PyPDFLoader
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma

        docs = []

        pdf_files = [
            "docs/Diet.pdf",
            "docs/Motivation_QA.pdf",
            "docs/Workout_Guide.pdf"
        ]

        # LOAD PDFs
        for pdf in pdf_files:
            loader = PyPDFLoader(pdf)
            docs.extend(loader.load())

        # EMBEDDING MODEL
        embedding = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        # VECTOR DATABASE
        db = Chroma.from_documents(
            docs,
            embedding,
            persist_directory="db"
        )

        return db.as_retriever(search_kwargs={"k": 5})

    retriever = load_rag()

    # =========================
    # USER MESSAGE
    # =========================
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    # =========================
    # THINKING UI
    # =========================
    thinking = st.empty()

    for i in range(3):
        thinking.markdown(f"🤖 Thinking{'.' * (i+1)}")
        time.sleep(0.3)

    answer = None

    # =========================
    # 🔍 PDF MATCH
    # =========================
    try:

        docs = retriever.invoke(query)

        context = "\n".join([
            doc.page_content for doc in docs
        ])

        lines = [
            line.strip()
            for line in context.split("\n")
            if line.strip()
        ]

        best_score = 0
        best_answer = None

        for i in range(len(lines)):

            if lines[i].lower().startswith("q:"):

                question = lines[i].replace(
                    "Q:",
                    ""
                ).strip().lower()

                score = difflib.SequenceMatcher(
                    None,
                    query.lower(),
                    question
                ).ratio()

                if score > best_score and i + 1 < len(lines):

                    next_line = lines[i + 1]

                    if next_line.lower().startswith("a:"):

                        best_score = score

                        best_answer = next_line.replace(
                            "A:",
                            ""
                        ).strip()

        if best_score > 0.55 and best_answer:
            answer = best_answer

    except:
        answer = None

    # =========================
    # OLLAMA FALLBACK
    # =========================
    if not answer:

        try:

            response = ollama.chat(
                model="tinyllama",
                messages=[
                    {
                        "role": "system",
                        "content": """
You are a fitness assistant.

Give short natural answers.
Do not use bullet points.
Do not use numbering.
Answer like a real chatbot.
"""
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ],
                options={
                    "temperature": 0.2,
                    "num_predict": 100
                }
            )

            answer = response["message"]["content"].strip()

        except:

            answer = (
                "Stay consistent with your fitness journey "
                "and focus on healthy habits daily."
            )

    thinking.empty()

    # =========================
    # DISPLAY ANSWER
    # =========================
    with st.chat_message("assistant"):

        placeholder = st.empty()

        full_text = ""

        for word in answer.split():

            full_text += word + " "

            placeholder.markdown(full_text)

            time.sleep(0.02)

    # SAVE RESPONSE
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

# -------- 🧍 POSE DETECTION --------
elif "Pose Detection" in menu:
    
    st.write("")
    st.subheader("🧍‍♂️ Squat Detection & Rep Counter")
    st.info("Click Start → Camera opens → Press ESC to stop")

    if st.button("Start Camera"):
        subprocess.Popen([sys.executable, "modules/pose_detection.py"])
        st.success("Camera started successfully ✅")