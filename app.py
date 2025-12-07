import os
from datetime import datetime
import pandas as pd
import requests
import streamlit as st


DATA_FILE = "submission.csv"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCMA6qZD8SIp-pe1eTPJNLB-7uGib-7QEc")
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")


def call_gemini_raw(prompt: str) -> str:
    """Call Gemini and return raw text."""
    if not GEMINI_API_KEY:
        raise ValueError("Please set your Gemini API key in GEMINI_API_KEY or environment variable GEMINI_API_KEY.")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY,
    }
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }
    resp = requests.post(GEMINI_ENDPOINT, headers=headers, json=body, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        raise RuntimeError(f"Unexpected Gemini response format: {data}")
    return text.strip()


def generate_summary_and_actions(rating: int, review: str):
    """
    Ask Gemini to produce a summary + recommended actions in a simple text format,
    then parse it without using JSON.
    """
    prompt = f"""
You are an assistant helping a business owner understand customer feedback.

Given:
- Star rating (1 to 5)
- Customer review text

Do two things:

1. Write a single-sentence summary of the main point of the review.
2. Suggest 2–3 concrete actions the business could take next.

Return your answer in EXACTLY the following text format (no JSON, no markdown):

Summary: <one-sentence summary>
Actions:
- <action 1>
- <action 2>
- <action 3>

If you have fewer than 3 actions, use 2 or 1, but keep the same structure.

Rating: {rating}
Review:
\"\"\"{review}\"\"\"
"""
    try:
        raw = call_gemini_raw(prompt)
    except Exception as e:
        return "Summary unavailable.", "Recommended actions unavailable."
    summary = ""
    actions_list = []

    lines = raw.splitlines()
    in_actions = False
    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("summary:"):
            summary = stripped.split(":", 1)[1].strip()
        elif stripped.lower().startswith("actions:"):
            in_actions = True
        elif in_actions:
            if stripped.startswith("-"):
                action = stripped.lstrip("-•").strip()
                if action:
                    actions_list.append(action)
    if not summary:
        for line in lines:
            if line.strip():
                summary = line.strip()
                break
    if not actions_list:
        actions_list = ["Review feedback with the team.", "Look for patterns in similar reviews."]
    actions_joined = "; ".join(actions_list)
    return summary, actions_joined


def generate_user_reply(rating: int, review: str) -> str:
    """
    Ask Gemini to produce a short, user-facing reply to show on the User Dashboard.
    """
    prompt = f"""
You are a polite customer support assistant for a business.

Given the customer's rating and review, write a short reply:

- If rating is 1–3: apologize briefly and show empathy, promise improvement.
- If rating is 4–5: thank them warmly and mention one positive detail.
- Keep it under 3–4 sentences.
- Sound natural and friendly.

Return only the response text, no JSON or extra formatting.

Rating: {rating}
Review:
\"\"\"{review}\"\"\"
"""
    try:
        reply = call_gemini_raw(prompt)
        return reply
    except Exception:
        return "Thank you for your feedback! We will review it and improve."
    

def init_data_file():
    """Create CSV if it does not exist."""
    if not os.path.exists(DATA_FILE):
        df = pd.DataFrame(columns=[
            "timestamp",
            "rating",
            "review",
            "ai_summary",
            "ai_recommended_actions",
            "ai_user_response",
        ])
        df.to_csv(DATA_FILE, index=False)


def load_data() -> pd.DataFrame:
    init_data_file()
    return pd.read_csv(DATA_FILE)


def save_entry(entry: dict):
    df = load_data()
    df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
    df.to_csv(DATA_FILE, index=False)


def user_dashboard():
    st.title("⭐ User Feedback Dashboard")
    st.write("Please select a star rating and write a short review.")
    rating = st.selectbox("Your rating (1–5 stars)", [1, 2, 3, 4, 5])
    review = st.text_area("Your review")
    if st.button("Submit"):
        if not review.strip():
            st.warning("Please enter a review before submitting.")
            return
        ai_summary, ai_actions = generate_summary_and_actions(rating, review)
        ai_reply = generate_user_reply(rating, review)
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "rating": rating,
            "review": review,
            "ai_summary": ai_summary,
            "ai_recommended_actions": ai_actions,
            "ai_user_response": ai_reply,
        }
        save_entry(entry)
        st.success("Thank you! Here is our response:")
        st.write("---")
        st.write(ai_reply)


def admin_dashboard():
    st.title("📊 Admin Feedback Dashboard")
    pwd = st.text_input("Enter admin password", type="password")
    if pwd != ADMIN_PASSWORD:
        st.info("Enter the correct admin password to view submissions.")
        return
    df = load_data()
    if df.empty:
        st.write("No feedback submitted yet.")
        return
    st.subheader("All Submissions")
    st.dataframe(df)
    st.subheader("Analytics")
    avg_rating = df["rating"].mean()
    st.metric("Average Rating", f"{avg_rating:.2f}")
    st.write("Ratings distribution")
    st.bar_chart(df["rating"].value_counts().sort_index())
    negative = (df["rating"] <= 2).sum()
    neutral = (df["rating"] == 3).sum()
    positive = (df["rating"] >= 4).sum()
    st.write(f"Negative (1–2): {negative} | Neutral (3): {neutral} | Positive (4–5): {positive}")
    st.subheader("Most Recent Feedback")
    st.table(df.tail(5)[["timestamp", "rating", "review", "ai_summary", "ai_recommended_actions"]])


def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["User Dashboard", "Admin Dashboard"])
    if page == "User Dashboard":
        user_dashboard()
    else:
        admin_dashboard()

if __name__ == "__main__":
    main()
