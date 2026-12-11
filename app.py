import os
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types

# 1. Setup API Client
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
CSV_FILE = "orders.csv"

# 2. Universal Data Shape (Works for ANY local business)
class CustomerRequest(BaseModel):
    customer_name: str
    request_type: str        # e.g., Appointment, Order, Repair, Inquiry
    service_or_item: str
    scheduled_datetime: str
    location_or_mode: str    # e.g., Home visit, In-shop, Pickup
    estimated_amount_inr: int
    payment_status: str
    special_notes: str
    missing_info: list[str]
    suggested_whatsapp_reply: str

# 3. Swappable Business Profiles (Add any local shop here!)
PROFILES = {
    "AC & Appliance Repair": """Business: Sharma Cooling Services
Hours: 9 AM - 8 PM (Closed Mon)
Prices: General Service ₹599 | Split AC Gas Refill ₹1,800 | Inspection ₹299
Rules: Always ask for flat number and landmark before confirming.
UPI: sharmacooling@okaxis""",

    "Home Baker": """Business: Sweet Crumb Home Bakery
Hours: 10 AM - 7 PM
Prices: 1kg Chocolate Truffle ₹1,200 | 1kg Belgian Choc ₹1,400 | Eggless +₹100
Rules: 24-hour notice required. 50% advance via UPI to confirm.
UPI: sweetcrumb@okicici""",

    "Salon & Beauty": """Business: Glow Studio Salon
Hours: 10 AM - 9 PM
Prices: Haircut ₹400 | Hair Spa ₹1,200 | Bridal Makeup ₹8,000
Rules: Confirm exact time slot. No advance needed for regular haircuts.
UPI: glowstudio@okhdfcbank"""
}

# --- STREAMLIT UI ---
st.set_page_config(page_title="Local Business WhatsApp Organizer", layout="wide")
st.title("📱 Local Business WhatsApp Organizer (V1)")

# Sidebar: Swap or customize the Business Profile on the fly
with st.sidebar:
    st.header("🏪 Business Profile")
    selected_shop = st.selectbox("Choose a sample business:", list(PROFILES.keys()))
    business_profile = st.text_area(
        "Edit prices, hours, or rules:",
        value=PROFILES[selected_shop],
        height=200
    )

# Main Area: Paste WhatsApp text OR upload a voice note
st.subheader("1. Drop a Messy WhatsApp Message or Voice Note")
col1, col2 = st.columns(2)
with col1:
    raw_text = st.text_area(
        "Paste Hinglish / English WhatsApp text:",
        placeholder="e.g., Bhaiya kal subah 11 baje split AC service karwana hai, Kothrud. Gas bhi check karna."
    )
with col2:
    audio_file = st.file_uploader(
        "Or upload a WhatsApp voice note:",
        type=["ogg", "mp3", "wav", "m4a"]
    )

# Step 1: Extract Structured Data with Gemini
if st.button("✨ Extract Order / Lead", type="primary"):
    if not raw_text and not audio_file:
        st.warning("Please paste a message or upload a voice note first.")
    else:
        with st.spinner("Reading message..."):
            prompt = f"""
You are an assistant for this local Indian business:
{business_profile}

Extract the customer's request into the exact JSON schema.
- Understand English, Hindi, and Hinglish naturally.
- Use the price list above to estimate the amount in INR (use 0 if unknown).
- List any missing details (like address, time, or advance) in missing_info.
- Write a short, polite WhatsApp reply in suggested_whatsapp_reply confirming details,
  asking for any missing_info, and sharing the UPI ID if an advance is required.
"""
            # Build input: text, audio bytes, or both
            contents = [prompt]
            if raw_text:
                contents.append(f"Customer Message:\n{raw_text}")
            if audio_file:
                contents.append(
                    types.Part.from_bytes(
                        data=audio_file.getvalue(),
                        mime_type=audio_file.type or "audio/ogg"
                    )
                )

            response = client.models.generate_content(
                model="gemini-4-hydrogen",
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=CustomerRequest,
                ),
            )
            # Save extracted data in session state so the owner can review/edit it
            st.session_state["draft"] = json.loads(response.text)

# Step 2: Human-in-the-Loop (HITL) Review & Save
if "draft" in st.session_state:
    st.divider()
    st.subheader("2. Review & Approve (Human-in-the-Loop)")
    draft = st.session_state["draft"]

    if draft["missing_info"]:
        st.warning("⚠️ Missing Info: " + ", ".join(draft["missing_info"]))

    with st.form("approve_form"):
        c1, c2, c3 = st.columns(3)
        name = c1.text_input("Customer Name", draft["customer_name"])
        req_type = c2.text_input("Type", draft["request_type"])
        amount = c3.number_input("Est. Amount (₹)", value=int(draft["estimated_amount_inr"]))

        service = st.text_input("Service / Item", draft["service_or_item"])
        c4, c5 = st.columns(2)
        dt = c4.text_input("Date & Time", draft["scheduled_datetime"])
        loc = c5.text_input("Location / Mode", draft["location_or_mode"])
        notes = st.text_input("Special Notes", draft["special_notes"])

        # Editable WhatsApp reply ready to copy-paste
        st.text_area("💬 Suggested WhatsApp Reply (Copy & Send)", draft["suggested_whatsapp_reply"], height=100)

        if st.form_submit_button("✅ Confirm & Save to Order Board"):
            new_row = pd.DataFrame([{
                "Business": selected_shop,
                "Customer": name,
                "Type": req_type,
                "Service/Item": service,
                "Date/Time": dt,
                "Location": loc,
                "Amount (₹)": amount,
                "Notes": notes,
                "Status": "Confirmed"
            }])
            # Append to orders.csv (creates the file automatically on first save)
            if os.path.exists(CSV_FILE):
                df = pd.concat([pd.read_csv(CSV_FILE), new_row], ignore_index=True)
            else:
                df = new_row
            df.to_csv(CSV_FILE, index=False)
            st.success("Saved to Order Board!")
            del st.session_state["draft"]
            st.rerun()

# Step 3: Live Order & Lead Board
st.divider()
st.subheader("3. 📋 Live Order & Lead Board")
if os.path.exists(CSV_FILE):
    st.dataframe(pd.read_csv(CSV_FILE), use_container_width=True)
else:
    st.info("No saved orders yet. Extract and confirm your first message above!")
