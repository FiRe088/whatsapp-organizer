import os
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict
from groq import Groq

# 1. Setup Groq Client
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
CSV_FILE = "orders.csv"

# 2. Universal Data Shape (additionalProperties: false required for Groq strict mode)
class CustomerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_name: str
    request_type: str
    service_or_item: str
    requested_datetime: str
    is_slot_available: bool
    conflict_note: str
    proposed_datetime: str
    location_or_mode: str
    estimated_amount_inr: int
    payment_status: str
    special_notes: str
    missing_info: list[str]
    suggested_whatsapp_reply: str

# 3. Swappable Business Profiles
PROFILES = {
    "AC & Appliance Repair": """Business: Sharma Cooling Services
Hours: 9 AM - 8 PM (Closed Mon) | Each job takes ~1 hour.
Prices: General Service ₹599 | Split AC Gas Refill ₹1,800 | Inspection ₹299
Rules: Always ask for flat number and landmark before confirming.
UPI: sharmacooling@okaxis""",

    "Home Baker": """Business: Sweet Crumb Home Bakery
Hours: 10 AM - 7 PM | Max 1 custom cake pickup per 1-hour slot.
Prices: 1kg Chocolate Truffle ₹1,200 | 1kg Belgian Choc ₹1,400 | Eggless +₹100
Rules: 24-hour notice required. 50% advance via UPI to confirm.
UPI: sweetcrumb@okicici""",

    "Salon & Beauty": """Business: Glow Studio Salon
Hours: 10 AM - 9 PM | Each appointment takes ~1 hour.
Prices: Haircut ₹400 | Hair Spa ₹1,200 | Bridal Makeup ₹8,000
Rules: Confirm exact time slot. No advance needed for regular haircuts.
UPI: glowstudio@okhdfcbank"""
}

def get_booked_slots(shop_name: str) -> str:
    """Reads existing confirmed bookings for the selected business."""
    if not os.path.exists(CSV_FILE):
        return "No bookings yet. All working hours are open."
    df = pd.read_csv(CSV_FILE)
    shop_df = df[df["Business"] == shop_name]
    if shop_df.empty:
        return "No bookings yet. All working hours are open."
    lines = [
        f"- {row['Date/Time']} | {row['Service/Item']} ({row['Customer']})"
        for _, row in shop_df.iterrows()
    ]
    return "\n".join(lines)

# --- STREAMLIT UI ---
st.set_page_config(page_title="Local Business WhatsApp Organizer", layout="wide")
st.title("📱 Local Business WhatsApp Organizer (V1.5 - Groq)")

with st.sidebar:
    st.header("🏪 Business Profile")
    selected_shop = st.selectbox("Choose a sample business:", list(PROFILES.keys()))
    business_profile = st.text_area(
        "Edit prices, hours, or rules:",
        value=PROFILES[selected_shop],
        height=200
    )

st.subheader("1. Drop a Messy WhatsApp Message or Voice Note")
col1, col2 = st.columns(2)
with col1:
    raw_text = st.text_area(
        "Paste Hinglish / English WhatsApp text:",
        placeholder="e.g., Bhaiya kal subah 11 baje split AC service karwana hai, Narhe."
    )
with col2:
    audio_file = st.file_uploader(
        "Or upload a WhatsApp voice note:",
        type=["ogg", "mp3", "wav", "m4a"]
    )

# Step 1: Transcribe Audio (if any) + Extract & Check Schedule
if st.button("✨ Extract & Check Schedule", type="primary"):
    if not raw_text and not audio_file:
        st.warning("Please paste a message or upload a voice note first.")
    else:
        with st.spinner("Reading message and checking schedule..."):
            try:
                combined_message = raw_text.strip()

                # Transcribe WhatsApp voice note with Whisper Large v3
                if audio_file:
                    transcript = client.audio.transcriptions.create(
                        file=(audio_file.name, audio_file.getvalue()),
                        model="whisper-large-v3",
                        response_format="text",
                        temperature=0.0,
                    )
                    st.info(f"🎙️ **Voice Note Transcript:** {transcript}")
                    combined_message = f"{combined_message}\n[Voice Note]: {transcript}".strip()

                booked_slots = get_booked_slots(selected_shop)
                system_prompt = f"""You are an assistant for this local Indian business:
{business_profile}

CURRENTLY BOOKED SLOTS:
{booked_slots}

Extract the customer's request into the exact JSON schema:
1. Understand English, Hindi, Marathi, and Hinglish naturally.
2. Check if requested_datetime clashes with CURRENTLY BOOKED SLOTS or falls outside working hours.
3. If it CLASHES:
   - Set is_slot_available to false.
   - Explain the clash briefly in conflict_note.
   - Pick the next realistic open slot in proposed_datetime (e.g., 1–2 hours later).
   - In suggested_whatsapp_reply, politely tell the customer their requested time is booked and offer proposed_datetime instead.
4. If it is FREE:
   - Set is_slot_available to true, conflict_note to "", and proposed_datetime to the requested time.
   - Write a polite confirmation in suggested_whatsapp_reply, asking for any missing_info."""

                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Customer Message:\n{combined_message}"},
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "customer_request",
                            "strict": True,
                            "schema": CustomerRequest.model_json_schema(),
                        },
                    },
                )
                st.session_state["draft"] = json.loads(response.choices[0].message.content)

            except Exception as e:
                if "429" in str(e):
                    st.error("⏳ Rate limit hit. Wait 30 seconds and try again.")
                else:
                    st.error(f"Groq API Error: {e}")

# Step 2: Human-in-the-Loop (HITL) Review & Reschedule
if "draft" in st.session_state:
    st.divider()
    st.subheader("2. Review & Approve (Human-in-the-Loop)")
    draft = st.session_state["draft"]

    if not draft["is_slot_available"]:
        st.error(f"🚨 Slot Busy: {draft['conflict_note']} — Proposed new slot: **{draft['proposed_datetime']}**")
    else:
        st.success(f"✅ Slot looks open: **{draft['proposed_datetime']}**")

    if draft["missing_info"]:
        st.warning("⚠️ Missing Info: " + ", ".join(draft["missing_info"]))

    with st.form("approve_form"):
        c1, c2, c3 = st.columns(3)
        name = c1.text_input("Customer Name", draft["customer_name"])
        req_type = c2.text_input("Type", draft["request_type"])
        amount = c3.number_input("Est. Amount (₹)", value=int(draft["estimated_amount_inr"]))

        service = st.text_input("Service / Item", draft["service_or_item"])
        c4, c5 = st.columns(2)
        dt = c4.text_input("Scheduled Date & Time (Edit to reschedule)", draft["proposed_datetime"])
        loc = c5.text_input("Location / Mode", draft["location_or_mode"])
        notes = st.text_input("Special Notes", draft["special_notes"])

        st.text_area("💬 Suggested WhatsApp Reply (Copy & Send)", draft["suggested_whatsapp_reply"], height=110)

        status_choice = st.selectbox(
            "Booking Status",
            ["Confirmed", "Awaiting Customer Reschedule"] if not draft["is_slot_available"] else ["Confirmed", "Pending Advance"]
        )

        if st.form_submit_button("✅ Save to Order Board"):
            new_row = pd.DataFrame([{
                "Business": selected_shop,
                "Customer": name,
                "Type": req_type,
                "Service/Item": service,
                "Date/Time": dt,
                "Location": loc,
                "Amount (₹)": amount,
                "Notes": notes,
                "Status": status_choice
            }])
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
