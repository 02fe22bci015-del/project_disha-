import os
import re
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LOAN_SOP_CONFIG = {
    "sop_version": "1.0",
    "bank_name": "BankFlow Bank",
    "domain": "Loans Priority",
    "global_rules": [
        "loan_queries_priority",
        "no_sensitive_credentials",
        "no_reverification_without_reason",
        "no_approval_or_rejection_statements",
        "backend_decides_human_approves",
    ],
    "forbidden_data": [
        "otp",
        "pin",
        "cvv",
        "password",
        "net_banking_credentials",
        "debit_card_number",
        "credit_card_number",
        "exact_cibil_score",
        "bank_balance",
    ],
    "allowed_loan_types": [
        "personal_loan",
        "home_loan",
        "education_loan",
        "vehicle_loan",
    ],
}

LOAN_INTEREST_INFO = {
    "personal_loan": {"interest_range": "10.5% - 18% p.a.", "tenure_range": "12 - 60 months"},
    "home_loan": {"interest_range": "8.4% - 10.5% p.a.", "tenure_range": "Up to 30 years"},
    "education_loan": {"interest_range": "8.0% - 12% p.a.", "tenure_range": "Up to 15 years"},
    "vehicle_loan": {"interest_range": "8.75% - 13.50% p.a.", "tenure_range": "12 - 84 months"},
}

LOAN_CATALOG = {
    "personal_loan": {
        "display_name": "Personal Loan",
        "interest_rate_range": "10.50% - 18.00% p.a.",
        "tenure_range": "12 - 60 months",
        "loan_amount_range": "INR 50,000 - INR 25,00,000",
        "processing_fee_note": "Up to 2% of loan amount",
        "prepayment_policy": "Allowed as per bank terms",
        "disclaimer": "Final rates subject to credit assessment",
    },
    "home_loan": {
        "display_name": "Home Loan",
        "interest_rate_range": "8.40% - 10.50% p.a.",
        "tenure_range": "Up to 30 years",
        "loan_amount_range": "As per property value",
        "processing_fee_note": "Nominal charges applicable",
        "prepayment_policy": "No prepayment penalty for floating rate loans",
        "disclaimer": "Subject to legal and technical verification",
    },
    "education_loan": {
        "display_name": "Education Loan",
        "interest_rate_range": "8.00% - 12.00% p.a.",
        "tenure_range": "Up to 15 years",
        "moratorium": "Course duration + 6 to 12 months",
        "processing_fee_note": "Minimal or nil for select institutions",
        "disclaimer": "Depends on institute and collateral",
    },
    "vehicle_loan": {
        "display_name": "Vehicle Loan",
        "interest_rate_range": "8.75% - 13.50% p.a.",
        "tenure_range": "12 - 84 months",
        "loan_amount_range": "Up to 90% of vehicle value",
        "disclaimer": "Conditions apply",
    },
}

NON_LOAN_SERVICE_TOPICS = [
    "phone number update",
    "credit card blocked",
    "debit card blocked",
    "card transaction dispute",
    "branch locator",
    "IFSC query",
]

SOP_SEQUENCE = [
    "Greeting",
    "Loan Type Identification",
    "Loan Information",
    "Eligibility Pre-Screening",
    "Documents Required",
    "Loan Forwarding",
    "Professional Closure",
]


def calculate_sop_score(text):
    t = (text or "").lower()
    met = []
    mapping = {
        "Greeting": ["namaste", "senior relationship manager", "loan requirement", "assist you today"],
        "Loan Type Identification": ["which type of loan", "interested in", "personal loan", "home loan", "education loan", "vehicle loan"],
        "Loan Information": ["interest", "tenure", "emi", "range", "repayment"],
        "Eligibility Pre-Screening": ["age", "salaried", "self-employed", "existing emis", "eligibility"],
        "Documents Required": ["identity proof", "address proof", "income documents", "documents required"],
        "Loan Forwarding": ["forward your request", "loan processing team", "subject to policy", "document verification"],
        "Professional Closure": ["thank you for contacting", "get in touch", "great day", "shortly"],
    }
    for sop_item, keywords in mapping.items():
        if any(k in t for k in keywords):
            met.append(sop_item)
    return met


def get_next_sop_step(history):
    completed = set()
    for entry in history:
        completed.update(calculate_sop_score(entry.get("text", "")))
    for step in SOP_SEQUENCE:
        if step not in completed:
            return step
    return SOP_SEQUENCE[-1]


def _is_id_or_mobile(text):
    return bool(_extract_id_or_mobile(text))


def _extract_id_or_mobile(text):
    t = (text or "").strip()
    m = re.search(r"\b(\d{6}|\d{10})\b", t)
    return m.group(1) if m else ""


def _last_verified_id(history):
    for entry in reversed(history):
        if entry.get("role") != "customer":
            continue
        value = _extract_id_or_mobile(entry.get("text", ""))
        if value:
            return value
    return ""


def _first_issue_after_verification(history, verified_idx):
    if verified_idx < 0:
        return ""
    for i in range(verified_idx + 1, len(history)):
        entry = history[i]
        if entry.get("role") != "customer":
            continue
        txt = (entry.get("text") or "").strip()
        if txt and not _is_id_or_mobile(txt):
            return txt
    return ""


def _has_issue_details(text):
    t = (text or "").lower()
    detail_markers = [
        "since",
        "when",
        "where",
        "yesterday",
        "today",
        "atm",
        "branch",
        "online",
        "upi",
        "time",
        "date",
        "impact",
        "frequency",
    ]
    return any(k in t for k in detail_markers)


def _find_issue_details(history, issue_text):
    issue_norm = (issue_text or "").strip().lower()
    seen_issue = False
    for entry in history:
        if entry.get("role") != "customer":
            continue
        txt = (entry.get("text") or "").strip()
        txt_norm = txt.lower()
        if not seen_issue and txt_norm == issue_norm:
            seen_issue = True
            continue
        if seen_issue and _has_issue_details(txt):
            return txt
    return ""


def _detect_stage(history):
    transcript = _build_transcript(history, limit=20).lower()
    customer_turns = [h for h in history if h.get("role") == "customer"]
    loan_type = _detect_loan_type_in_history(history)
    if len(customer_turns) <= 1:
        return "Greeting"
    if not loan_type:
        return "Loan Type Identification"
    if not any(k in transcript for k in ["interest", "tenure", "emi"]):
        return "Loan Information"
    if not any(k in transcript for k in ["age", "salaried", "self-employed", "existing emi"]):
        return "Eligibility Pre-Screening"
    if not any(k in transcript for k in ["identity proof", "address proof", "income documents", "documents required"]):
        return "Documents Required"
    if not any(k in transcript for k in ["forward your request", "loan processing team", "subject to policy"]):
        return "Loan Forwarding"
    return "Professional Closure"


def _detect_emotion(text):
    t = (text or "").lower()
    if any(k in t for k in ["worst", "bad", "angry", "failed"]):
        return "Angry"
    if any(k in t for k in ["thanks", "great", "happy"]):
        return "Happy"
    return "Neutral"


def _contains_sensitive_data(text):
    t = (text or "").lower()
    patterns = [
        r"\botp\b",
        r"\bpin\b",
        r"\bcvv\b",
        r"\bpassword\b",
        r"\bnet banking\b",
        r"\bcibil\b",
        r"\bcard number\b",
        r"\bdebit card\b.*\b\d{12,19}\b",
        r"\bcredit card\b.*\b\d{12,19}\b",
    ]
    return any(re.search(p, t) for p in patterns)


def _is_loan_query(text):
    t = (text or "").lower()
    loan_terms = [
        "loan", "personal loan", "home loan", "education loan", "vehicle loan",
        "emi", "tenure", "interest", "eligibility", "documents", "processing fee",
    ]
    return any(k in t for k in loan_terms)


def _is_non_loan_service(text):
    t = (text or "").lower()
    return any(topic in t for topic in NON_LOAN_SERVICE_TOPICS)


def _is_urgent_message(text):
    t = (text or "").lower()
    markers = ["urgent", "asap", "immediately", "priority", "jaldi", "turant", "emergency", "ergent"]
    return any(k in t for k in markers)


def _is_affirmative_or_hurry(text):
    t = (text or "").strip().lower()
    markers = {
        "yes", "y", "ok", "okay", "sure", "proceed", "continue", "go ahead",
        "yes faster", "faster", "fast", "jaldi", "quick", "asap",
    }
    return t in markers


def _last_actionable_customer_query(history):
    for entry in reversed(history):
        if entry.get("role") != "customer":
            continue
        txt = (entry.get("text") or "").strip()
        if not txt:
            continue
        if _extract_id_or_mobile(txt):
            continue
        if _is_affirmative_or_hurry(txt):
            continue
        if _is_defer_message(txt):
            continue
        return txt
    return ""


def _is_defer_message(text):
    t = (text or "").strip().lower()
    markers = [
        "can't tell now",
        "cannot tell now",
        "not now",
        "later",
        "don't have now",
        "do not have now",
        "will share later",
        "abhi nahi",
        "baad me",
        "later i will share",
    ]
    return any(k in t for k in markers)


def _is_abusive_message(text):
    t = (text or "").lower()
    abusive_terms = [
        "get lost", "shut up", "idiot", "stupid", "useless", "worst service",
        "f***", "fuck", "bastard", "chutiya", "madarchod", "bc", "mc",
    ]
    return any(k in t for k in abusive_terms)


def _detect_loan_type(text):
    t = (text or "").lower()
    if re.search(r"\bpersonal(\s+loan\w*)?\b", t):
        return "personal_loan"
    if re.search(r"\bhome(\s+loan\w*)?\b", t):
        return "home_loan"
    if re.search(r"\beducation(\s+loan\w*)?\b", t):
        return "education_loan"
    if re.search(r"\bvehicle(\s+loan\w*)?\b", t):
        return "vehicle_loan"
    if re.search(r"\bvehical(\s+loan\w*)?\b", t):
        return "vehicle_loan"
    if re.search(r"\bcar(\s+loan\w*)?\b", t):
        return "vehicle_loan"
    if re.search(r"\b(two\s*wheeler|bike|scooter)(\s+loan\w*)?\b", t):
        return "vehicle_loan"
    return ""


def _detect_loan_type_in_history(history):
    for entry in reversed(history):
        if entry.get("role") != "customer":
            continue
        lt = _detect_loan_type(entry.get("text", ""))
        if lt:
            return lt
    return ""


def _extract_loan_info_flags(text):
    t = (text or "").lower()
    return {
        "interest": any(k in t for k in ["interest", "rate", "roi", "interest rate"]),
        "tenure": any(k in t for k in ["tenure", "duration", "repayment period", "years", "months"]),
        "amount": any(k in t for k in ["amount", "loan amount", "how much", "maximum", "max amount", "range"]),
        "processing_fee": "processing fee" in t or "processing charges" in t,
        "prepayment": any(k in t for k in ["prepayment", "foreclosure", "part payment"]),
        "moratorium": "moratorium" in t or "grace period" in t,
        "emi": "emi" in t,
    }


def _extract_eligibility_info(text):
    t = (text or "").lower()
    age_match = re.search(r"\b(\d{2})\b", t)
    age = int(age_match.group(1)) if age_match else 0
    employment = ""
    if any(k in t for k in ["salaried", "salary", "job", "employed"]):
        employment = "salaried"
    if any(k in t for k in ["self employed", "self-employed", "business", "freelance"]):
        employment = "self-employed"
    has_emi = None
    if any(k in t for k in ["no emi", "no emis", "dont have emi", "don't have emi", "no existing emi", "none"]):
        has_emi = False
    if any(k in t for k in ["emi", "emis", "existing emi"]) and has_emi is None:
        has_emi = True
    income = ""
    if re.search(r"\b\d+\s*(lakh|lakhs|l)\b", t):
        income = "mentioned"
    if re.search(r"\b\d+\s*(k|thousand)\b", t):
        income = "mentioned"
    return {
        "age": age,
        "employment": employment,
        "has_emi": has_emi,
        "income": income,
    }


def _eligibility_next_prompt(info, loan_type):
    display = LOAN_CATALOG.get(loan_type, {}).get("display_name", "loan")
    if info.get("age") <= 0:
        return f"To proceed with {display} eligibility, please share your age."
    if not info.get("employment"):
        return "Employment type means whether you are salaried or self-employed. Which one are you?"
    if info.get("has_emi") is None:
        return "Do you currently have any existing EMIs? Please reply yes or no."
    return (
        f"Thank you. Based on your inputs, I can proceed with {display} eligibility pre-screening. "
        "Next, please share your monthly income range and your city so I can guide the documentation step."
    )


def _build_loan_info_reply(loan_type, flags):
    info = LOAN_INTEREST_INFO.get(loan_type, {})
    catalog = LOAN_CATALOG.get(loan_type, {})
    display = catalog.get("display_name", loan_type.replace("_", " ").title())

    parts = []

    if flags.get("interest") or not any(flags.values()):
        if info.get("interest_range"):
            parts.append(f"{display} interest range: {info['interest_range']}.")

    if flags.get("tenure") or not any(flags.values()):
        if info.get("tenure_range"):
            parts.append(f"Tenure: {info['tenure_range']}.")

    if flags.get("amount") and catalog.get("loan_amount_range"):
        parts.append(f"Loan amount range: {catalog['loan_amount_range']}.")

    if flags.get("processing_fee") and catalog.get("processing_fee_note"):
        parts.append(f"Processing fee: {catalog['processing_fee_note']}.")

    if flags.get("prepayment") and catalog.get("prepayment_policy"):
        parts.append(f"Prepayment: {catalog['prepayment_policy']}.")

    if flags.get("moratorium") and catalog.get("moratorium"):
        parts.append(f"Moratorium: {catalog['moratorium']}.")

    if flags.get("emi"):
        parts.append("EMI depends on loan amount, rate, and tenure; we can estimate after eligibility basics.")

    disclaimer = catalog.get("disclaimer")
    if disclaimer:
        parts.append(disclaimer + ".")

    parts.append("Would you like an eligibility check now? Please confirm your age range, employment type, and any existing EMIs.")

    return " ".join(parts)


def _looks_like_refusal(text):
    t = (text or "").lower()
    refusal_markers = [
        "cannot provide information",
        "cannot provide guidance",
        "illegal or harmful",
        "i can't help with that",
        "i cannot help with that",
    ]
    return any(m in t for m in refusal_markers)


def _vehicle_next_prompt(text):
    t = (text or "").lower()
    if any(k in t for k in ["car", "four wheeler", "4 wheeler"]):
        return (
            "Understood, Sir/Ma'am. For a car loan, please share the approximate loan amount you need "
            "and whether it is for a new or used car."
        )
    if any(k in t for k in ["two wheeler", "bike", "scooter", "2 wheeler"]):
        return (
            "Understood, Sir/Ma'am. For a two-wheeler loan, please share the approximate loan amount you need "
            "and whether it is for a new or used vehicle."
        )
    return "Please confirm if you need a car loan or a two-wheeler loan, and whether it is new or used."


def _build_transcript(history, limit=12):
    lines = []
    for entry in history[-limit:]:
        role = "Customer" if entry.get("role") == "customer" else "Agent"
        lines.append(f"{role}: {entry.get('text', '')}")
    return "\n".join(lines)


def _stage_guidance(stage, account_id):
    if stage == "Greeting":
        return "Greet with Namaste, introduce Senior Relationship Manager role, and ask loan requirement."
    if stage == "Loan Type Identification":
        return "Ask which loan type customer wants from allowed list."
    if stage == "Loan Information":
        return "Explain interest range, tenure, and EMI concept in general terms only."
    if stage == "Eligibility Pre-Screening":
        return "Ask only eligibility-level questions: age range, employment type, existing EMIs."
    if stage == "Documents Required":
        return "Share generic required documents; exact list will come from loan team."
    if stage == "Loan Forwarding":
        return "Inform forwarding to loan processing team with policy/document verification disclaimer."
    return "Thank customer and close professionally."


OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)


def invoke_openrouter(system_prompt, user_prompt, max_tokens=150, temperature=0.15):
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is missing")
    response = openrouter_client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()


def get_ai_suggestions(history, lang):
    start = time.time()
    if not history:
        return {"ai": {"text": "", "params": []}, "manual": {"text": "", "params": []}, "emotion": "Neutral", "llm_latency": 0}

    latest_customer_text = history[-1].get("text", "")
    emotion = _detect_emotion(latest_customer_text)
    next_step = get_next_sop_step(history)

    is_hindi = any(ord(ch) > 127 for ch in latest_customer_text)
    current_lang = "Hindi" if is_hindi else lang

    stage = _detect_stage(history)
    loan_type = _detect_loan_type_in_history(history)
    account_id = _last_verified_id(history)
    transcript = _build_transcript(history, limit=12)

    # Mandatory verification gate before proceeding with conversation flow.
    prev_account_id = _last_verified_id(history[:-1]) if len(history) > 1 else ""
    latest_id = _extract_id_or_mobile(latest_customer_text)
    if not prev_account_id:
        if latest_id:
            ai_text = (
                "Thank you, Sir/Ma'am. Your verification is completed. "
                "Please share your loan requirement so I can assist you further."
            )
        else:
            ai_text = (
                "For security purposes, please share your 6-digit Account ID or registered mobile number. "
                "Please do not share OTP, PIN, CVV, or password."
            )
        latency = round(time.time() - start, 3)
        return {
            "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
            "manual": {"text": "", "params": []},
            "emotion": emotion,
            "llm_latency": latency,
            "next_step": next_step,
        }

    if _contains_sensitive_data(latest_customer_text):
        ai_text = (
            "For your security, please do not share sensitive details here. "
            "Kindly contact the bank through official channels."
        )
        latency = round(time.time() - start, 3)
        return {
            "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
            "manual": {"text": "", "params": []},
            "emotion": emotion,
            "llm_latency": latency,
            "next_step": next_step,
        }

    if _is_abusive_message(latest_customer_text):
        ai_text = (
            "I understand your frustration, Sir/Ma'am. I am here to help with your loan request. "
            "If you want, I can continue and prioritize the next steps right away."
        )
        latency = round(time.time() - start, 3)
        return {
            "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
            "manual": {"text": "", "params": []},
            "emotion": "Angry",
            "llm_latency": latency,
            "next_step": next_step,
        }

    if _is_urgent_message(latest_customer_text):
        ai_text = (
            "I understand this is urgent, Sir/Ma'am. I am marking your loan request as high priority "
            "and forwarding it to the loan processing team now. Final processing remains subject to policy "
            "and document verification."
        )
        latency = round(time.time() - start, 3)
        return {
            "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
            "manual": {"text": "", "params": []},
            "emotion": emotion,
            "llm_latency": latency,
            "next_step": next_step,
        }

    last_actionable_query = _last_actionable_customer_query(history[:-1]) if len(history) > 1 else ""
    is_loan_context = (
        _is_loan_query(latest_customer_text)
        or _detect_loan_type(latest_customer_text)
        or _is_loan_query(last_actionable_query)
        or bool(loan_type)
    )
    is_loan_query = is_loan_context and not _is_non_loan_service(latest_customer_text)

    if (
        loan_type
        and _is_affirmative_or_hurry(latest_customer_text)
        and _is_loan_query(last_actionable_query)
    ):
        ai_text = (
            "To proceed quickly, please confirm: are you between 21 and 60 years of age, "
            "are you salaried or self-employed, and do you currently have any existing EMIs?"
        )
        latency = round(time.time() - start, 3)
        return {
            "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
            "manual": {"text": "", "params": []},
            "emotion": emotion,
            "llm_latency": latency,
            "next_step": next_step,
        }

    if (
        _is_affirmative_or_hurry(latest_customer_text)
        and last_actionable_query
        and not _is_loan_query(last_actionable_query)
    ):
        ai_text = (
            "Sure, Sir/Ma'am. Your service request guidance is noted. "
            "Would you like help with any loan requirement now, or any other banking service?"
        )
        latency = round(time.time() - start, 3)
        return {
            "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
            "manual": {"text": "", "params": []},
            "emotion": emotion,
            "llm_latency": latency,
            "next_step": next_step,
        }

    if loan_type and _is_defer_message(latest_customer_text):
        ai_text = (
            "No problem, Sir/Ma'am. We can proceed and collect documents later through the loan team. "
            "Please confirm your preferred callback time today and your city so we can move your request forward now."
        )
        latency = round(time.time() - start, 3)
        return {
            "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
            "manual": {"text": "", "params": []},
            "emotion": emotion,
            "llm_latency": latency,
            "next_step": next_step,
        }

    info_flags = _extract_loan_info_flags(latest_customer_text)
    eligibility_info = _extract_eligibility_info(latest_customer_text)
    eligibility_intent = any(k in (latest_customer_text or "").lower() for k in ["eligible", "eligibility"])
    if is_loan_query:
        if stage == "Eligibility Pre-Screening" or eligibility_intent:
            if not loan_type:
                ai_text = "Please confirm which loan type you want: personal, home, education, or vehicle."
            else:
                ai_text = _eligibility_next_prompt(eligibility_info, loan_type)
            latency = round(time.time() - start, 3)
            return {
                "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
                "manual": {"text": "", "params": []},
                "emotion": emotion,
                "llm_latency": latency,
                "next_step": next_step,
            }
        if any(info_flags.values()) or (loan_type and stage == "Loan Information"):
            if not loan_type:
                ai_text = "Please confirm which loan type you want: personal, home, education, or vehicle."
            else:
                ai_text = _build_loan_info_reply(loan_type, info_flags)
            latency = round(time.time() - start, 3)
            return {
                "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
                "manual": {"text": "", "params": []},
                "emotion": emotion,
                "llm_latency": latency,
                "next_step": next_step,
            }

    if not is_loan_query:
        service_system_prompt = (
            f"You are {LOAN_SOP_CONFIG['bank_name']} support agent. Reply only in {current_lang}. "
            "Focus only on the customer's latest non-loan service query. "
            "Give practical next steps or safe handoff guidance in concise professional tone. "
            "Do not include loan details unless the customer asks for loans. "
            "Never ask for OTP, PIN, CVV, password, net banking credentials, or full card number. "
            "End with one clear next question."
        )
        service_user_prompt = (
            f"Conversation history:\n{transcript}\n"
            f"Latest customer message: {latest_customer_text}\n"
            "Generate only the agent reply:"
        )
        try:
            ai_text = invoke_openrouter(service_system_prompt, service_user_prompt, max_tokens=120, temperature=0.1)
        except Exception:
            ai_text = (
                "I can help with this service request. Please share the required details, "
                "and I will guide you with the next step."
            )
        latency = round(time.time() - start, 3)
        return {
            "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
            "manual": {"text": "", "params": []},
            "emotion": emotion,
            "llm_latency": latency,
            "next_step": next_step,
        }

    system_prompt = (
        f"You are {LOAN_SOP_CONFIG['bank_name']} conversational chatbot for {LOAN_SOP_CONFIG['domain']}. "
        f"Reply only in {current_lang}. "
        "No options, no menus, no numbered choices, no 'press 1/2'. "
        "If customer query is loan-related, use this SOP order: "
        "1) Greeting, 2) Loan Type Identification, 3) Loan Information, "
        "4) Eligibility Pre-Screening, 5) Documents Required, 6) Loan Forwarding, 7) Professional Closure. "
        "Allowed loan types: personal_loan, home_loan, education_loan, vehicle_loan. "
        "No sensitive credentials. Do not ask OTP, PIN, CVV, password, net banking credentials, card numbers, exact CIBIL score, or bank balance. "
        "Never re-verify identity without reason. Never approve/reject loan in chat. Backend decides, human team approves. "
        "Never use placeholders like [Customer Name]. Address as Sir/Ma'am. "
        "Use one professional bank-style response at a time. "
        "Share only generic ranges and standard policy notes; no exact personalized calculations or final rates. "
        "Until forwarding/closure stage, end with one clear next question to move the process forward. "
        "Do not use vague lines like 'our team will guide/assist you' without asking the next required question. "
        "If customer cannot share details/documents now, continue by asking callback time and city, then proceed with loan forwarding flow. "
        "If non-loan query appears, provide practical resolution guidance or proper handoff steps, then optionally offer loan assistance. "
        f"Common non-loan service topics include: {', '.join(NON_LOAN_SERVICE_TOPICS)}. "
        "For card/phone update issues, guide next safe steps and mention that final action is completed by the relevant bank operations team. "
        "Keep response concise (max 85 words)."
    )
    user_prompt = (
        f"Current stage to execute now: {stage}\n"
        f"Stage guidance: {_stage_guidance(stage, account_id)}\n"
        f"Is this a loan query: {'yes' if is_loan_query else 'no'}\n"
        f"Detected loan type in chat: {loan_type if loan_type else 'not provided'}\n"
        "If loan type is already provided, do not ask which loan type again.\n"
        f"Loan interest info: {LOAN_INTEREST_INFO}\n"
        f"Loan catalog: {LOAN_CATALOG}\n"
        f"Verified account reference: {account_id if account_id else 'not verified'}\n"
        f"Conversation history:\n{transcript}\n"
        f"Latest customer message: {latest_customer_text}\n"
        "Generate only the agent reply:"
    )

    try:
        ai_text = invoke_openrouter(system_prompt, user_prompt, max_tokens=150, temperature=0.15)
    except Exception:
        ai_text = "I am unable to fetch AI guidance right now. Please allow a moment while I reconnect."

    if _looks_like_refusal(ai_text):
        if loan_type == "vehicle_loan":
            ai_text = _vehicle_next_prompt(latest_customer_text)
        elif loan_type:
            ai_text = _build_loan_info_reply(loan_type, _extract_loan_info_flags(latest_customer_text))
        else:
            ai_text = "Please confirm which loan type you want: personal, home, education, or vehicle."

    latency = round(time.time() - start, 3)
    return {
        "ai": {"text": ai_text, "params": calculate_sop_score(ai_text)},
        "manual": {"text": "", "params": []},
        "emotion": emotion,
        "llm_latency": latency,
        "next_step": next_step,
    }


def generate_chat_summary(history):
    if not history:
        return "No conversation history to summarize."

    transcript = ""
    for entry in history:
        role = "Customer" if entry.get("role") == "customer" else "Agent"
        transcript += f"{role}: {entry.get('text', '')}\n"

    try:
        system_prompt = "Summarize support chat into exactly 3 lines: Issue, Resolution, Status."
        user_prompt = (
            "Summarize this chat:\n\n"
            f"{transcript}\n\n"
            "Format:\nIssue: ...\nResolution: ...\nStatus: ..."
        )
        return invoke_openrouter(system_prompt, user_prompt, max_tokens=120, temperature=0.1)
    except Exception as e:
        return f"Error creating summary: {str(e)}"
