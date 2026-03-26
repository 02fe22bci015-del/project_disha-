import asyncio
import json
import websockets
import datetime
import os
from flask import Flask, render_template, jsonify
from threading import Thread
# Ensure generate_chat_summary is correctly imported from your llm_handler.py
from llm_handler import get_ai_suggestions, calculate_sop_score, generate_chat_summary

app = Flask(__name__)

# --- CONFIGURATION ---
SOP_LIST = [
    "Greeting",
    "Loan Type Identification",
    "Loan Information",
    "Eligibility Pre-Screening",
    "Documents Required",
    "Loan Forwarding",
    "Professional Closure",
]

LOG_FILE = "chat_logs.json"

# --- LOGGING ---
def log_session_data(role, text, analysis, total_met, winner=""):
    log_entry = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "role": role,
        "message": text,
        "score": f"{len(total_met)}/{len(SOP_LIST)}",
        "parameters_met": list(total_met),
        "mood": analysis.get("emotion", "Neutral") if analysis else "Neutral",
        "auto_winner": winner,
        "llm_latency": analysis.get("llm_latency", 0) if analysis else 0 # Log latency
    }
    try:
        data = []
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
        data.append(log_entry)
        with open(LOG_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        pass

# --- ROUTES ---
@app.route('/assistant')
def assistant(): 
    return render_template('assistant.html')

@app.route('/customer')
def customer(): 
    return render_template('customer.html')

@app.route('/sop_parameters')
def get_params():
    return jsonify({"parameters": SOP_LIST})

# --- GLOBAL STATE ---
connected = set()
assistant_clients = set()
customer_clients = set()
chat_history = []
session_parameters_met = set()
OPENING_AGENT_MESSAGE = (
    "Namaste Sir/Ma'am. I am a Senior Relationship Manager from BankFlow Bank. "
    "For security purposes, please share your 6-digit Account ID or registered mobile number."
)

async def ws_handler(websocket):
    global session_parameters_met, chat_history
    connected.add(websocket)
    
    try:
        async for message in websocket:
            data = json.loads(message)

            if data.get("action") == "register":
                client_type = data.get("client")
                if client_type == "assistant":
                    assistant_clients.add(websocket)
                elif client_type == "customer":
                    customer_clients.add(websocket)
                    # Auto-start the conversation once per fresh session.
                    if len(chat_history) == 0:
                        chat_history.append({"role": "agent", "text": OPENING_AGENT_MESSAGE})
                        new_points = calculate_sop_score(OPENING_AGENT_MESSAGE)
                        for p in new_points:
                            session_parameters_met.add(p)
                        payload = {
                            "role": "agent",
                            "text": OPENING_AGENT_MESSAGE,
                            "followed_parameters": list(session_parameters_met),
                        }
                        websockets.broadcast(connected, json.dumps(payload))
                        log_session_data("agent", OPENING_AGENT_MESSAGE, None, session_parameters_met, "")
                continue
            
            # --- HANDLE SUMMARY REQUEST ---
            if data.get("action") == "get_summary":
                frontend_history = data.get("history", [])
                history_to_use = frontend_history if len(frontend_history) > 0 else chat_history
                
                summary = generate_chat_summary(history_to_use)
                
                await websocket.send(json.dumps({
                    "type": "summary_result",
                    "summary": summary
                }))
                
                chat_history = []
                session_parameters_met = set()
                continue

            role = data.get('role')
            text = data.get('text', '')
            target_lang = data.get('language', 'English')
            
            if not text: continue

            # 1. HANDLE CUSTOMER MESSAGE
            if role == "customer":
                chat_history.append({"role": "customer", "text": text})
                
                # Analysis now includes 'llm_latency' from your updated llm_handler
                analysis = get_ai_suggestions(chat_history, target_lang)
                ai_opt = analysis.get("ai", {"text": "", "params": []})
                latency = analysis.get("llm_latency", 0) # Get latency value

                # Broadcast Customer Message with Latency info
                websockets.broadcast(connected, json.dumps({
                    "role": "customer",
                    "text": text,
                    "emotion": analysis.get("emotion"),
                    "followed_parameters": list(session_parameters_met),
                    "llm_latency": latency 
                }))
                log_session_data("customer", text, analysis, session_parameters_met, "")

                # Send suggestion options to assistant only; do not auto-send to customer.
                suggestion_payload = {
                    "type": "agent_suggestions",
                    "ai_suggestion": ai_opt["text"],
                    "ai_params": ai_opt["params"],
                    "emotion": analysis.get("emotion"),
                    "followed_parameters": list(session_parameters_met),
                    "llm_latency": latency
                }
                if assistant_clients:
                    websockets.broadcast(assistant_clients, json.dumps(suggestion_payload))

            # 2. HANDLE AGENT REPLY (MANUAL SEND)
            elif role == "agent":
                chat_history.append({"role": "agent", "text": text})
                
                new_points = calculate_sop_score(text)
                for p in new_points:
                    session_parameters_met.add(p)
                
                payload = {
                    "role": "agent",
                    "text": text,
                    "followed_parameters": list(session_parameters_met)
                }
                websockets.broadcast(connected, json.dumps(payload))
                log_session_data("agent", text, None, session_parameters_met, "")

    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        if websocket in connected:
            connected.remove(websocket)
        if websocket in assistant_clients:
            assistant_clients.remove(websocket)
        if websocket in customer_clients:
            customer_clients.remove(websocket)
        pass

# --- SERVER RUNNERS ---
async def start_ws():
    async with websockets.serve(ws_handler, "0.0.0.0", 8767):
        await asyncio.Future() 

def run_ws_thread():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(start_ws())

if __name__ == "__main__":
    ws_thread = Thread(target=run_ws_thread, daemon=True)
    ws_thread.start()

    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
