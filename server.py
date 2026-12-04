import os
import sys
import json
import time
import httpx
from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.responses import HTMLResponse, StreamingResponse
from duckduckgo_search import DDGS
from huggingface_hub import HfApi, hf_hub_download
from kaggle_secrets import UserSecretsClient

app = FastAPI(title="Luban AI Studio")

# ----------------- CONFIGURATION & MEMORY -----------------
MEMORY_FILE = "project_memory.json"
HISTORY_FILE = "chat_history.json"
LOCAL_LLAMA_URL = "http://127.0.0.1:8080/v1"

# Kaggle Secrets မှ HF Token ရယူခြင်း (မရှိပါက local file ဖြင့်သာ အလုပ်လုပ်မည်)
HF_TOKEN = None
HF_REPO_ID = None
try:
    user_secrets = UserSecretsClient()
    HF_TOKEN = user_secrets.get_secret("HF_TOKEN")
    hf_api = HfApi(token=HF_TOKEN)
    HF_REPO_ID = f"{hf_api.whoami()['name']}/luban-ai-memory"
except Exception:
    pass

def init_memory():
    """Hugging Face မှ Memory ဆွဲယူခြင်း"""
    if HF_TOKEN and HF_REPO_ID:
        try:
            hf_api.create_repo(repo_id=HF_REPO_ID, repo_type="dataset", private=True, exist_ok=True)
            try:
                mem_path = hf_hub_download(repo_id=HF_REPO_ID, filename=MEMORY_FILE, repo_type="dataset", token=HF_TOKEN)
                with open(mem_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                with open(MEMORY_FILE, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception:
                with open(MEMORY_FILE, "w", encoding="utf-8") as f:
                    json.dump({"project_notes": "Luban Project started.", "completed_tasks": []}, f)
        except Exception as e:
            print("HF Init Notice:", e)
    
    if not os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump({"project_notes": "Local Memory Active."}, f)

init_memory()

def sync_hf(filename):
    if HF_TOKEN and HF_REPO_ID and os.path.exists(filename):
        try:
            hf_api.upload_file(
                path_or_fileobj=filename,
                path_in_repo=filename,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"Sync {filename} - {time.strftime('%Y-%m-%d %H:%M')}"
            )
        except Exception as e:
            print("HF Sync Notice:", e)

# ----------------- DUCKDUCKGO WEB SEARCH -----------------
def search_web(query, max_results=3):
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            if not results: return ""
            txt = "\n\n--- INTERNET LIVE SEARCH RESULTS ---\n"
            for r in results:
                txt += f"• Title: {r['title']}\n  Snippet: {r['body']}\n  Link: {r['href']}\n\n"
            return txt
    except Exception:
        return ""

# ----------------- ROUTES -----------------
@app.get("/api/history")
def get_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@app.post("/api/history")
async def save_history(request: Request, bg_tasks: BackgroundTasks):
    data = await request.json()
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    bg_tasks.add_task(sync_hf, HISTORY_FILE)
    return {"status": "ok"}

@app.get("/api/memory")
def get_mem():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@app.post("/api/memory")
async def save_mem(request: Request, bg_tasks: BackgroundTasks):
    data = await request.json()
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    bg_tasks.add_task(sync_hf, MEMORY_FILE)
    return {"status": "ok"}

@app.post("/v1/chat/completions")
async def chat_proxy(request: Request, bg_tasks: BackgroundTasks):
    body = await request.json()
    
    # Custom Provider API Configuration (Settings မှ ပို့နိုင်သည်)
    custom_endpoint = body.pop("custom_endpoint", None) or f"{LOCAL_LLAMA_URL}/chat/completions"
    custom_api_key = body.pop("custom_api_key", None)
    enable_web_search = body.pop("web_search", False)

    messages = body.get("messages", [])

    # Long-term Memory ကို System Prompt ထဲ ပေါင်းထည့်ခြင်း
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as mf:
            mem_data = mf.read()
        mem_prompt = f"\n\n[LUBAN PERSISTENT PROJECT & LESSON MEMORY]:\n{mem_data}\n"
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] += mem_prompt
        else:
            messages.insert(0, {"role": "system", "content": mem_prompt})

    # Web Search
    last_user_msg = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user_msg = m.get("content") if isinstance(m.get("content"), str) else ""
            break

    if enable_web_search and last_user_msg.strip():
        search_res = search_web(last_user_msg)
        if search_res and messages:
            messages[-1]["content"] += search_res

    # Forward to Selected Provider / Local Llama
    headers = {"Content-Type": "application/json"}
    if custom_api_key:
        headers["Authorization"] = f"Bearer {custom_api_key}"

    async def sse_stream():
        client = httpx.AsyncClient(timeout=300.0)
        async with client.stream("POST", custom_endpoint, json=body, headers=headers) as resp:
            async for chunk in resp.aiter_bytes():
                yield chunk
        await client.aclose()

    # Memory Keyword Trigger (AI မှတ်ဉာဏ်ထဲ သိမ်းဆည်းရန်)
    if any(k in last_user_msg.lower() for k in ["မှတ်ထားပါ", "project", "task", "ပြီးပြီ", "remember", "lesson"]):
        def update_mem_job():
            try:
                with open(MEMORY_FILE, "r+", encoding="utf-8") as f:
                    d = json.load(f)
                    d.setdefault("notes", []).append(f"[{time.strftime('%Y-%m-%d %H:%M')}] {last_user_msg[:120]}")
                    f.seek(0)
                    json.dump(d, f, ensure_ascii=False, indent=2)
                sync_hf(MEMORY_FILE)
            except Exception: pass
        bg_tasks.add_task(update_mem_job)

    return StreamingResponse(sse_stream(), media_type="text/event-stream")

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()
