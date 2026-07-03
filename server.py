"""
LAMA Backend Server
====================
FastAPI server that:
- Manages users (register/login with JWT)
- Proxies Gemini LLM calls (API key protected server-side)
- Routes commands between Expo app and LAMA desktop via WebSocket
- Transcribes voice via Whisper server-side
- Stores chat history in SQLite
"""

import os
import json
import uuid
import sqlite3
import asyncio
import hashlib
import datetime
from typing import Optional, Dict, Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends, status, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

# ─── Config ───────────────────────────────────────────────────────────────────

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
SECRET_KEY     = os.getenv("SECRET_KEY", "lama-secret-jwt-key-change-in-production")
ALGORITHM      = os.getenv("ALGORITHM", "HS256")
TOKEN_EXPIRE   = int(os.getenv("TOKEN_EXPIRE", str(30 * 24 * 60)))
DB_PATH        = os.getenv("DB_PATH", "lama_server.db")

# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(title="LAMA Server", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

# ─── WebSocket Connection Manager ─────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        # user_id -> WebSocket for desktop LAMA clients
        self.desktop_connections: Dict[str, WebSocket] = {}
        # user_id -> set of WebSockets for mobile app clients
        self.app_connections: Dict[str, Set[WebSocket]] = {}

    async def connect_desktop(self, user_id: str, ws: WebSocket):
        await ws.accept()
        self.desktop_connections[user_id] = ws
        print(f"[Desktop] Connected: {user_id}")

    def disconnect_desktop(self, user_id: str):
        self.desktop_connections.pop(user_id, None)
        print(f"[Desktop] Disconnected: {user_id}")

    async def connect_app(self, user_id: str, ws: WebSocket):
        await ws.accept()
        if user_id not in self.app_connections:
            self.app_connections[user_id] = set()
        self.app_connections[user_id].add(ws)
        print(f"[App] Connected: {user_id}")

    def disconnect_app(self, user_id: str, ws: WebSocket):
        if user_id in self.app_connections:
            self.app_connections[user_id].discard(ws)
        print(f"[App] Disconnected: {user_id}")

    def is_desktop_online(self, user_id: str) -> bool:
        return user_id in self.desktop_connections

    async def send_to_desktop(self, user_id: str, payload: dict) -> bool:
        ws = self.desktop_connections.get(user_id)
        if ws:
            try:
                await ws.send_text(json.dumps(payload))
                return True
            except Exception:
                self.disconnect_desktop(user_id)
        return False

    async def send_to_app(self, user_id: str, payload: dict):
        connections = self.app_connections.get(user_id, set())
        dead = set()
        for ws in connections:
            try:
                await ws.send_text(json.dumps(payload))
            except Exception:
                dead.add(ws)
        for ws in dead:
            connections.discard(ws)

manager = ConnectionManager()

# ─── Database ─────────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

# ─── Auth Helpers ─────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    return pwd_context.hash(password)

def verify_password(password: str, hashed: str) -> bool:
    return pwd_context.verify(password, hashed)

def create_token(user_id: str) -> str:
    expire = datetime.datetime.utcnow() + datetime.timedelta(minutes=TOKEN_EXPIRE)
    return jwt.encode({"sub": user_id, "exp": expire}, SECRET_KEY, algorithm=ALGORITHM)

def decode_token(token: str) -> Optional[str]:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload.get("sub")
    except JWTError:
        return None

async def get_current_user(token: str = Depends(oauth2_scheme)):
    user_id = decode_token(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid token")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    user = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    conn.close()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return dict(user)

# ─── Pydantic Models ──────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str
    password: str

class SimpleLoginRequest(BaseModel):
    username: str
    user_id: Optional[str] = None

class CommandRequest(BaseModel):
    command: str

class MessageResponse(BaseModel):
    id: str
    role: str
    content: str
    created_at: str

# ─── Auth Endpoints ───────────────────────────────────────────────────────────

@app.post("/simple-login")
async def simple_login_endpoint(req: SimpleLoginRequest):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        username = req.username.lower().strip()
        user_id = req.user_id.strip() if req.user_id else None
        
        # If user_id is provided, check if that user already exists
        user = None
        if user_id:
            user = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        
        # If user not found by ID, check if user exists by username
        if not user:
            user = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
            
        if user:
            # User exists, reuse this user!
            user_id = user["id"]
            username = user["username"]
        else:
            # Create a new user
            if not user_id:
                user_id = str(uuid.uuid4())
            now = datetime.datetime.utcnow().isoformat()
            # Store placeholder password for compatibility
            conn.execute(
                "INSERT INTO users (id, username, password_hash, created_at) VALUES (?,?,?,?)",
                (user_id, username, "passwordless_placeholder", now)
            )
            conn.commit()
            
        token = create_token(user_id)
        return {"user_id": user_id, "username": username, "token": token}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()

@app.post("/register")
async def register(req: RegisterRequest):
    conn = sqlite3.connect(DB_PATH)
    try:
        user_id = str(uuid.uuid4())
        now = datetime.datetime.utcnow().isoformat()
        conn.execute(
            "INSERT INTO users (id, username, password_hash, created_at) VALUES (?,?,?,?)",
            (user_id, req.username.lower().strip(), hash_password(req.password), now)
        )
        conn.commit()
        token = create_token(user_id)
        return {"user_id": user_id, "username": req.username, "token": token}
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="Username already taken")
    finally:
        conn.close()

@app.post("/login")
async def login(form: OAuth2PasswordRequestForm = Depends()):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    user = conn.execute("SELECT * FROM users WHERE username=?", (form.username.lower().strip(),)).fetchone()
    conn.close()
    if not user or not verify_password(form.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = create_token(user["id"])
    return {"access_token": token, "token_type": "bearer", "user_id": user["id"], "username": user["username"]}

@app.get("/me")
async def me(user=Depends(get_current_user)):
    return {
        "user_id": user["id"],
        "username": user["username"],
        "desktop_online": manager.is_desktop_online(user["id"]),
        "created_at": user["created_at"]
    }

# ─── Command Endpoint ─────────────────────────────────────────────────────────

@app.post("/command")
async def send_command(req: CommandRequest, user=Depends(get_current_user)):
    user_id = user["id"]

    # Save user message to history
    msg_id = str(uuid.uuid4())
    now = datetime.datetime.utcnow().isoformat()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO messages (id, user_id, role, content, created_at) VALUES (?,?,?,?,?)",
        (msg_id, user_id, "user", req.command, now)
    )
    conn.commit()
    conn.close()

    # If desktop is online, route there
    if manager.is_desktop_online(user_id):
        payload = {"type": "command", "command": req.command, "msg_id": msg_id}
        sent = await manager.send_to_desktop(user_id, payload)
        if sent:
            return {"status": "routed", "msg_id": msg_id, "desktop_online": True}

    # Desktop offline — fall back to server-side Gemini
    response = await query_gemini_server(req.command, user_id)
    return {"status": "llm_response", "response": response, "desktop_online": False}

# ─── Voice Transcription Endpoint ─────────────────────────────────────────────

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...), user=Depends(get_current_user)):
    """Receive audio from Expo app and transcribe with Whisper server-side"""
    try:
        import whisper
        audio_data = await file.read()
        tmp_path = f"tmp_audio_{user['id']}.wav"
        with open(tmp_path, "wb") as f:
            f.write(audio_data)
        model = whisper.load_model("small.en")
        result = model.transcribe(tmp_path)
        os.remove(tmp_path)
        return {"transcript": result["text"].strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription error: {e}")

# ─── Chat History ─────────────────────────────────────────────────────────────

@app.get("/history")
async def get_history(limit: int = 50, user=Depends(get_current_user)):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM messages WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
        (user["id"], limit)
    ).fetchall()
    conn.close()
    return {"messages": [dict(r) for r in reversed(rows)]}

# ─── LLM Proxy ────────────────────────────────────────────────────────────────

async def query_gemini_server(command: str, user_id: str) -> str:
    """Call Gemini API server-side. API key never leaves the server."""
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=command,
            config=types.GenerateContentConfig(
                system_instruction="You are LAMA, an intelligent AI assistant. Be helpful, concise, and friendly.",
            )
        )
        return response.text
    except Exception as e:
        return f"[Server Error] Could not reach Gemini: {e}"

# ─── WebSocket: Desktop LAMA Client ───────────────────────────────────────────

@app.websocket("/ws/desktop/{user_id}/{token}")
async def desktop_ws(websocket: WebSocket, user_id: str, token: str):
    """LAMA desktop connects here. Receives commands, sends results."""
    token_user_id = decode_token(token)
    if token_user_id != user_id:
        await websocket.close(code=1008)
        return

    await manager.connect_desktop(user_id, websocket)

    # Notify mobile apps that desktop is now online
    await manager.send_to_app(user_id, {"type": "status", "desktop_online": True})

    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)

            # Result came back from LAMA desktop
            if payload.get("type") == "result":
                result_text = payload.get("result", "")
                msg_id = payload.get("msg_id", str(uuid.uuid4()))

                # Save to history
                conn = sqlite3.connect(DB_PATH)
                conn.execute(
                    "INSERT INTO messages (id, user_id, role, content, created_at) VALUES (?,?,?,?,?)",
                    (str(uuid.uuid4()), user_id, "assistant", result_text, datetime.datetime.utcnow().isoformat())
                )
                conn.commit()
                conn.close()

                # Forward to mobile app
                await manager.send_to_app(user_id, {
                    "type": "response",
                    "result": result_text,
                    "msg_id": msg_id
                })

    except WebSocketDisconnect:
        manager.disconnect_desktop(user_id)
        await manager.send_to_app(user_id, {"type": "status", "desktop_online": False})

# ─── WebSocket: Expo App Client ───────────────────────────────────────────────

@app.websocket("/ws/app/{user_id}/{token}")
async def app_ws(websocket: WebSocket, user_id: str, token: str):
    """Expo app connects here for real-time updates."""
    token_user_id = decode_token(token)
    if token_user_id != user_id:
        await websocket.close(code=1008)
        return

    await manager.connect_app(user_id, websocket)

    # Send current desktop status on connect
    await websocket.send_text(json.dumps({
        "type": "status",
        "desktop_online": manager.is_desktop_online(user_id)
    }))

    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)

            # Command sent from app via WebSocket
            if payload.get("type") == "command":
                command = payload.get("command", "")
                msg_id = str(uuid.uuid4())
                now = datetime.datetime.utcnow().isoformat()

                # Save to history
                conn = sqlite3.connect(DB_PATH)
                conn.execute(
                    "INSERT INTO messages (id, user_id, role, content, created_at) VALUES (?,?,?,?,?)",
                    (msg_id, user_id, "user", command, now)
                )
                conn.commit()
                conn.close()

                if manager.is_desktop_online(user_id):
                    await manager.send_to_desktop(user_id, {
                        "type": "command",
                        "command": command,
                        "msg_id": msg_id
                    })
                else:
                    # Fall back to server-side LLM
                    result = await query_gemini_server(command, user_id)
                    conn = sqlite3.connect(DB_PATH)
                    conn.execute(
                        "INSERT INTO messages (id, user_id, role, content, created_at) VALUES (?,?,?,?,?)",
                        (str(uuid.uuid4()), user_id, "assistant", result, datetime.datetime.utcnow().isoformat())
                    )
                    conn.commit()
                    conn.close()
                    await websocket.send_text(json.dumps({
                        "type": "response",
                        "result": result,
                        "desktop_online": False
                    }))

    except WebSocketDisconnect:
        manager.disconnect_app(user_id, websocket)

# ─── Start ────────────────────────────────────────────────────────────────────

init_db()

if __name__ == "__main__":
    print("=" * 50)
    print("  LAMA Backend Server starting on port 8000")
    print("  API docs: http://localhost:8000/docs")
    print("=" * 50)
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
