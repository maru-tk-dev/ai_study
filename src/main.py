# main.py
from typing import Annotated, Literal, Optional, Dict
from typing_extensions import TypedDict
from datetime import datetime
from pydantic import BaseModel, Field
import logging, re, json

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ===== 設定 =====
DEBUG_ROUTER_RAW = True
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ===== State =====
class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    route: str
    user_text: str
    facts: Dict[str, str]     # 各ノードがここに成果を書き込む（time, weather など）

# ===== LLM / Tools =====
llm = ChatOllama(model="gpt-oss:20b", temperature=0)

@tool
def get_current_time() -> str:
    """Return the current time in %Y-%m-%d %H:%M:%S."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ===== ユーティリティ =====
def _last_human_text(state: State) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            if isinstance(m.content, str):
                return m.content
            parts = []
            for p in (getattr(m, "content", []) or []):
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
            return "".join(parts)
    return ""

def _print_messages(msgs):
    print("\n=== STATE: messages ===")
    for i, m in enumerate(msgs):
        role = "AI" if isinstance(m, AIMessage) else "Human" if isinstance(m, HumanMessage) else type(m).__name__
        nm = getattr(m, "name", None) or "-"
        txt = m.content if isinstance(m.content, str) else str(m.content)
        print(f"{i:02d} [{role}/{nm}] {txt}")
    print("=== END ===\n")

# ===== ルーター（LLM分類）=====
class RouteDecision(BaseModel):
    route: Literal["time", "weather", "both", "goodbye", "agent"]
    reason: str

def llm_router_node(state: State):
    text = _last_human_text(state)

    # 終了ワードだけはルールで早決め
    low = text.lower()
    if low in {"exit","bye"} or any(k in text for k in ["終了","さようなら"]):
        dec = RouteDecision(route="goodbye", reason="終了表現を検出")
    else:
        system = (
            "あなたは会話ルーターです。次のどれかに分類し、"
            "JSON（route, reason）のみを返してください。\n"
            "- time: 現在時刻・今何時\n"
            "- weather: 天気（晴れ/雨/傘/気温/湿度/予報 等）\n"
            "- both: time と weather の両方が必要\n"
            "- goodbye: 会話終了\n"
            "- agent: その他一般質問\n"
            "※『気分が晴れない』は weather ではなく agent。"
        )
        prompt = f"{system}\nユーザー発話: {text}\nJSONのみ。コードブロックや説明は禁止。"
        raw = llm.invoke(prompt)
        raw_text = raw.content if hasattr(raw, "content") else str(raw)
        if DEBUG_ROUTER_RAW:
            print(f"[DEBUG router raw] {raw_text}")
        try:
            dec = RouteDecision.model_validate_json(raw_text)
        except Exception:
            m = re.search(r"\{.*\}", raw_text, flags=re.S)
            if m:
                try:
                    dec = RouteDecision.model_validate_json(m.group(0))
                except Exception:
                    dec = RouteDecision(route="agent", reason="JSONパース失敗")
            else:
                dec = RouteDecision(route="agent", reason="JSON未検出")

    # user_text を state にセット（集約用）。facts は空なら初期化。
    return {
        "messages": [AIMessage(content=f"[route={dec.route}] {dec.reason}", name="router")],
        "route": dec.route,
        "user_text": text,
        "facts": (state.get("facts") or {}),
    }

# ===== 各処理ノード =====
def time_node(state: State):
    now = get_current_time.invoke({})
    facts = dict(state.get("facts") or {})
    facts["time"] = now
    return {
        "messages": [AIMessage(content=f"現在時刻は {now} です。", name="time")],
        "facts": facts,
    }

def weather_node(state: State):
    # ダミー（場所は扱わない）
    facts = dict(state.get("facts") or {})
    facts["weather"] = "晴れ"
    return {
        "messages": [AIMessage(content="今日は晴れの見込みです。（ダミー）", name="weather")],
        "facts": facts,
    }

# ===== 集約ノード（LLMで最終回答）=====
def aggregate_node(state: State):
    user = state.get("user_text", "") or _last_human_text(state)
    facts = state.get("facts") or {}

    # LLMへ渡すコンテキスト（誰が何を出したかを構造化）
    context_json = json.dumps(facts, ensure_ascii=False)

    system = (
        "あなたはアグリゲータです。以下の事実(facts)を最大限活用して、"
        "ユーザー質問に日本語で正確かつ簡潔に回答してください。\n"
        "- facts に無い情報は推測しない。\n"
        "- 不足がある場合は短く確認質問を返す（1問まで）。\n"
        "- 質問が facts だけで十分なら、そのまま結論を述べる。"
    )
    prompt = (
        f"[facts]: {context_json}\n"
        f"[question]: {user}\n"
        "最終回答だけを返してください。"
    )
    resp = llm.invoke(system + "\n\n" + prompt)
    content = resp.content if hasattr(resp, "content") else str(resp)
    return {"messages": [AIMessage(content=content, name="final")]}

def goodbye_node(state: State):
    return {"messages": [AIMessage(content="さようなら！またお会いしましょう。", name="goodbye")]}

# ===== グラフ構築 =====
builder = StateGraph(State)
builder.add_node("route", llm_router_node)
builder.add_node("time", time_node)
builder.add_node("weather", weather_node)
builder.add_node("aggregate", aggregate_node)
builder.add_node("goodbye", goodbye_node)

# START → ルーター
builder.add_edge(START, "route")

# ルーター結果で分岐（agent は facts なしのまま aggregate へ）
builder.add_conditional_edges(
    "route",
    lambda s: s["route"],
    {"time": "time", "weather": "weather", "both": "time", "goodbye": "goodbye", "agent": "aggregate"},
)

# both: time → weather → aggregate ／ それ以外: time/weather → aggregate
def time_next(state: State) -> str:
    return "weather" if state.get("route") == "both" else "aggregate"

builder.add_conditional_edges("time", time_next, {"weather": "weather", "aggregate": "aggregate"})
builder.add_edge("weather", "aggregate")

# 終了
builder.add_edge("aggregate", END)
builder.add_edge("goodbye", END)

graph = builder.compile()

# ===== CLI =====
def chat():
    print("こんにちは！何をお手伝いしましょうか？（終了は exit）")
    messages = []
    while True:
        user = input("あなた: ").strip()
        if not user:
            continue
        messages.append(HumanMessage(content=user, name="user"))

        result = graph.invoke({"messages": messages})
        messages = result["messages"]

        _print_messages(messages)

        # 今ターンの最後の AI を表示
        for m in reversed(messages):
            if isinstance(m, AIMessage):
                print(f"AI({getattr(m,'name','-')}): {m.content}")
                break

        if user.lower() == "exit":
            break

if __name__ == "__main__":
    chat()
