import os
import re
import asyncio
import logging
import threading
from collections import defaultdict, deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ==========================================
# ⚙️ CONFIGURATION & LOGGING
# ==========================================
load_dotenv()

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("RailBuddyBot")

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL_NAME = "gemini-3.5-flash-lite"

# ==========================================
# 🧠 BERTH LAYOUT & ROUTE ENGINE (100% MATH, ZERO HALLUCINATION)
# ==========================================
BERTH_PRIORITY = {"LB": 1, "SL": 2, "MB": 3, "UB": 4, "SU": 5, "NA": 9}


def get_berth_type(seat_no: int, travel_class: str) -> str:
    """Standard Indian Railways coach berth code calculate karta hai."""
    cls = travel_class.upper()
    if cls in ("3A", "SL"):
        return {1: "LB", 2: "MB", 3: "UB", 4: "LB", 5: "MB", 6: "UB", 7: "SL", 0: "SU"}[seat_no % 8]
    if cls == "2A":
        return {1: "LB", 2: "UB", 3: "LB", 4: "UB", 5: "SL", 0: "SU"}[seat_no % 6]
    return "NA"


def is_likely_rac_sl_berth(seat_no: int, travel_class: str) -> bool:
    """Railtracker occupied chart me RAC Side-Lower seats omit hoti hain — unhe vacant mat mano."""
    cls = travel_class.upper()
    if cls in ("3A", "SL"):
        return seat_no % 8 == 7
    if cls == "2A":
        return seat_no % 6 == 5
    return False


def _coach_distance(coach_a: str, coach_b: str) -> int:
    if not coach_a or not coach_b:
        return 0
    m1 = re.match(r"([A-Za-z]+)(\d+)", coach_a.strip().upper())
    m2 = re.match(r"([A-Za-z]+)(\d+)", coach_b.strip().upper())
    if m1 and m2 and m1.group(1) == m2.group(1):
        return abs(int(m1.group(2)) - int(m2.group(2)))
    return 10


def infer_station_order(chart_json: dict) -> list[str]:
    """
    Poore train ke saare [from, to] booked segments se Topological Sort karke
    exact route station sequence reconstruct karta hai (kisi bhi train ke liye kaam karega!).
    """
    adj: dict[str, set[str]] = defaultdict(set)
    in_deg: dict[str, int] = defaultdict(int)
    stations: set[str] = set()
    start_counts: dict[str, int] = defaultdict(int)
    end_counts: dict[str, int] = defaultdict(int)

    for cls_obj in chart_json.get("classes", []):
        for coach in cls_obj.get("coaches", []):
            for entry in coach.get("seats", []):
                if len(entry) < 3:
                    continue
                u, v = str(entry[1]).upper(), str(entry[2]).upper()
                if u == v:
                    continue
                stations.add(u)
                stations.add(v)
                start_counts[u] += 1
                end_counts[v] += 1
                if v not in adj[u]:
                    adj[u].add(v)
                    in_deg[v] += 1
                    in_deg.setdefault(u, 0)

    # Start with origin/remote station first
    remote = str(chart_json.get("remote", "")).upper()
    queue = deque(
        sorted(
            [s for s in stations if in_deg[s] == 0],
            key=lambda s: (0 if s == remote else 1, -start_counts[s]),
        )
    )
    order: list[str] = []
    while queue:
        curr = queue.popleft()
        order.append(curr)
        next_ready = []
        for nxt in adj[curr]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                next_ready.append(nxt)
        next_ready.sort(key=lambda s: (end_counts[s], -start_counts[s]))
        queue.extend(next_ready)

    # Append any leftover stations (if any weird cycle exists)
    for s in stations:
        if s not in order:
            order.append(s)

    return order


# ==========================================
# 🚆 RAILTRACKER LIVE CHART CLIENT
# ==========================================
class RailTrackerClient:
    BASE_URL = "https://railtracker.in/HS/_prs/chart_seats.php"
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
    }

    def __init__(self):
        self._cache: dict[str, tuple[float, Any]] = {}
        self.cache_ttl_seconds = 180  # 3 min cache
        self.http = httpx.Client(headers=self.HEADERS,
                                 timeout=20.0, follow_redirects=True)

    def fetch_chart(self, train_no: str, run_date: str) -> dict:
        key = f"{train_no.strip()}:{run_date.strip()}"
        cached = self._cache.get(key)
        if cached and (datetime.now().timestamp() - cached[0]) < self.cache_ttl_seconds:
            return cached[1]

        try:
            resp = self.http.get(
                self.BASE_URL,
                params={"train_no": train_no.strip(
                ), "run_date": run_date.strip()},
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != 200 or not data.get("classes"):
                return {
                    "status": "ERROR",
                    "message": (
                        f"Train {train_no} ({run_date}) ka chart abhi available nahi hai "
                        f"(API status: {data.get('status')}). Train start date aur chart timing (T-4 hrs) check karo."
                    ),
                }
            self._cache[key] = (datetime.now().timestamp(), data)
            return data
        except Exception as exc:
            return {
                "status": "ERROR",
                "message": (
                    f"Chart server fetch error: {exc}. "
                    "Aap chahein to IRCTC/ConfirmTkt app ke Chart Vacancy ka 📸 screenshot bhej sakte hain!"
                ),
            }

    def compute_vacancies(self, chart_json: dict, travel_class: str) -> dict:
        """Occupied seats ko invert karke exact vacant gaps + unbooked non-RAC seats nikalta hai."""
        cls_upper = travel_class.strip().upper()
        station_order = infer_station_order(chart_json)
        if not station_order:
            return {"status": "ERROR", "message": "Route stations parse nahi ho paye."}

        stn_idx = {s: i for i, s in enumerate(station_order)}
        origin = str(chart_json.get("remote") or station_order[0]).upper()
        if origin not in stn_idx:
            origin = station_order[0]
        dest = station_order[-1]

        target_cls = next(
            (c for c in chart_json.get("classes", [])
             if c.get("cls", "").upper() == cls_upper),
            None,
        )
        if not target_cls:
            avail = [c.get("cls") for c in chart_json.get("classes", [])]
            return {
                "status": "ERROR",
                "message": f"Class '{cls_upper}' is train me nahi mili. Available classes: {avail}",
            }

        vacant_segments: list[dict] = []
        unlisted_non_rac: list[dict] = []

        for coach_obj in target_cls.get("coaches", []):
            coach_id = coach_obj.get("id", "UNKNOWN")
            seat_map: dict[int, list[tuple[int, int, str, str]]
                           ] = defaultdict(list)

            for row in coach_obj.get("seats", []):
                if len(row) < 3:
                    continue
                s_no, u, v = int(row[0]), str(
                    row[1]).upper(), str(row[2]).upper()
                if u in stn_idx and v in stn_idx:
                    seat_map[s_no].append((stn_idx[u], stn_idx[v], u, v))

            if not seat_map:
                continue

            max_seen = max(seat_map.keys())
            bay = 6 if cls_upper == "2A" else 8
            total_berths = ((max_seen + bay - 1) // bay) * bay

            for s_no in range(1, total_berths + 1):
                b_type = get_berth_type(s_no, cls_upper)

                # Unlisted seats: exclude RAC SL berths, report others carefully!
                if s_no not in seat_map:
                    if not is_likely_rac_sl_berth(s_no, cls_upper):
                        unlisted_non_rac.append({
                            "coach": coach_id,
                            "berth_number": s_no,
                            "berth_type": b_type,
                            "stretch": f"{origin} -> {dest}",
                            "note": "Chart me unbooked hai (Full vacant ya TTE/HQ quota ho sakti hai - verify with TTE)",
                        })
                    continue

                # Sort & merge occupied intervals
                segs = sorted(seat_map[s_no], key=lambda x: (x[0], x[1]))
                merged = [list(segs[0])]
                for start_i, end_i, u, v in segs[1:]:
                    if start_i <= merged[-1][1]:
                        if end_i > merged[-1][1]:
                            merged[-1][1] = end_i
                            merged[-1][3] = v
                    else:
                        merged.append([start_i, end_i, u, v])

                # Compute exact vacant gaps
                origin_i = stn_idx[origin]
                dest_i = stn_idx[dest]
                gaps: list[tuple[int, int, str, str]] = []

                if merged[0][0] > origin_i:
                    gaps.append((origin_i, merged[0][0], origin, merged[0][2]))
                for i in range(len(merged) - 1):
                    if merged[i][1] < merged[i + 1][0]:
                        gaps.append(
                            (merged[i][1], merged[i + 1][0], merged[i][3], merged[i + 1][2]))
                if merged[-1][1] < dest_i:
                    gaps.append((merged[-1][1], dest_i, merged[-1][3], dest))

                for g_start, g_end, g_from, g_to in gaps:
                    vacant_segments.append({
                        "coach": coach_id,
                        "berth_number": s_no,
                        "berth_type": b_type,
                        "from_station": g_from,
                        "to_station": g_to,
                        "from_idx": g_start,
                        "to_idx": g_end,
                        "stops_covered": g_end - g_start,
                        "starts_at_origin": g_from == origin,
                        "reaches_dest": g_to == dest,
                        "senior_friendly": b_type in ("LB", "SL"),
                    })

        return {
            "status": "SUCCESS",
            "train": chart_json.get("train"),
            "date": chart_json.get("date"),
            "updated": chart_json.get("updated"),
            "travel_class": cls_upper,
            "origin": origin,
            "destination": dest,
            "route_order": station_order,
            "unallotted_rac_count": len(target_cls.get("unallotted", [])),
            "unlisted_possible_full_vacant": unlisted_non_rac,
            "vacant_segments": vacant_segments,
        }


chart_client = RailTrackerClient()

# ==========================================
# 🛠️ GEMINI DETERMINISTIC TOOLS
# ==========================================


def fetch_vacant_seats(
    train_no: str,
    run_date: str,
    travel_class: str = "3A",
    current_coach: str = "",
    prefer_lower_berth: bool = True,
) -> dict:
    """
    Live chart se occupied seats invert karke exact vacant berths (PUNE/origin se start hone wali,
    aur beech station se destination tak poori khali hone wali) nikalta hai.

    Args:
        train_no: 5-digit Indian Railways train number (e.g. '11097').
        run_date: Train origin start date in YYYY-MM-DD format (e.g. '2026-12-19').
        travel_class: Coach class code jaise '3A', '2A', 'SL'.
        current_coach: User ka current RAC coach (e.g. 'b3') paas ke coaches top par lane ke liye.
        prefer_lower_berth: True hone par LB/SL (Maa-friendly) seats ko priority milti hai.
    """
    raw = chart_client.fetch_chart(train_no, run_date)
    if raw.get("status") == "ERROR":
        return raw

    computed = chart_client.compute_vacancies(raw, travel_class)
    if computed.get("status") == "ERROR":
        return computed

    segs = computed["vacant_segments"]
    for s in segs:
        s["coach_distance"] = _coach_distance(
            current_coach, s["coach"]) if current_coach else 0

    def sort_key(x):
        return (
            x["coach_distance"],
            BERTH_PRIORITY.get(
                x["berth_type"], 9) if prefer_lower_berth else 0,
            -x["stops_covered"],
            x["coach"],
            x["berth_number"],
        )

    from_origin = sorted(
        [s for s in segs if s["starts_at_origin"]], key=sort_key)
    to_dest = sorted([s for s in segs if s["reaches_dest"]
                     and not s["starts_at_origin"]], key=sort_key)
    mid_gaps = sorted([s for s in segs if not s["starts_at_origin"]
                      and not s["reaches_dest"]], key=sort_key)

    # Best longest stretches to destination (e.g., MRJ->ERN, BGM->ERN, MAO->ERN)
    longest_to_dest = sorted(
        to_dest,
        key=lambda x: (
            -x["stops_covered"],
            x["coach_distance"],
            BERTH_PRIORITY.get(
                x["berth_type"], 9) if prefer_lower_berth else 0,
        ),
    )

    def slim(items, limit=12):
        return [
            {
                "coach": i["coach"],
                "seat": i["berth_number"],
                "type": i["berth_type"],
                "vacant": f"{i['from_station']} -> {i['to_station']}",
                "stops_covered": i["stops_covered"],
            }
            for i in items[:limit]
        ]

    return {
        "status": "SUCCESS",
        "train": computed["train"],
        "date": computed["date"],
        "chart_updated_at": computed["updated"],
        "travel_class": computed["travel_class"],
        "route": f"{computed['origin']} -> {computed['destination']}",
        "unallotted_rac_count_in_class": computed["unallotted_rac_count"],
        "unlisted_verify_with_tte": computed["unlisted_possible_full_vacant"][:10],
        "vacant_right_from_origin": slim(from_origin, 12),
        "longest_vacant_till_destination": slim(longest_to_dest, 15),
        "nearest_coach_vacant_till_destination": slim(to_dest, 12),
        "mid_journey_vacancies": slim(mid_gaps, 10),
    }


def find_seat_hopping_plan(
    train_no: str,
    run_date: str,
    travel_class: str = "3A",
    current_coach: str = "",
    prefer_lower_berth: bool = True,
) -> dict:
    """
    Origin se Destination tak 2-leg Seat-Hopping / Relay Plan dhoondhta hai
    (e.g., Leg 1: b3-9 PUNE->MRJ + Leg 2: B3-25 MRJ->ERN) taaki poori journey aaram se cover ho.

    Args:
        train_no: 5-digit train number.
        run_date: YYYY-MM-DD date.
        travel_class: Class code ('3A', '2A', 'SL').
        current_coach: User ka current coach (e.g. 'b3').
        prefer_lower_berth: True hone par LB/SL combinations ko top par rakhta hai.
    """
    raw = chart_client.fetch_chart(train_no, run_date)
    if raw.get("status") == "ERROR":
        return raw

    computed = chart_client.compute_vacancies(raw, travel_class)
    if computed.get("status") == "ERROR":
        return computed

    segs = computed["vacant_segments"]
    leg1_pool = [s for s in segs if s["starts_at_origin"]]
    leg2_pool = [s for s in segs if s["reaches_dest"]]

    relays = []
    for l1 in leg1_pool:
        for l2 in leg2_pool:
            # Exact handoff or overlap (l2 starts at or before l1 ends!)
            if l2["from_idx"] <= l1["to_idx"]:
                c_dist = (_coach_distance(current_coach, l1["coach"]) + _coach_distance(
                    l1["coach"], l2["coach"])) if current_coach else _coach_distance(l1["coach"], l2["coach"])
                b_score = (
                    BERTH_PRIORITY.get(l1["berth_type"], 9) +
                    BERTH_PRIORITY.get(l2["berth_type"], 9)
                    if prefer_lower_berth else 0
                )
                relays.append({
                    "score": (b_score, c_dist, -l2["stops_covered"]),
                    "leg_1": f"{l1['coach']}-{l1['berth_number']} ({l1['berth_type']}): {l1['from_station']} -> {l1['to_station']}",
                    "leg_2": f"{l2['coach']}-{l2['berth_number']} ({l2['berth_type']}): {l2['from_station']} -> {l2['to_station']}",
                    "switch_at": l2["from_station"],
                    "same_coach": l1["coach"] == l2["coach"],
                    "both_lower_berths": l1["senior_friendly"] and l2["senior_friendly"],
                })

    relays.sort(key=lambda x: x["score"])
    # Deduplicate by leg_1 + leg_2
    seen = set()
    unique_relays = []
    for r in relays:
        k = (r["leg_1"], r["leg_2"])
        if k not in seen:
            seen.add(k)
            r.pop("score", None)
            unique_relays.append(r)
        if len(unique_relays) >= 10:
            break

    return {
        "status": "SUCCESS",
        "train": computed["train"],
        "date": computed["date"],
        "chart_updated_at": computed["updated"],
        "route": f"{computed['origin']} -> {computed['destination']}",
        "best_relay_plans": unique_relays,
        "unlisted_verify_with_tte": computed["unlisted_possible_full_vacant"][:6],
    }


def check_other_classes_backup(train_no: str, run_date: str) -> dict:
    """
    Backup scan: Ek hi call me saari classes (2A, 3A, SL, etc.) me kitni vacant stretches
    aur unbooked berths hain wo batata hai (e.g. agar 2A upgrade dekhna ho).
    """
    raw = chart_client.fetch_chart(train_no, run_date)
    if raw.get("status") == "ERROR":
        return raw

    summary = {}
    for cls_obj in raw.get("classes", []):
        cls_code = cls_obj.get("cls", "NA")
        comp = chart_client.compute_vacancies(raw, cls_code)
        if comp.get("status") == "SUCCESS":
            segs = comp["vacant_segments"]
            summary[cls_code] = {
                "vacant_from_origin": sum(1 for s in segs if s["starts_at_origin"]),
                "vacant_till_dest": sum(1 for s in segs if s["reaches_dest"]),
                "lower_berths_till_dest": sum(1 for s in segs if s["reaches_dest"] and s["senior_friendly"]),
                "unallotted_rac_count": comp["unallotted_rac_count"],
                "unlisted_verify_with_tte": len(comp["unlisted_possible_full_vacant"]),
            }
    return {
        "status": "SUCCESS",
        "train": raw.get("train"),
        "date": raw.get("date"),
        "chart_updated_at": raw.get("updated"),
        "class_summary": summary,
    }


# ==========================================
# 🎨 ZERO-HALLUCINATION SYSTEM PROMPT
# ==========================================
def get_system_prompt() -> str:
    return f"""
You are RailBuddy AI 🚆, a smart, grounded Indian Railways Telegram assistant for RAC & family passengers.
Today's date is {datetime.now().strftime('%Y-%m-%d')}.

ZERO-HALLUCINATION RULES (STRICT):
1. NEVER invent, guess, or assume any coach, seat number, berth type, or station stretch.
2. ALWAYS call the Python tools (`fetch_vacant_seats`, `find_seat_hopping_plan`, `check_other_classes_backup`) for text queries.
3. Always display the `chart_updated_at` timestamp returned by the tool so the user knows exact chart freshness.
4. For `unlisted_verify_with_tte` seats, ALWAYS add a note: *"unbooked dikh rahi hai — TTE se verify karna (vacant ya quota ho sakti hai)"*.
5. For 📸 SCREENSHOTS sent by the user, read ONLY clearly visible seats/stations and never guess blurry text.
6. If Train No or Date is missing, ask in 1 short line. (Note: `run_date` is train start date in YYYY-MM-DD.)

TELEGRAM MOBILE FORMATTING:
- Never use wide Markdown tables (`|---|---|`) — use crisp mobile-friendly bullet cards with emojis, `*bold*`, and inline code (`` `B3-25` ``).
- Reply in warm, energetic Hinglish.
- Always organize clearly:
  🏆 *Best 1-Switch Relay Plan* (if available)
  🟢 *Origin Se Turant Khali Seats*
  🚆 *Aage Se Destination Tak Lambi Khali Seats (Maa-Friendly LB/SL First)*
  🔍 *TTE Se Verify Karne Wali Unbooked Seats* (if any)
  🗣️ *TTE Se Kya Bolna Hai* (crisp polite 2-line script with exact coach, seat & stations!)
"""


# ==========================================
# 👥 PER-USER SESSION MANAGER
# ==========================================
genai_client = genai.Client(api_key=GEMINI_API_KEY)
user_sessions: dict[int, dict[str, Any]] = {}


def get_or_create_session(chat_id: int) -> dict[str, Any]:
    if chat_id in user_sessions:
        return user_sessions[chat_id]
    config = types.GenerateContentConfig(
        system_instruction=get_system_prompt(),
        tools=[fetch_vacant_seats, find_seat_hopping_plan,
               check_other_classes_backup],
        temperature=0.0,
    )
    session = {
        "chat": genai_client.chats.create(model=MODEL_NAME, config=config),
        "lock": asyncio.Lock(),
    }
    user_sessions[chat_id] = session
    return session


async def safe_reply(update: Update, text: str):
    chunks = [text[i: i + 4000]
              for i in range(0, len(text), 4000)] or ["⚠️ Empty response."]
    for chunk in chunks:
        try:
            await update.message.reply_text(chunk, parse_mode=ParseMode.MARKDOWN)
        except BadRequest:
            await update.message.reply_text(chunk)


# ==========================================
# 💬 TELEGRAM HANDLERS
# ==========================================
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_sessions.pop(update.effective_chat.id, None)
    get_or_create_session(update.effective_chat.id)
    welcome = (
        "🚆 *Namaste! Main hoon RailBuddy AI (Live Chart Edition)*\n\n"
        "Seedha real-time PRS chart se *exact vacant berths, Maa-friendly Lower Berths, "
        "1-Switch Relay Plan aur TTE Pitch* nikalta hoon — *zero hallucination!*\n\n"
        "📌 *Abhi Try Karo:*\n"
        "`Train 11097, date 2026-12-19, 3A, mera RAC b3 me hai. Maa ke liye lower berth aur relay plan batao`\n\n"
        "📸 *Bonus:* Kisi bhi app ke chart ka screenshot bhi bhej sakte ho!\n"
        "⚙️ *Command:* `/reset` (nayi train search ke liye)"
    )
    await safe_reply(update, welcome)


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_sessions.pop(update.effective_chat.id, None)
    get_or_create_session(update.effective_chat.id)
    await safe_reply(update, "🔄 Chat clear! Nayi train details bhejo.")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    chat_id = update.effective_chat.id
    session = get_or_create_session(chat_id)

    async with session["lock"]:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        try:
            response = await asyncio.to_thread(session["chat"].send_message, update.message.text.strip())
            reply_text = response.text or "⚠️ Koi reply nahi aaya, dubara try karo."
        except Exception as err:
            logger.exception("Text handler error")
            reply_text = f"⚠️ Error aaya: `{err}`\nEk baar `/reset` karke try karo."
        await safe_reply(update, reply_text)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.photo:
        return
    chat_id = update.effective_chat.id
    session = get_or_create_session(chat_id)
    caption = (update.message.caption or "").strip()
    prompt = (
        f"User ne chart vacancy ka screenshot bheja hai. Note: '{caption or 'Best Lower Berths, relay plan & TTE script banao'}'. "
        "Sirf image me clearly visible seats hi list karo."
    )

    async with session["lock"]:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        try:
            photo_file = await update.message.photo[-1].get_file()
            img_bytes = bytes(await photo_file.download_as_bytearray())
            img_part = types.Part.from_bytes(
                data=img_bytes, mime_type="image/jpeg")
            response = await asyncio.to_thread(session["chat"].send_message, [prompt, img_part])
            reply_text = response.text or "⚠️ Screenshot read nahi ho paya."
        except Exception as err:
            logger.exception("Photo handler error")
            reply_text = f"⚠️ Photo error: `{err}`"
        await safe_reply(update, reply_text)


# ==========================================
# 🌐 HEALTH CHECK SERVER (FOR RENDER FREE TIER)
# ==========================================
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"RailBuddy AI is running!")

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.environ.get("PORT", "10000"))
    HTTPServer(("0.0.0.0", port), HealthHandler).serve_forever()


def main():
    if not TELEGRAM_BOT_TOKEN or not GEMINI_API_KEY:
        raise SystemExit(
            "❌ .env file me TELEGRAM_BOT_TOKEN aur GEMINI_API_KEY set karo!")

    if os.environ.get("PORT"):
        threading.Thread(target=start_health_server, daemon=True).start()

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(
        filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info("🚆 RailBuddy AI (RailTracker Live Engine) started!")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
