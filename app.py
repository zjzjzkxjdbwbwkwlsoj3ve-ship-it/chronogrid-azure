import os
import json
from datetime import datetime
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "tasks.json")

app = Flask(__name__, static_folder=BASE_DIR)


# --- File Handling Helpers ---
def init_storage():
    """Creates tasks.json if it does not exist yet."""
    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump([], f, indent=4)


def load_tasks_from_file():
    """Reads all tasks from tasks.json using standard file handling."""
    init_storage()
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, IOError):
        return []


def save_tasks_to_file(tasks):
    """Writes the updated task list back to tasks.json."""
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=4)


# --- NumPy Schedule & Expiration Engine ---
def filter_non_expired_tasks(tasks):
    """Uses NumPy datetime64 comparisons to prune expired tasks."""
    if not tasks:
        return []

    now_np = np.datetime64(datetime.now().strftime("%Y-%m-%dT%H:%M"))
    valid_tasks = []

    for task in tasks:
        expiry = task.get("expiry")
        if expiry:
            try:
                exp_np = np.datetime64(expiry)
                # Keep only if current time has not passed expiration
                if now_np <= exp_np:
                    valid_tasks.append(task)
            except ValueError:
                valid_tasks.append(task)
        else:
            valid_tasks.append(task)

    return valid_tasks


def get_numpy_month_map(tasks, year, month):
    """
    Uses NumPy date arrays (datetime64[D]) to calculate which tasks
    occur on each day of the requested year and month.
    """
    start_of_month = np.datetime64(f"{year:04d}-{month:02d}-01")
    if month == 12:
        next_month = np.datetime64(f"{year + 1:04d}-01-01")
    else:
        next_month = np.datetime64(f"{year:04d}-{month + 1:02d}-01")

    # Vectorized array of every date in the requested month
    month_days = np.arange(start_of_month, next_month, dtype="datetime64[D]")
    month_map = {str(day): [] for day in month_days}

    for task in tasks:
        t_start = np.datetime64(task["startDate"])
        unit = task.get("freqUnit", "once")
        interval = int(task.get("freqInterval", 1))
        expiry_str = task.get("expiry")
        t_exp = np.datetime64(expiry_str.split("T")[0]) if expiry_str else None

        # Filter month_days >= startDate
        valid_mask = month_days >= t_start
        if t_exp is not None:
            valid_mask = valid_mask & (month_days <= t_exp)

        candidate_days = month_days[valid_mask]
        if candidate_days.size == 0:
            continue

        if unit == "once":
            matched_days = candidate_days[candidate_days == t_start]
        elif unit == "hours":
            matched_days = candidate_days
        elif unit == "days":
            day_deltas = (candidate_days - t_start).astype(int)
            matched_days = candidate_days[day_deltas % interval == 0]
        elif unit == "weeks":
            day_deltas = (candidate_days - t_start).astype(int)
            matched_days = candidate_days[day_deltas % (interval * 7) == 0]
        elif unit == "months":
            start_dt = datetime.strptime(task["startDate"], "%Y-%m-%d")
            matched_days = [
                d for d in candidate_days
                if (int(str(d).split("-")[2]) == start_dt.day)
                and (((int(str(d).split("-")[0]) - start_dt.year) * 12
                      + (int(str(d).split("-")[1]) - start_dt.month)) % interval == 0)
            ]
        elif unit == "years":
            start_dt = datetime.strptime(task["startDate"], "%Y-%m-%d")
            matched_days = [
                d for d in candidate_days
                if (int(str(d).split("-")[1]) == start_dt.month)
                and (int(str(d).split("-")[2]) == start_dt.day)
                and ((int(str(d).split("-")[0]) - start_dt.year) % interval == 0)
            ]
        else:
            matched_days = []

        for d in matched_days:
            month_map[str(d)].append(task["id"])

    return month_map


# --- Flask Routes ---
@app.route("/")
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/api/tasks", methods=["GET"])
def get_tasks():
    tasks = load_tasks_from_file()
    active_tasks = filter_non_expired_tasks(tasks)
    # Persist cleaned list if any expired tasks were removed
    if len(active_tasks) != len(tasks):
        save_tasks_to_file(active_tasks)
    return jsonify(active_tasks), 200


@app.route("/api/tasks", methods=["POST"])
def add_task():
    payload = request.get_json(silent=True)
    if not payload or not payload.get("name", "").strip():
        return jsonify({"error": "Task name is required"}), 400

    tasks = load_tasks_from_file()

    new_task = {
        "id": payload.get("id", f"task_{int(datetime.now().timestamp() * 1000)}"),
        "name": payload["name"].strip(),
        "startDate": payload["startDate"],
        "time": payload.get("time") or None,
        "freqUnit": payload.get("freqUnit", "once"),
        "freqInterval": int(payload.get("freqInterval", 1)),
        "expiry": payload.get("expiry") or None,
    }

    tasks.append(new_task)
    save_tasks_to_file(tasks)
    return jsonify(new_task), 201


@app.route("/api/tasks/<task_id>", methods=["DELETE"])
def delete_task(task_id):
    tasks = load_tasks_from_file()
    updated_tasks = [t for t in tasks if t.get("id") != task_id]
    save_tasks_to_file(updated_tasks)
    return jsonify({"deleted": task_id}), 200


@app.route("/api/month-occurrences", methods=["GET"])
def month_occurrences():
    year = request.args.get("year", type=int)
    month = request.args.get("month", type=int)
    if not year or not month:
        return jsonify({"error": "year and month query params required"}), 400

    tasks = filter_non_expired_tasks(load_tasks_from_file())
    occurrence_map = get_numpy_month_map(tasks, year, month)
    return jsonify(occurrence_map), 200


if __name__ == "__main__":
    init_storage()
    # Runs on http://127.0.0.1:5000 and accessible over local Wi-Fi for mobile testing
    app.run(host="0.0.0.0", port=5000, debug=True)