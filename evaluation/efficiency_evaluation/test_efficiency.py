 
import sys
import json
import threading
import psutil
import pandas as pd

from pathlib import Path
from time import perf_counter
from unittest.mock import patch

# File paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent
DATA_DIR = BASE_DIR.parent / "data"

# Import existing CalmScan backend
sys.path.insert(0, str(PROJECT_DIR / "backend"))

import app as backend

print("BART device:", backend.classifier.device)

# Store efficiency measurements
measurements = {}

# Retain original functions
original_classifier = backend.detect_health_anxiety
original_post = backend.requests.post


# Measure BART classification
def timed_classifier(*args, **kwargs):

    start = perf_counter()

    result = original_classifier(*args, **kwargs)

    measurements["classification_time_s"] = (
        perf_counter() - start
    )

    return result


# Measure Qwen response generation
def timed_generation(*args, **kwargs):

    start = perf_counter()

    response = original_post(*args, **kwargs)

    measurements["generation_time_s"] = (
        perf_counter() - start
    )

    if response.ok:

        result = response.json()

        measurements["qwen_prompt_tokens"] = (
            result.get("prompt_eval_count")
        )

        measurements["qwen_output_tokens"] = (
            result.get("eval_count")
        )

        for key in [
            "load_duration",
            "prompt_eval_duration",
            "eval_duration"
        ]:
            if key in result:
                measurements[key + "_s"] = (
                    result[key] / 1e9
                )

    return response


# Identify Ollama processes dynamically
def get_ollama_processes():

    processes = {}

    for process in psutil.process_iter(["name"]):

        try:
            name = process.info["name"] or ""

            if Path(name).name.lower() == "ollama":

                processes[process.pid] = process

                for child in process.children(recursive=True):
                    processes[child.pid] = child

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not processes:
        raise RuntimeError("No Ollama processes found.")

    return list(processes.values())


# Calculate cumulative CPU time
def get_cpu_time(processes):

    total = 0

    for process in processes:
        times = process.cpu_times()
        total += times.user + times.system

    return total


# Calculate resident memory in MiB
def get_memory(processes):

    return sum(
        process.memory_info().rss
        for process in processes
    ) / (1024 ** 2)


# Monitor CPU and memory during a request
def monitor_request(client, message):

    python_processes = [psutil.Process()]
    ollama_processes = get_ollama_processes()

    print("\nMonitoring Ollama PIDs:",
          [p.pid for p in ollama_processes])

    peak = {
        "python_memory_mib": 0,
        "ollama_memory_mib": 0,
        "combined_memory_mib": 0
    }

    stop_event = threading.Event()
    monitor_errors = []

    def sample_memory():

        python_memory = get_memory(python_processes)
        ollama_memory = get_memory(ollama_processes)

        peak["python_memory_mib"] = max(
            peak["python_memory_mib"],
            python_memory
        )

        peak["ollama_memory_mib"] = max(
            peak["ollama_memory_mib"],
            ollama_memory
        )

        peak["combined_memory_mib"] = max(
            peak["combined_memory_mib"],
            python_memory + ollama_memory
        )

    def monitor():

        while not stop_event.is_set():

            try:
                sample_memory()

            except psutil.Error as error:
                monitor_errors.append(str(error))
                break

            stop_event.wait(0.1)

    # Initial measurements
    sample_memory()

    python_cpu_start = get_cpu_time(python_processes)
    ollama_cpu_start = get_cpu_time(ollama_processes)

    monitor_thread = threading.Thread(
        target=monitor,
        daemon=True
    )

    monitor_thread.start()

    try:

        start = perf_counter()

        response = client.post(
            "/chat",
            json={"message": message}
        )

        elapsed = perf_counter() - start

        python_cpu_end = get_cpu_time(python_processes)
        ollama_cpu_end = get_cpu_time(ollama_processes)

    finally:

        stop_event.set()
        monitor_thread.join()

    if monitor_errors:
        raise RuntimeError(monitor_errors)

    # Ensure Ollama processes did not change during testing
    initial_pids = {p.pid for p in ollama_processes}
    final_pids = {p.pid for p in get_ollama_processes()}

    if initial_pids != final_pids:
        raise RuntimeError(
            "Ollama processes changed during testing."
        )

    sample_memory()

    # Mean CPU utilization
    python_cpu = (
        (python_cpu_end - python_cpu_start)
        / elapsed * 100
    )

    ollama_cpu = (
        (ollama_cpu_end - ollama_cpu_start)
        / elapsed * 100
    )

    resource_results = {
        "total_execution_time_s": elapsed,

        "python_mean_cpu_percent": python_cpu,
        "ollama_mean_cpu_percent": ollama_cpu,

        "combined_mean_cpu_percent":
            python_cpu + ollama_cpu,

        "python_peak_rss_mib":
            peak["python_memory_mib"],

        "ollama_peak_rss_mib":
            peak["ollama_memory_mib"],

        "combined_peak_rss_mib":
            peak["combined_memory_mib"]
    }

    return response, resource_results



# Load efficiency dataset
df = pd.read_csv(DATA_DIR / "samples" / "efficiency_posts.csv")

# Randomize testing order reproducibly
df = df.sample(frac=1, random_state=46).reset_index(drop=True)

# Create results directory
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = RESULTS_DIR / "efficiency_results.csv"

results = []

# Use existing Flask application
client = backend.app.test_client()

# Temporarily wrap backend functions
with patch.object(
    backend, "detect_health_anxiety", timed_classifier
), patch.object(
    backend.requests, "post", timed_generation
):

    # Warm-up request (excluded from results)
    print("\nWarming up models...")

    warmup = client.post(
        "/chat",
        json={
            "message": "What are common causes of headaches?"
        }
    )

    if warmup.status_code != 200:
        raise RuntimeError(warmup.get_json())

    # Evaluate all 30 posts
    for index, post in df.iterrows():

        measurements.clear()

        print(f"\nTesting post {index + 1}/{len(df)}")
        print("Post ID:", post["id"])
        print("Length group:", post["length_group"])
        print("Characters:", post["char_count"])

        row = {
            "id": post["id"],
            "length_group": post["length_group"],
            "char_count": post["char_count"],
            "llm_label": post["llm_label"],
            "original_bart_label": post["bart_label"]
        }

        try:

            response, resource_results = monitor_request(
                client,
                post["text"]
            )

            measurements.update(resource_results)

            if response.status_code != 200:
                raise RuntimeError(response.get_json())

            result = response.get_json()

            prediction = result["classification"]

            # Maintain consistent label terminology
            if prediction == "health_anxiety":
                prediction = "health_related_worry"

            row.update({
                "bart_label": prediction,
                "response": result["response"],
                **measurements,
                "error": None
            })

            print("Classification:", prediction)

            print(
                "Total execution time:",
                round(measurements["total_execution_time_s"], 3),
                "seconds"
            )

        except Exception as error:

            row.update({
                "error": str(error)
            })

            print("Error:", error)

        results.append(row)

        # Save results after every post
        pd.DataFrame(results).to_csv(
            OUTPUT_PATH,
            index=False
        )

# Final summary
results_df = pd.DataFrame(results)

print("\nEfficiency evaluation complete!")
print("Total posts:", len(results_df))
print("Successful:", results_df["error"].isna().sum())
print("Failed:", results_df["error"].notna().sum())
print("Results saved to:", OUTPUT_PATH)
