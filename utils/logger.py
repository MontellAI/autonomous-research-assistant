from typing import List, Dict
from datetime import datetime


class ExecutionLogger:
    """
    Logs each agent step for the live execution trace view.
    Stores type, title, detail, result, and timing per step.
    """

    def __init__(self):
        self.steps: List[Dict] = []
        self.start_time = datetime.now()

    def add(self, num: int, step_type: str, title: str, detail: str, result: str, duration: float):
        self.steps.append({
            "num": num,
            "type": step_type,
            "title": title,
            "detail": detail,
            "result": result,
            "duration": duration,
            "timestamp": datetime.now().isoformat()
        })

    def summary(self) -> Dict:
        total_time = sum(s["duration"] for s in self.steps)
        return {
            "total_steps": len(self.steps),
            "total_time": round(total_time, 1),
            "steps": self.steps
        }

    def to_markdown(self) -> str:
        lines = [f"# Execution Trace — {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}\n"]
        for step in self.steps:
            lines.append(f"## Step {step['num']}: {step['title']} ({step['duration']}s)")
            lines.append(f"- **Detail:** {step['detail']}")
            lines.append(f"- **Result:** {step['result']}\n")
        return "\n".join(lines)
