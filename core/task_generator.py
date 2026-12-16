import random
from typing import List

from core.config import NUM_TASKS, NUM_AGENTS, CAPABILITIES, TASK_MODE
from core.models import Task


def _make_task(task_id: int, source: int, cap: str, rng: random.Random) -> Task:
    priority        = rng.uniform(0.5, 1.0)
    deadline_factor = 1.0 + (1.0 - priority) * 0.8
    return Task(
        task_id             = task_id,
        source              = source,
        required_capability = cap,
        priority            = priority,
        deadline            = deadline_factor,
    )


def generate_tasks(
    num_tasks: int = NUM_TASKS,
    seed: int = 42,
    num_agents: int = None,
    mode: str = None,
) -> List[Task]:
    rng      = random.Random(seed)
    n_agents = num_agents if num_agents is not None else NUM_AGENTS
    mode     = mode or TASK_MODE

    if mode == "exhaustive":
        tasks, tid = [], 0
        for source in range(n_agents):
            for cap in CAPABILITIES:
                tasks.append(_make_task(tid, source, cap, rng))
                tid += 1
        rng.shuffle(tasks)
        return tasks

    tasks = []
    for task_id in range(num_tasks):
        source = rng.randint(0, n_agents - 1)
        cap    = rng.choice(CAPABILITIES)
        tasks.append(_make_task(task_id, source, cap, rng))
    return tasks