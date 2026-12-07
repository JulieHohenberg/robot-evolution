"""API for racing trained controllers under Earth or Moon gravity."""

import os
from pathlib import Path
from threading import Lock
from typing import Literal

# The API runs the simulator without opening a desktop window.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from stable_baselines3 import PPO

from genetic_controller import WEIGHT_COUNT, motor_commands
from simulation import GRAVITY, RACE_STEPS, SEED, make_environment

ROOT = Path(__file__).resolve().parent
MAX_STEPS = RACE_STEPS
FRAME_INTERVAL = 10  # Record positions every 10 simulation steps.
race_lock = Lock()  # CARL changes shared physics settings while creating worlds.

# set up the server that runs races and returns the results
app = FastAPI(title="Gravity Evolution API")
app.mount("/static", StaticFiles(directory=ROOT / "ui"), name="static")  # serve files like css and javascript

# let a browser page hosted on another site call this api
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # accept requests from any site
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

ModelId = Literal["genetic-earth", "genetic-moon", "ppo-earth", "ppo-moon"]

@app.get("/", include_in_schema=False)
def home():
    """Show the race control screen."""
    return FileResponse(ROOT / "ui" / "index.html")

class RaceInput(BaseModel):
    """Choose the race environment and one to four different controllers."""

    planet: Literal["Earth", "Moon"]
    models: list[ModelId] = Field(min_length=1, max_length=4)
    seed: int = Field(default=SEED, ge=0, le=4294967295, strict=True)

    @model_validator(mode="after")
    def unique_models(self):
        """Avoid racing the same controller twice by mistake."""
        if len(set(self.models)) != len(self.models):
            raise ValueError("Choose each model only once.")
        return self

def model_path(model_id):
    """Find the saved model used for both local and deployed races."""
    extension = ".zip"
    if model_id.startswith("genetic-"):
        extension = ".npy"
    path = ROOT / "models" / f"{model_id}{extension}"
    return path if path.is_file() else None

def load_controller(model_id, path):
    """Load a trusted local controller for the race."""
    if model_id.startswith("ppo-"):
        return PPO.load(path, device="cpu")
    weights = np.load(path, allow_pickle=False)
    if weights.shape != (WEIGHT_COUNT,) or not np.isfinite(weights).all():
        raise ValueError("Invalid genetic controller weights")
    return weights

def snapshot(walker, step, start_x, action=None):
    """Save the body, joint angles, and motor commands for this step."""
    bodies = [walker.hull, *walker.legs]
    return {
        "step": step,
        "distance": round(float(walker.hull.position.x - start_x), 4),
        "speed_mps": round(abs(float(walker.hull.linearVelocity.x)), 4),
        "joint_angles": [round(float(joint.angle), 4) for joint in walker.joints],
        "motor_commands": [round(float(value), 4) for value in action] if action is not None else None,
        "body": [
            [[round(float(point[0]), 4), round(float(point[1]), 4)]
             for point in (body.transform * vertex for vertex in body.fixtures[0].shape.vertices)]
            for body in bodies
        ],
    }

def run_controller(planet, model_id, path, seed):
    """Run one controller on the same seeded course and record its movement."""
    controller = load_controller(model_id, path)
    return rollout(planet, model_id, controller, seed, replay=True) | {"model_file": str(path.relative_to(ROOT))}

def rollout(planet, model_id, controller, seed, *, replay=False, gait=None):
    """Measure a race, optionally recording animation frames."""
    environment = make_environment(planet)
    try:
        observation, _ = environment.reset(seed=seed)
        walker = environment.unwrapped
        start_x = float(walker.hull.position.x)  # measure distance from where the walker starts
        if replay:
            # take the top edge of each ground piece for the replay
            terrain = []
            for polygon, _ in walker.terrain_poly:
                for x, y in polygon[:1]:
                    terrain.append([round(float(x), 4), round(float(y), 4)])
            last_polygon, _ = walker.terrain_poly[-1]
            x, y = last_polygon[1]
            terrain.append([round(float(x), 4), round(float(y), 4)])
            frames = [snapshot(walker, 0, start_x)]
        reward_total = 0.0
        status = "time_limit"
        for step in range(1, MAX_STEPS + 1):
            if model_id.startswith("ppo-"):
                # use the preferred commands without the random choices used in training
                action, _ = controller.predict(observation["obs"], deterministic=True)
            else:
                action = motor_commands(observation, controller)
            observation, reward, terminated, truncated, _ = environment.step(action)
            reward_total += float(reward)
            if gait is not None:
                gait.append((float(walker.hull.position.x) - start_x,
                             [joint.angle for joint in walker.joints],
                             action.tolist(),
                             [walker.legs[index].ground_contact for index in (1, 3)]))  # the two lower legs sense ground contact
            # sketch every few steps and always include the last one
            if replay and (step % FRAME_INTERVAL == 0 or terminated or truncated or step == MAX_STEPS):
                frames.append(snapshot(walker, step, start_x, action))
            if terminated or truncated:
                if terminated:
                    # the simulator ends the attempt after either a finish or a fall
                    status = "fell" if walker.game_over or walker.hull.position.x < 0 else "finished"
                break
        return {
            "model": model_id,
            "status": status,
            "steps": step,
            "time_seconds": round(step / 50, 2),
            "distance": round(float(walker.hull.position.x - start_x), 4),
            "reward": round(reward_total, 4),
            **({"terrain": terrain, "frames": frames} if replay else {}),
        }
    finally:
        environment.close()

@app.get("/models")
def list_models():
    """List the four controllers and whether their saved files are available."""
    models = []
    for model_id in ("genetic-earth", "genetic-moon", "ppo-earth", "ppo-moon"):
        path = model_path(model_id)
        models.append({"id": model_id, "available": path is not None,
                       "file": str(path.relative_to(ROOT)) if path else None})
    return {"models": models}

@app.post("/race")
def race(input: RaceInput):
    """Race the selected controllers and return results and replay frames."""
    paths = {model_id: model_path(model_id) for model_id in input.models}
    missing = [model_id for model_id, path in paths.items() if path is None]
    if missing:
        raise HTTPException(status_code=404, detail=f"Saved model not found: {', '.join(missing)}")
    if not race_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A race is already running. Try again shortly.")
    try:
        racers = [run_controller(input.planet, model_id, paths[model_id], input.seed) for model_id in input.models]
    finally:
        race_lock.release()
    return {"planet": input.planet, "gravity": GRAVITY[input.planet], "seed": input.seed,
            "steps_per_second": 50, "frame_interval": FRAME_INTERVAL,
            "winners": race_winners(racers),
            "racers": racers}

def race_winners(racers):
    """Rank finishers by time, or rank all racers by distance if nobody finishes."""
    finishers = [racer for racer in racers if racer["status"] == "finished"]
    if finishers:
        first_step = min(racer["steps"] for racer in finishers)
        return [racer["model"] for racer in finishers if racer["steps"] == first_step]
    furthest = max(racer["distance"] for racer in racers)
    return [racer["model"] for racer in racers if racer["distance"] == furthest]
