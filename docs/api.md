# Race API

The API uses [FastAPI](https://github.com/fastapi/fastapi). [app.py](../app.py) accepts JSON requests and returns JSON results. It runs races without opening a desktop window.

Start it from the project folder:

```bash
uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to try the endpoints. `GET /models` lists the four controllers and shows which saved files are available. The app uses locally trained controllers when available: `controller-earth.npy` and `controller-moon.npy` for genetic models, and the latest `final-model.zip` in `runs/` for PPO. Otherwise, it uses the copies in `models/`.

`POST /race` accepts a planet and one to four different models. For example, this races an Earth-trained genetic controller against a Moon-trained PPO controller on Earth:

```json
{
  "planet": "Earth",
  "models": ["genetic-earth", "ppo-moon"],
  "seed": 42
}
```

The other model IDs are `genetic-moon` and `ppo-earth`. The training planet in the model name can be different from the race planet. Each controller runs on the same seeded course for up to 1,600 steps. The first to finish wins; if nobody finishes, the furthest robot wins. The response includes each controller's full run, distance, total reward, finish status, and replay positions. Races are simulated before the response is sent.

The optional `seed` is a whole number from 0 to 4,294,967,295 and defaults to 42. It changes the generated course and the robot's starting push. Every racer in a request uses the same seed; the saved model weights don't change. Training uses seed 42.

Each replay frame also includes horizontal speed in meters per second, four joint angles in radians, and four motor commands, in this order: first hip, first knee, second hip, second knee. The initial frame has no motor commands because the controller hasn't acted yet.

Training results in `runs/` and root-level controller files are kept locally. The `models/` folder contains selected copies for deployment.
