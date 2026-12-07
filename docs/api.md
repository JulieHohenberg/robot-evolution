# Race API

The API uses [FastAPI](https://github.com/fastapi/fastapi). [app.py](../app.py) accepts JSON requests and returns JSON results. It runs races without opening a desktop window.

Start it from the project folder:

```bash
uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to try the endpoints. `GET /models` lists the four controllers and shows which saved files are available in models/. The app uses that folder for both local and deployed races.

`POST /race` accepts a planet and one to four different models. For example, this races an Earth-trained genetic controller against a Moon-trained PPO controller on Earth:

```json
{
  "planet": "Earth",
  "models": ["genetic-earth", "ppo-moon"],
  "seed": 42
}
```

The other model IDs are `genetic-moon` and `ppo-earth`. The training planet in the model name can be different from the race planet. Each controller runs on the same seeded course for up to 1,600 steps. The first to finish wins. If nobody finishes, the robot that ends furthest forward wins. The API returns every tied winner. The response includes each controller's full run, distance, total reward, finish status, and replay positions. Races are simulated before the response is sent.

The optional `seed` is a whole number from 0 to 4,294,967,295 and defaults to 42. It changes the generated course and the robot's starting push. Every racer in a request uses the same seed; the saved model weights don't change. Training uses seed 42.

Each replay frame also includes horizontal speed in meters per second, four joint angles in radians, and four motor commands, in this order: first hip, first knee, second hip, second knee. The initial frame has no motor commands because the controller hasn't acted yet.

Training still writes its own local files. To use a new controller in a race, copy it into models/ under the matching filename.
