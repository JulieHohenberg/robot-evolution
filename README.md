# What is the best way to learn to walk?

Imagine two worlds. In one, a population of robots evolves over 30+ generations. None of them learns during its lifetime, but each generation inherits traits from its most successful predecessors.

In the other, a single robot learns from its own experiences. It falls, gets back up, and gradually figures out how to walk through trial and error.

**Who learns to walk better: an entire population evolving over generations, or one intelligent robot learning within a single lifetime?**

Now, what happens when I take this experiment to the Moon?

This project puts these two approaches to the test by training four robotic walking controllers from scratch across two gravity environments:

**Genetic Algorithm:** Learning through evolution, natural selection, and mutation.

**Proximal Policy Optimization (PPO):** Learning through experience, feedback, and reinforcement.

The final experiment brings these robots together in an interactive race, where you can see which learning strategy produces the most successful walker.

--

The simulation uses [CARL](https://github.com/automl/CARL) to run the same walking robot under Earth and Moon gravity. CARL builds on [Gymnasium’s BipedalWalker environment](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/bipedal_walker.py), which uses [Box2D](https://github.com/erincatto/box2d) for physics. PPO training uses [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

Earth gravity is 9.81 m/s² and Moon gravity is 1.62 m/s²

## Set up on a Mac

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open Terminal in this project folder. Run these commands one at a time:

```bash
uv sync
source .venv/bin/activate
```

A virtual environment keeps this project's packages separate from other projects. If the Box2D build asks for Apple's command line developer tools, install them with `xcode-select --install` and retry `uv sync`.

## Run the simulation

Each time you open a new Terminal, activate the virtual environment and start the program:

```bash
source .venv/bin/activate
python simulation.py
```

In the window, press **1** for Earth, **2** for the Moon, **R** to reset, **Space** to pause or resume, and **Esc** to quit. Switching environments starts a fresh run.

## Train a controller

Train on Earth and watch the result:

```bash
python train_genetic.py
python simulation.py --controller controller-earth.npy
```

Use `python train_genetic.py --planet Moon` to train under Moon gravity. You can load either controller in the viewer and switch between planets.

To train with PPO instead, run `python train_rl.py --planet Earth` or `python train_rl.py --planet Moon`. The command prints the folder containing the saved model. Watch it with `python simulation.py --ppo runs/<run-folder>/final-model.zip`.

See [the neural network](docs/neural-net-controller.md), [genetic algorithm](docs/genetic-algo.md), and [reinforcement learning](docs/rl-algo.md) for details.

## Evaluate controllers

Run `python -m evals.races.evaluate` to race saved controllers and measure each training stage. See [evals.md](docs/evals.md) for options and result files.

## Race API

Run `python -m uvicorn app:app` and open `http://127.0.0.1:8000` to use the race interface. Open `http://127.0.0.1:8000/docs` to test the API. See [api.md](docs/api.md) for the model choices and request format.

## Credits

I collaborated with OpenAI's GPT-6.1 Terra on parts of this project, including the HTML, UI, and documentation. I also used the [oil-ui skill](https://github.com/oil-oil/oil-ui/blob/main/SKILL.md) for the interface.

## Deploy on Vercel

Connect the repository to Vercel and deploy it as a FastAPI app. The website and race API are served by app.py on Python 3.12.

- [pyproject.toml](pyproject.toml) lists the Python packages, selects CPU-only PyTorch for Vercel, and makes SWIG available when building Box2D.
- [vercel.json](vercel.json) allows a race request up to 60 seconds.
- [models/](models/) contains the four trained controllers used in local and deployed races. To race with a newly trained controller, copy it into models/ under the matching filename.

Vercel's [Large Functions beta](https://vercel.com/changelog/vercel-functions-can-now-be-up-to-5-gb-in-package-size) may be needed if the installed packages exceed the standard size limit.

## Python files

- [simulation.py](simulation.py) sets up Earth and Moon gravity and displays the robot.
- [genetic_controller.py](genetic_controller.py) turns the robot's sensor readings into motor commands using a neural network (puts neural net into INFERENCE MODE).
- [train_genetic.py](train_genetic.py) trains the controller with a genetic algorithm.
- [train_rl.py](train_rl.py) trains a controller with PPO.
- [app.py](app.py) provides the race API.
- [ui/](ui/) contains the race interface.
- [tests/test_controller.py](tests/test_controller.py) checks the motor commands and fitness scoring.
- [tests/test_rl.py](tests/test_rl.py) checks PPO training and its saved files.
- [tests/test_api.py](tests/test_api.py) checks race requests and results.
