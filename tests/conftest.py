# Copyright (c) 2026 InfAI (CC SES)

import os

# Under `uv run pytest`, Ray would ship the repository to each local worker and
# run `uv run` there, which builds a second environment per worker and times out.
# The workers of a local test instance share the driver's interpreter instead.
# Ray reads the switch at import, so it has to be set before anything imports ray.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
