import os

import pytest

# Mark of the tests that start their own training or run a script written for one process.
WITH_ONE_PROCESS = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) > 1, reason="the test needs a run with one process"
)
