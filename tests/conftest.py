import numpy as np
import pytest

from prior_shift_monitor.model import SourceBundle, build_source
from prior_shift_monitor.simulate import generate_site

SEED = 7


@pytest.fixture(scope="session")
def bundle() -> SourceBundle:
    return build_source(SEED)


@pytest.fixture(scope="session")
def clinic_a(bundle):
    frame = generate_site("clinic_a", SEED)
    return frame, bundle.score(frame)


@pytest.fixture(scope="session")
def truth_a() -> np.ndarray:
    return np.array([0.85, 0.11, 0.04])
