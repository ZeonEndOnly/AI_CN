import pytest

gym = pytest.importorskip("gymnasium")


def test_env_passes_sb3_checks():
    env_checker = pytest.importorskip("stable_baselines3.common.env_checker")
    from src.rl_env import NetworkDefenseEnv

    env_checker.check_env(NetworkDefenseEnv(), warn=False)
