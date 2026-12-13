from src.state_manager import StateManager, stable_hash


def test_interrupted_run_reconciliation_and_attempts(tmp_path):
    state = StateManager(tmp_path / "state.sqlite3")
    dep = stable_hash({"prompt": "a"})
    state.set_task("PROJECT_001", "image:1", "running", dep, increment_attempt=True)
    assert state.reconcile_stale("PROJECT_001") == 1
    row = state.tasks("PROJECT_001")[0]
    assert row["state"] == "retrying"
    assert row["attempts"] == 1


def test_dependency_hash_changes_invalidate_cache_key():
    assert stable_hash({"prompt": "a"}) != stable_hash({"prompt": "b"})
