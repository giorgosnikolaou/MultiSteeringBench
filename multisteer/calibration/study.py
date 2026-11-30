"""Optuna study persistence, same-trial retries, and atomic artifact publication."""

import base64
import fcntl
import json
import os
import pickle
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

import optuna
from hydra.utils import instantiate

from multisteer.hashing import canonical_json, sha256_text


class RecoveryError(RuntimeError):
    pass


class TrialConstraints:
    """Read persisted Optuna constraint violations from completed trials."""

    def __call__(self, trial):
        # Positive values are infeasible under Optuna's constrained-sampler contract.
        return trial.user_attrs.get("constraints", (float("inf"),))


def fingerprint(value):
    return sha256_text(canonical_json(value))


def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, path)
            fsync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text())


def commit_directory(path, identity):
    for file in path.rglob("*"):
        if file.is_file():
            with file.open("rb") as stream:
                os.fsync(stream.fileno())
    atomic_json(path / ".complete.json", {"identity": identity})


def valid_directory(path, identity):
    try:
        return read_json(Path(path) / ".complete.json")["identity"] == identity
    except (OSError, ValueError, KeyError):
        return False


@contextmanager
def study_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RecoveryError("study is already owned by another coordinator") from exc
        yield


@contextmanager
def artifact_lock(path):
    """Serialize publication of one content-addressed artifact across studies."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.parent / f".{path.name}.lock"
    with lock.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def storage_url(root, configured):
    url = configured or f"sqlite:///{root.resolve() / 'optuna.db'}"
    if not url.startswith("sqlite:///") or "?" in url or url.endswith(":memory:"):
        raise ValueError("calibration requires file-backed SQLite storage")
    return url


def lock_path(root, config):
    database = Path(storage_url(root, config.storage).removeprefix("sqlite:///"))
    return database.parent / f".{database.name}.{sha256_text(config.name)[:16]}.lock"


def suggest(trial, space):
    return {
        name: trial._suggest(name, distribution) for name, distribution in sorted(space.items())
    }


class DurableStudy:
    """One Optuna study attribute atomically stores sampler, trials and pending event.

    Draws happen on a disposable mirror. Save the complete proposal and post-draw
    sampler together before installing parameters, so interrupted draws can repeat
    without losing randomness from failed trials. No second database is needed.
    """

    def __init__(self, root, config, direction, space, identity):
        if optuna.__version__ != "4.7.0":
            raise RecoveryError("sampler recovery requires pinned Optuna 4.7.0")
        self.root = Path(root)
        self.space = {
            name: instantiate(spec["distribution"], _convert_="all") for name, spec in space.items()
        }
        self.root.mkdir(parents=True, exist_ok=True)
        self.storage = optuna.storages.RDBStorage(storage_url(self.root, config.storage))
        self.study = optuna.create_study(
            study_name=config.name,
            storage=self.storage,
            direction=direction,
            load_if_exists=True,
            sampler=optuna.samplers.RandomSampler(seed=0),
        )
        try:
            saved = self.study.user_attrs.get("calibration")
            self.data = (
                pickle.loads(base64.b64decode(saved))
                if saved
                else {
                    "identity": identity,
                    "output": str(self.root.resolve()),
                    "trials": {},
                    "sampler": instantiate(config.sampler, _convert_="all"),
                    "log_offset": 0,
                    "event": None,
                    "event_id": 0,
                }
            )
            if self.data["identity"] != identity or self.data["output"] != str(self.root.resolve()):
                raise RecoveryError("study identity changed; use a new study/output")
            if not saved and (self.study.trials or (self.root / "events.jsonl").exists()):
                raise RecoveryError("cannot adopt a study/output without its recovery state")
            self._flush_log()
            if not saved:
                self.checkpoint("initialize")
            self.reconcile()
            for params in config.initial_trials:
                key = sha256_text(canonical_json(params))
                if not any(t.user_attrs.get("initial_point") == key for t in self.study.trials):
                    self.study.enqueue_trial(params, user_attrs={"initial_point": key})
        except BaseException:
            self.close()
            raise

    def close(self):
        self.storage.remove_session()
        self.storage.engine.dispose()

    def checkpoint(self, kind, **event):
        self.data["event_id"] += 1
        self.data["event"] = {
            "event_id": self.data["event_id"],
            "kind": kind,
            "time": time(),
            **event,
        }
        self.study.set_user_attr("calibration", base64.b64encode(pickle.dumps(self.data)).decode())
        self._flush_log()

    def _flush_log(self):
        # The checkpoint remembers the start of its last event. Rewriting only
        # that suffix repairs a crash between the database commit and fsync.
        if self.data["event"] is None:
            return
        with (self.root / "events.jsonl").open("a+b") as file:
            if file.tell() < self.data["log_offset"]:
                raise RecoveryError("event log is missing committed history")
            file.truncate(self.data["log_offset"])
            file.write((json.dumps(self.data["event"], allow_nan=False) + "\n").encode())
            file.flush()
            os.fsync(file.fileno())
            self.data["log_offset"] = file.tell()

    def state(self, number):
        return deepcopy(
            self.data["trials"].get(
                number,
                {
                    "number": number,
                    "params": None,
                    "failures": 0,
                    "execution": -1,
                    "eval_failures": 0,
                    "outcome": None,
                },
            )
        )

    def save(self, state, kind, **event):
        self.data["trials"][state["number"]] = deepcopy(state)
        self.checkpoint(kind, trial=state["number"], **event)

    def reconcile(self):
        for trial in self.study.trials:
            state = self.state(trial.number)
            if state["outcome"]:
                self._install_outcome(trial.number, state["outcome"])
            elif state.get("failure_decision"):
                self._apply_failure(state)
            elif trial.state.name == "RUNNING":
                self._waiting(trial.number)
                self.save(state, "interrupted")
            elif trial.state.is_finished():
                raise RecoveryError("terminal trial has no committed outcome")

    def _waiting(self, number):
        trial = self.study.trials[number]
        self.study._storage.set_trial_state_values(trial._trial_id, optuna.trial.TrialState.WAITING)

    def ask(self):
        trial = self.study.ask()
        state = self.state(trial.number)
        if state["params"] is None:
            sampler = deepcopy(self.data["sampler"])
            mirror = optuna.create_study(direction=self.study.direction, sampler=sampler)
            mirror.add_trials(self.study.trials)
            candidate = optuna.trial.Trial(mirror, mirror.trials[trial.number]._trial_id)
            state["params"] = suggest(candidate, self.space)
            self.data["sampler"] = sampler
            self.save(state, "proposal", params=state["params"])
        self._install_params(trial.number, state["params"])
        return trial.number, state["params"]

    def _install_params(self, number, params):
        trial = self.study.trials[number]
        for name, distribution in sorted(self.space.items()):
            if name in trial.params:
                if trial.params[name] != params[name] or trial.distributions[name] != distribution:
                    raise RecoveryError("stored parameters disagree with committed proposal")
            else:
                self.study._storage.set_trial_param(
                    trial._trial_id, name, distribution.to_internal_repr(params[name]), distribution
                )

    def outcome(self, number, status, value=None, constraints=None, **details):
        state = self.state(number)
        if not state["outcome"]:
            normalized_constraints = (
                None if constraints is None else tuple(float(value) for value in constraints)
            )
            state["outcome"] = {
                "state": status,
                "value": value,
                "constraints": normalized_constraints,
                "details": details,
            }
            self._install_constraints(number, normalized_constraints)
            self.data["sampler"].after_trial(
                self.study,
                self.study.trials[number],
                optuna.trial.TrialState[status],
                None if value is None else [value],
            )
            self.save(state, status.lower(), value=value, details=details)
        self._install_outcome(number, state["outcome"])

    def _install_outcome(self, number, outcome):
        self._install_constraints(number, outcome.get("constraints"))
        trial = self.study.trials[number]
        if trial.state.is_finished():
            if trial.state.name != outcome["state"] or trial.value != outcome["value"]:
                raise RecoveryError("Optuna result disagrees with recovery state")
            return
        if trial.state.name == "WAITING":
            self.study._storage.set_trial_state_values(
                trial._trial_id, optuna.trial.TrialState.RUNNING
            )
        self.study.tell(
            number, values=outcome["value"], state=optuna.trial.TrialState[outcome["state"]]
        )

    def _install_constraints(self, number, constraints):
        if constraints is None:
            return
        trial = self.study.trials[number]
        saved = trial.user_attrs.get("constraints")
        values = list(constraints)
        if saved is not None and saved != values:
            raise RecoveryError("stored constraints disagree with committed outcome")
        if saved is None:
            self.study._storage.set_trial_user_attr(trial._trial_id, "constraints", values)

    def fail_attempt(self, number, reason, maximum):
        state = self.state(number)
        state["failures"] += 1
        state["eval_failures"] = 0
        state["failure_decision"] = {"terminal": state["failures"] >= maximum, "reason": reason}
        self.save(state, "attempt_failed", reason=reason)
        self._apply_failure(state)

    def _apply_failure(self, state):
        decision = state.pop("failure_decision")
        if decision["terminal"]:
            self.outcome(state["number"], "FAIL", reason=decision["reason"])
        else:
            self._waiting(state["number"])
            self.save(state, "retry")

    def counts(self):
        states = [trial.state.name for trial in self.study.trials]
        return states.count("COMPLETE"), states.count("FAIL")
