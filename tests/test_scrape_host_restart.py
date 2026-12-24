"""The scrape workflow's guards against macOS losing its TCP timers after 49.7 days."""

import os
import stat
import subprocess
import time
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "scrape.yml"
JOBS = yaml.safe_load(WORKFLOW.read_text())["jobs"]
NOW = 1_800_000_000


def _run(tmp_path, job, step, **stubs):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    calls.touch()
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text(f'#!/bin/bash\necho "{name} $*" >> "{calls}"\n{body}\n')
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, **JOBS[job].get("env", {}), **step.get("env", {}),
           "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path)}
    result = subprocess.run(["bash", "-e", "-c", step["run"]], env=env, text=True,
                            capture_output=True, timeout=20)
    return result, calls


def _gate(tmp_path, netstat):
    return _run(tmp_path, "gate", JOBS["gate"]["steps"][0], netstat=netstat)[0]


def _restart(tmp_path, days, hour, *, filevault="Off", autologin=0, sudo=0):
    return _run(
        tmp_path, "restart-host", JOBS["restart-host"]["steps"][0],
        sysctl=f'echo "{{ sec = {NOW - days * 86400 - 60}, usec = 5 }} Thu Dec 24 12:37:00 2026"',
        date=f'[ "$1" = +%s ] && echo {NOW} || echo {hour}',
        fdesetup=f'echo "FileVault is {filevault}."',
        defaults=f"exit {autologin}",
        sudo=f"exit {sudo}",
        pgrep="exit 1",
        sleep="exit 0",
        launchctl="exit 0",
    )


def _wait_for(calls, text):
    deadline = time.time() + 10
    while time.time() < deadline:
        if text in calls.read_text():
            return calls.read_text()
        time.sleep(0.05)
    pytest.fail(f"{text!r} never called, got: {calls.read_text()}")


def test_a_healthy_host_passes_the_gate(tmp_path):
    result = _gate(tmp_path, "yes 'tcp4 0 0 a b TIME_WAIT' | head -300")
    assert result.returncode == 0
    assert "TIME_WAIT: 300" in result.stdout


def test_no_waiting_connections_is_healthy(tmp_path):
    assert _gate(tmp_path, "echo 'tcp4 0 0 a b ESTABLISHED'").returncode == 0


def test_stuck_connections_stop_the_run(tmp_path):
    result = _gate(tmp_path, "yes 'tcp4 0 0 a b TIME_WAIT' | head -58602")
    assert result.returncode == 1
    assert "::error::58602 connections" in result.stdout


def test_an_unreadable_connection_list_is_not_a_pass(tmp_path):
    assert _gate(tmp_path, "exit 1").returncode != 0


def test_the_scrape_waits_for_the_gate_and_the_restart_for_both():
    assert JOBS["scrape"]["needs"] == "gate"
    assert JOBS["restart-host"]["needs"] == ["gate", "scrape"]
    assert "always()" in JOBS["restart-host"]["if"]


@pytest.mark.parametrize("days, hour", [(0, "03"), (27, "03"), (28, "05"), (28, "14"), (44, "09")])
def test_no_restart_before_four_weeks_or_by_day(tmp_path, days, hour):
    result, calls = _restart(tmp_path, days, hour)
    assert result.returncode == 0
    assert "sudo" not in calls.read_text()


@pytest.mark.parametrize("days, hour", [(28, "00"), (28, "04"), (46, "03")])
def test_restarts_at_night_and_takes_the_runner_offline(tmp_path, days, hour):
    result, calls = _restart(tmp_path, days, hour)
    assert result.returncode == 0
    log = _wait_for(calls, "launchctl bootstrap")
    assert "sudo -n /sbin/shutdown -r +2" in log
    assert log.index("shutdown") < log.index("launchctl bootout")


@pytest.mark.parametrize("blocker", [{"filevault": "On"}, {"autologin": 1}])
def test_refuses_a_restart_that_would_stop_at_the_login_screen(tmp_path, blocker):
    result, calls = _restart(tmp_path, 28, "03", **blocker)
    assert result.returncode == 1
    assert "sudo" not in calls.read_text()


def test_the_runner_stays_online_when_the_restart_is_refused(tmp_path):
    result, calls = _restart(tmp_path, 28, "03", sudo=1)
    assert result.returncode == 1
    time.sleep(0.3)
    assert "launchctl" not in calls.read_text()


def test_an_overdue_restart_turns_the_run_red(tmp_path):
    result, _ = _restart(tmp_path, 45, "14")
    assert result.returncode == 1
    assert "::error::the host has been up for 45 days" in result.stdout
