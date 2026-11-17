import json
from datetime import timedelta

import pytest

from recovery.g5k import oar
from recovery.g5k.oar import Job
from recovery.g5k.policy import Pool

GRES = Pool("nancy", "gres", "L40S", 48, "abaca")
CHUC = Pool("lille", "chuc", "A100", 40, "default")
CHICOREE = Pool("lille", "chicoree", "H200", 140, "default", exotic=True)


def test_parse_jobs_reads_oarstat_json():
    text = json.dumps(
        {
            "12": {"name": "gcap-gres", "state": "Running", "queue": "p3", "walltime": 14400},
            "13": {"name": "gprep", "state": "Waiting", "queue": "default", "walltime": 3600},
        }
    )
    assert oar.parse_jobs(text) == [
        Job("12", "gcap-gres", "Running", "abaca", 14400),
        Job("13", "gprep", "Waiting", "default", 3600),
    ]


def test_a_job_without_walltime_or_name_yet_is_read_with_defaults():
    text = json.dumps({"14": {"name": None, "state": "Waiting", "queue": "p3", "walltime": None}})
    assert oar.parse_jobs(text) == [Job("14", "", "Waiting", "abaca", 0)]


def test_parse_jobs_of_no_job():
    assert oar.parse_jobs("") == []
    assert oar.parse_jobs("{}") == []


def test_job_kind_and_cluster_come_from_its_name():
    assert Job("1", "gcap-gres", "Running", "abaca", 1).cluster == "gres"
    assert Job("1", "gcap-gres", "Running", "abaca", 1).role == "worker"
    assert Job("1", "gprep", "Running", "abaca", 1).role == "prepare"
    assert Job("1", "gdisp", "Running", "abaca", 1).role == "dispatcher"
    assert Job("1", "dev", "Running", "abaca", 1).role is None
    assert Job("1", "dev", "Running", "abaca", 1).cluster is None


@pytest.mark.parametrize("state", ["Waiting", "toLaunch", "Hold", "toAckReservation"])
def test_jobs_not_yet_started_are_waiting(state):
    assert Job("1", "gcap-gres", state, "abaca", 1).waiting


def test_a_running_job_is_not_waiting():
    assert not Job("1", "gcap-gres", "Running", "abaca", 1).waiting


def test_worker_submission_in_the_abaca_queue():
    argv = oar.worker_command(GRES, "abaca", timedelta(hours=4), "cmd arg")
    assert argv[:3] == ["oarsub", "-q", "abaca"]
    assert "cluster='gres'" in argv
    assert "gpu=1,walltime=4:00" in argv
    assert argv[argv.index("-n") + 1] == "gcap-gres"
    assert argv[-1] == "cmd arg"


def test_besteffort_submission_uses_the_besteffort_type():
    argv = oar.worker_command(CHUC, "besteffort", timedelta(hours=4), "cmd")
    assert argv[1:3] == ["-t", "besteffort"]
    assert "-q" not in argv


def test_default_submission_on_an_exotic_cluster_asks_for_exotic():
    argv = oar.worker_command(CHICOREE, "default", timedelta(hours=2, minutes=5), "cmd")
    assert argv[1:5] == ["-q", "default", "-t", "exotic"]
    assert "gpu=1,walltime=2:05" in argv


def test_logs_go_to_the_work_folder():
    argv = oar.worker_command(GRES, "abaca", timedelta(hours=1), "cmd")
    assert argv[argv.index("-O") + 1] == "georeset-work/logs/%jobid%.out"
    assert argv[argv.index("-E") + 1] == "georeset-work/logs/%jobid%.err"


def test_prepare_submission_is_one_cpu_node():
    argv = oar.prepare_command("abaca", timedelta(hours=1), "cmd")
    assert argv[:3] == ["oarsub", "-q", "abaca"]
    assert "gpu_count=0" in argv
    assert "host=1,walltime=1:00" in argv
    assert argv[argv.index("-n") + 1] == "gprep"


def test_dispatcher_submission_waits_for_the_previous_dispatcher():
    argv = oar.dispatcher_command("777")
    assert argv[-1] == "bash georeset/scripts/g5k/dispatch.sh"
    assert argv[argv.index("-a") + 1] == "777"
    assert argv[argv.index("-n") + 1] == "gdisp"
    assert argv[:3] == ["oarsub", "-q", "abaca"]


def test_job_id_is_read_from_the_oarsub_output():
    assert oar.submitted_id("[ADMISSION RULE] ok\nOAR_JOB_ID=4242\n") == "4242"
    assert oar.submitted_id("error: no resource") is None


def test_main_prints_the_next_dispatcher_command(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["oar.py", "55"])
    oar.main()
    assert capsys.readouterr().out.startswith("oarsub -q abaca -a 55 -n gdisp")


def test_the_first_dispatcher_waits_for_no_job(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["oar.py"])
    oar.main()
    out = capsys.readouterr().out
    assert out.startswith("oarsub -q abaca -n gdisp") and " -a " not in out
