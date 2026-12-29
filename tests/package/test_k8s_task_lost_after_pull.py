"""
Tests for k8s glue tasks lost after being pulled from their queue.

Once run_tasks_loop pulls a task from its queue, the task is in no queue until it is pushed into the k8s pending
queue and launched. A failure in between used to propagate to the daemon loop, which restarted run_tasks_loop and
left the task queued in no queue, never launched. E.g. the "pulled" log event is sent with a POST, which the HTTP
retry policy does not retry, so a rate-limiting proxy answering 429 lost the task.
- the "pulled" log is best effort;
- a failure before any resource is applied for the task re-enqueues it (and logs why to the task, once);
- after K8S_GLUE_MAX_LAUNCH_ATTEMPTS failed attempts the task is set to failed instead (0: no limit), waiting for a
  ResourceQuota is not counted;
- a failure once resources may exist is not re-enqueued (the task could run twice), as before, and neither is one
  from a run_one_task that does not mark the task as safe to re-enqueue (e.g. a subclass with its own);
- a task that cannot be pushed into the k8s pending queue is re-enqueued instead of being dropped.
"""
import logging
import os
import unittest
from unittest import mock

import requests

from clearml_agent.errors import APIError
from clearml_agent.glue.errors import ReenqueueTaskException
from clearml_agent.glue.k8s import K8sIntegration


def _rate_limited():
    """ What a rate-limiting proxy in front of the API server answers: a 429 with a non JSON body """
    response = requests.Response()
    response.status_code = 429
    response._content = b"<html><body><h1>429 Too Many Requests</h1></body></html>"
    return APIError(response)


class _StopLoop(Exception):
    pass


def _make_glue():
    glue = object.__new__(K8sIntegration)
    glue.log = mock.Mock(wraps=logging.getLogger("test"))
    glue.k8s_pending_queue_id = "pending-queue-id"
    glue._reenqueued_tasks_msgs = {}
    glue._reenqueue_on_failure_task_id = None
    glue._launch_failures = {}
    glue._session = mock.Mock()
    glue._session.config = {"agent.reload_config": False}
    # a session that loaded no vaults, as the agent's own session
    glue._session.pre_vault_config = None
    glue._polling_interval = 0
    glue.worker_id = "worker"
    glue.namespace = "ns"
    glue.max_pods_limit = None
    glue._impersonate_as_task_owner = False
    glue._get_used_pods = mock.Mock(return_value=(0, set()))
    glue._cleanup_old_pods = mock.Mock()
    glue.check_if_suspended = mock.Mock(return_value=False)
    glue.check_if_schedulable = mock.Mock(return_value=True)
    glue.report_monitor = mock.Mock()
    glue.send_logs = mock.Mock()
    glue._get_task_status = mock.Mock(return_value="queued")
    return glue


def _run_tasks_loop(glue, queued_tasks, run_one_task, events_service=None, max_sleeps=20):
    """
    Run run_tasks_loop until no task is left in the queue (or after max_sleeps sleeps).
    queued_tasks: list of task ids in the single queue, popped in order (a re-enqueued task goes back to the front)
    run_one_task: side effect of run_one_task(queue, task_id, ...)
    Returns the task ids launch was attempted for.
    """
    queued_tasks = list(queued_tasks)
    glue.get_service = mock.Mock(return_value=events_service or mock.Mock())

    def get_next_task(queue, **_):
        return {"entry": {"task": queued_tasks.pop(0)}} if queued_tasks else None

    def re_enqueue_task(queue, task_id):
        queued_tasks.insert(0, task_id)
        return True

    attempts = []

    def run_one(queue, task_id, *args, **kwargs):
        attempts.append(task_id)
        return run_one_task(queue, task_id, *args, **kwargs)

    sleeps = []

    def stop_when_idle(_):
        sleeps.append(1)
        if len(sleeps) >= max_sleeps or not queued_tasks:
            raise _StopLoop()

    glue._get_next_task = mock.Mock(side_effect=get_next_task)
    glue._re_enqueue_task = mock.Mock(side_effect=re_enqueue_task)
    glue.run_one_task = mock.Mock(side_effect=run_one)

    with mock.patch("clearml_agent.glue.k8s.sleep", side_effect=stop_when_idle):
        try:
            glue.run_tasks_loop(queues=["queue"], worker_params=None)
        except _StopLoop:
            pass
    return attempts


def _failing(glue, times, error, applied=False, task=None):
    """
    run_one_task side effect like K8sIntegration.run_one_task: marks the task as safe to re-enqueue when it starts and
    clears the mark before applying its resources. Fails the first `times` calls (for `task`, or any task), before
    (or after) applying.
    """
    calls = []

    def run_one_task(queue, task_id, *_, **__):
        glue._reenqueue_on_failure_task_id = task_id
        if task is None or task_id == task:
            calls.append(task_id)
            if len(calls) <= times:
                if applied:
                    glue._reenqueue_on_failure_task_id = None
                raise error
        glue._reenqueue_on_failure_task_id = None

    return run_one_task


def _failed_tasks(glue):
    return [
        c.kwargs["json"]["task"] for c in glue._session.get.call_args_list
        if c.kwargs.get("action") == "failed"
    ]


class PulledLogTests(unittest.TestCase):
    def test_rate_limited_pulled_log_does_not_lose_the_task(self):
        glue = _make_glue()
        events_service = mock.Mock()
        events_service.send_log_events.side_effect = _rate_limited()

        attempts = _run_tasks_loop(glue, ["task-1", "task-2"], _failing(glue, 0, None), events_service=events_service)

        self.assertEqual(["task-1", "task-2"], attempts)
        glue._re_enqueue_task.assert_not_called()


class FailureBeforeApplyTests(unittest.TestCase):
    def test_task_is_re_enqueued_and_launched_on_the_next_pass(self):
        glue = _make_glue()

        attempts = _run_tasks_loop(glue, ["task-1", "task-2"], _failing(glue, 1, _rate_limited(), task="task-1"))

        self.assertEqual(["task-1", "task-1", "task-2"], attempts)
        glue._re_enqueue_task.assert_called_once_with(queue="queue", task_id="task-1")
        # launched: a later wait or failure starts over
        self.assertEqual({}, glue._reenqueued_tasks_msgs)
        self.assertEqual({}, glue._launch_failures)

    def test_reason_is_logged_to_the_task_once(self):
        glue = _make_glue()

        attempts = _run_tasks_loop(glue, ["task-1"], _failing(glue, 3, RuntimeError("tasks.get_all failed")))

        self.assertEqual(["task-1"] * 4, attempts)
        self.assertEqual(1, glue.send_logs.call_count)
        msg = glue.send_logs.call_args.args[1][0]
        self.assertIn("RuntimeError: tasks.get_all failed", msg)
        self.assertIn("Will retry", msg)

    def test_api_error_type_is_not_repeated(self):
        glue = _make_glue()

        _run_tasks_loop(glue, ["task-1"], _failing(glue, 1, _rate_limited()))

        msg = glue.send_logs.call_args.args[1][0]
        self.assertIn("(APIError: code 429", msg)
        self.assertNotIn("APIError: APIError", msg)

    def test_traceback_is_logged_once(self):
        glue = _make_glue()

        _run_tasks_loop(glue, ["task-1"], _failing(glue, 3, RuntimeError("tasks.get_all failed")))

        self.assertEqual(1, glue.log.exception.call_count)

    def test_long_error_is_truncated_in_the_task_log(self):
        glue = _make_glue()

        _run_tasks_loop(glue, ["task-1"], _failing(glue, 1, RuntimeError("x" * 5000)))

        self.assertLess(len(glue.send_logs.call_args.args[1][0]), 700)


class MaxLaunchAttemptsTests(unittest.TestCase):
    def test_task_is_failed_after_the_default_attempts(self):
        glue = _make_glue()

        attempts = _run_tasks_loop(
            glue, ["task-1", "task-2"], _failing(glue, 1000, RuntimeError("bad task"), task="task-1")
        )

        # 5 attempts, then the queue goes on with the next task
        self.assertEqual(["task-1"] * 5 + ["task-2"], attempts)
        self.assertEqual(4, glue._re_enqueue_task.call_count)
        self.assertEqual(["task-1"], _failed_tasks(glue))
        failed = [c for c in glue._session.get.call_args_list if c.kwargs.get("action") == "failed"][0]
        self.assertIn("RuntimeError: bad task", failed.kwargs["json"]["status_message"])
        self.assertIn("K8S_GLUE_MAX_LAUNCH_ATTEMPTS", glue.send_logs.call_args.args[1][0])
        glue._session.api_client.queues.remove_task.assert_called_with(task="task-1", queue="pending-queue-id")
        self.assertEqual({}, glue._launch_failures)

    def test_attempts_are_configurable(self):
        glue = _make_glue()

        with mock.patch.dict(os.environ, {"K8S_GLUE_MAX_LAUNCH_ATTEMPTS": "2"}):
            attempts = _run_tasks_loop(glue, ["task-1"], _failing(glue, 1000, RuntimeError("bad task")))

        self.assertEqual(["task-1"] * 2, attempts)
        self.assertEqual(["task-1"], _failed_tasks(glue))

    def test_zero_means_no_limit(self):
        glue = _make_glue()

        with mock.patch.dict(os.environ, {"K8S_GLUE_MAX_LAUNCH_ATTEMPTS": "0"}):
            attempts = _run_tasks_loop(glue, ["task-1"], _failing(glue, 1000, RuntimeError("bad task")), max_sleeps=12)

        self.assertEqual(["task-1"] * 12, attempts)
        self.assertEqual([], _failed_tasks(glue))

    def test_recovering_within_the_attempts_launches_the_task(self):
        glue = _make_glue()

        attempts = _run_tasks_loop(glue, ["task-1"], _failing(glue, 4, _rate_limited()))

        self.assertEqual(["task-1"] * 5, attempts)
        self.assertEqual([], _failed_tasks(glue))

    def test_quota_waits_are_not_counted(self):
        glue = _make_glue()
        calls = []

        def run_one_task(queue, task_id, *_, **__):
            calls.append(task_id)
            if len(calls) <= 10:
                raise ReenqueueTaskException("Kubernetes ResourceQuota exceeded (team-quota)")

        attempts = _run_tasks_loop(glue, ["task-1"], run_one_task)

        self.assertEqual(["task-1"] * 11, attempts)
        self.assertEqual([], _failed_tasks(glue))

    def test_task_aborted_meanwhile_is_not_failed(self):
        glue = _make_glue()
        glue._get_task_status.return_value = "stopped"

        with mock.patch.dict(os.environ, {"K8S_GLUE_MAX_LAUNCH_ATTEMPTS": "1"}):
            _run_tasks_loop(glue, ["task-1"], _failing(glue, 1000, RuntimeError("bad task")))

        self.assertEqual([], _failed_tasks(glue))


class NoReenqueueTests(unittest.TestCase):
    def test_failure_after_apply_is_not_re_enqueued(self):
        glue = _make_glue()

        with self.assertRaises(RuntimeError):
            _run_tasks_loop(glue, ["task-1"], _failing(glue, 1, RuntimeError("set_task_info failed"), applied=True))
        glue._re_enqueue_task.assert_not_called()

    def test_run_one_task_that_does_not_mark_the_task_is_not_re_enqueued(self):
        # e.g. a subclass with its own run_one_task, that may have submitted the task already
        glue = _make_glue()

        def run_one_task(*_, **__):
            raise RuntimeError("failed after submitting the job")

        with self.assertRaises(RuntimeError):
            _run_tasks_loop(glue, ["task-1"], run_one_task)
        glue._re_enqueue_task.assert_not_called()

    def test_mark_left_by_a_previous_task_does_not_count(self):
        glue = _make_glue()
        glue._reenqueue_on_failure_task_id = "task-0"

        def run_one_task(*_, **__):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            _run_tasks_loop(glue, ["task-1"], run_one_task)
        glue._re_enqueue_task.assert_not_called()


class RunOneTaskTests(unittest.TestCase):
    def _glue(self, enqueue_response):
        glue = _make_glue()
        glue.k8s_pending_queue_name = "k8s_scheduler"
        glue._is_same_tenant = mock.Mock(return_value=True)
        glue._server_supports_same_state_transition = True
        glue._update_execution_queue_when_enqueueing_to_pending_queue = False
        glue._session.get.return_value = {"tasks": [{"id": "task-1"}]}
        glue._session.send_request.return_value = enqueue_response
        return glue

    def test_push_failure_raises_with_the_task_safe_to_re_enqueue(self):
        response = requests.Response()
        response.status_code = 429
        response._content = b"<html>429 Too Many Requests</html>"
        glue = self._glue(response)

        with mock.patch("clearml_agent.glue.k8s.get_task_container") as get_task_container:
            with self.assertRaises(Exception):
                glue.run_one_task("queue", "task-1", task_session=None)
            get_task_container.assert_not_called()
        # nothing was applied: run_tasks_loop re-enqueues the task
        self.assertEqual("task-1", glue._reenqueue_on_failure_task_id)

    def test_mark_is_cleared_before_applying(self):
        response = mock.Mock(ok=True)
        glue = self._glue(response)
        glue._get_extra_task_config = mock.Mock(return_value=[])
        glue.conf_file_content = "sdk {}"
        glue.ports_mode_supported_for_task = mock.Mock(return_value=False)
        glue._resolve_template = mock.Mock(return_value={"metadata": {}})
        glue._get_pod_labels = mock.Mock(return_value=[])
        glue.pod_name_prefix = "clearml-id-"
        glue.base_pod_num = 1
        marks = []
        glue.apply_template_and_handle_result = mock.Mock(
            side_effect=lambda **_: marks.append(glue._reenqueue_on_failure_task_id)
        )

        with mock.patch("clearml_agent.glue.k8s.get_task_container", return_value={"image": "image"}):
            glue.run_one_task("queue", "task-1", task_session=None)

        self.assertEqual([None], marks)


if __name__ == "__main__":
    unittest.main()
