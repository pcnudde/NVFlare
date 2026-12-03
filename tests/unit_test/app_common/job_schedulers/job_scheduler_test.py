# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Optional
from unittest.mock import ANY, Mock

import pytest

import nvflare.app_common.job_schedulers.job_scheduler as job_scheduler_module
from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import ALL_SITES, Job, JobMetaKey, RunStatus
from nvflare.apis.job_def_manager_spec import JobDefManagerSpec
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.apis.job_scheduler_spec import DispatchInfo
from nvflare.apis.resource_manager_spec import ResourceManagerSpec
from nvflare.apis.server_engine_spec import ServerEngineSpec
from nvflare.apis.storage import StorageException
from nvflare.app_common.job_schedulers.job_scheduler import DefaultJobScheduler
from nvflare.app_common.resource_managers.gpu_resource_manager import GPUResourceManager
from nvflare.app_common.resource_managers.list_resource_manager import ListResourceManager
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from tests.job_lifecycle_test_utils import RIG_WATCHDOG, RunnerRig

STATUS = JobMetaKey.STATUS.value
SCHEDULE_COUNT = JobMetaKey.SCHEDULE_COUNT.value
LAST_SCHEDULE_TIME = JobMetaKey.LAST_SCHEDULE_TIME.value
SCHEDULE_HISTORY = JobMetaKey.SCHEDULE_HISTORY.value


class DummyResourceManager(ResourceManagerSpec):
    def __init__(self, name, resources):
        self.name = name
        self.resources = resources

    def check_resources(self, resource_requirement: dict, fl_ctx: FLContext) -> (bool, Optional[str]):
        print(f"{self.name}: checking resources with requirements {resource_requirement}")
        for k in resource_requirement:
            if k in self.resources:
                if self.resources[k] < resource_requirement[k]:
                    return False, None
        return True, None

    def cancel_resources(self, resource_requirement: dict, token: str, fl_ctx: FLContext):
        print(f"{self.name}: cancelling resources {resource_requirement}")

    def allocate_resources(self, resource_requirement: dict, token: str, fl_ctx: FLContext) -> dict:
        print(f"{self.name}: allocating resources {resource_requirement}")
        result = {}
        for k in resource_requirement:
            if k in self.resources:
                self.resources[k] -= resource_requirement[k]
                result[k] = resource_requirement[k]
        return result

    def free_resources(self, resources: dict, token: str, fl_ctx: FLContext):
        print(f"{self.name}: freeing resources {resources}")
        for k in resources:
            self.resources[k] += resources[k]

    def report_resources(self, fl_ctx):
        return self.resources


class Site:
    def __init__(self, name, resources, resource_manager=None):
        self.name = name
        if resource_manager:
            self.resource_manager = resource_manager
        else:
            self.resource_manager = DummyResourceManager(name=name, resources=resources)


class MockServerEngine(ServerEngineSpec):
    def __init__(self, clients: dict[str, Site], run_name="exp1"):
        self.fl_ctx_mgr = FLContextManager(
            engine=self,
            identity_name="__mock_engine",
            job_id=run_name,
            public_stickers={},
            private_stickers={},
        )
        self.clients = clients

    def fire_event(self, event_type: str, fl_ctx: FLContext):
        pass

    def get_clients(self):
        return [Client(name=x, token="") for x in self.clients]

    def validate_targets(self, client_names: list[str]):
        pass

    def new_context(self):
        return self.fl_ctx_mgr.new_context()

    def get_workspace(self):
        pass

    def add_component(self, component_id: str, component):
        pass

    def get_component(self, component_id: str) -> object:
        pass

    def register_aux_message_handler(self, topic: str, message_handle_func):
        pass

    def send_aux_request(
        self, targets: [], topic: str, request, timeout: float, fl_ctx: FLContext, optional=False, secure=False
    ) -> dict:
        pass

    def multicast_aux_requests(
        self,
        topic: str,
        target_requests,
        timeout: float,
        fl_ctx: FLContext,
        optional: bool = False,
        secure: bool = False,
    ) -> dict:
        pass

    def get_widget(self, widget_id: str):
        pass

    def persist_components(self, fl_ctx: FLContext, completed: bool):
        pass

    def restore_components(self, snapshot, fl_ctx: FLContext):
        pass

    def start_client_job(self, job, client_sites, fl_ctx: FLContext):
        pass

    def check_client_resources(
        self, job: Job, resource_reqs: dict[str, dict], fl_ctx: FLContext
    ) -> dict[str, tuple[bool, Optional[str]]]:
        result = {}
        with self.new_context() as fl_ctx:
            for site_name, requirements in resource_reqs.items():
                result[site_name] = self.clients[site_name].resource_manager.check_resources(requirements, fl_ctx)
        return result

    def cancel_client_resources(
        self, resource_check_results: dict[str, tuple[bool, str]], resource_reqs: dict[str, dict], fl_ctx: FLContext
    ):
        # with self.new_context() as fl_ctx:
        for site_name, result in resource_check_results.items():
            check_result, token = result
            if check_result and token:
                self.clients[site_name].resource_manager.cancel_resources(
                    resource_requirement=resource_reqs[site_name], token=token, fl_ctx=fl_ctx
                )


class _FakeStudyRegistry:
    def __init__(self, sites=None):
        self.sites = sites or {}

    def get_sites(self, study):
        return self.sites.get(study)


class _FakeStudyRegistryService:
    registry = None

    @staticmethod
    def get_registry():
        return _FakeStudyRegistryService.registry


def create_servers(server_num, sites: list[Site]):
    servers = []
    for i in range(server_num):
        engine = MockServerEngine(clients={s.name: s for s in sites})
        servers.append(engine)
    return servers


def create_resource(cpu, gpu):
    return {"cpu": cpu, "gpu": gpu}


def create_job(job_id, resource_spec, deploy_map, min_sites, required_sites=None):
    return Job(
        job_id=job_id,
        resource_spec=resource_spec,
        deploy_map=deploy_map,
        min_sites=min_sites,
        required_sites=required_sites,
        meta={},
    )


def create_jobs(num_jobs, prefix="job", **kwargs):
    return [Job(job_id=f"{prefix}{i}", **kwargs) for i in range(num_jobs)]


def assert_ended_as_unschedulable(job_manager, job):
    """The scheduler ended the job in one compare-and-set from SUBMITTED that carries its schedule keys."""
    schedule_meta = {key: job.meta[key] for key in (SCHEDULE_COUNT, LAST_SCHEDULE_TIME, SCHEDULE_HISTORY)}
    job_manager.transition_status.assert_called_once_with(
        job.job_id, RunStatus.SUBMITTED, RunStatus.FINISHED_CANT_SCHEDULE, ANY, extra_meta=schedule_meta
    )


@pytest.fixture
def stored_jobs(tmp_path, monkeypatch):
    """The real job manager on a file store, to read back what a scheduling pass leaves stored."""
    monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    storage = FilesystemStorage()
    monkeypatch.setattr(manager, "_get_job_store", lambda fl_ctx: storage)
    return manager


def submit_job(manager, fl_ctx, **meta):
    """Store a new job for the server and site1; returns its id."""
    stored = manager.create(
        {JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site1"]}, JobMetaKey.MIN_CLIENTS.value: 1, **meta},
        b"",
        fl_ctx,
    )
    return stored[JobMetaKey.JOB_ID.value]


def stored_meta(manager, job_id, fl_ctx):
    return manager.get_job(job_id, fl_ctx).meta


job1 = create_job(
    job_id="job1",
    resource_spec={"site1": create_resource(1, 4), "site2": create_resource(1, 4), "site3": create_resource(2, 1)},
    deploy_map={"app1": ["server", "site1", "site2"], "app2": ["site3"]},
    min_sites=3,
)

job2 = create_job(
    job_id="job2",
    resource_spec={"site1": create_resource(2, 4), "site2": create_resource(2, 4), "site3": create_resource(12, 4)},
    deploy_map={"app3": ["server", "site1", "site2"], "app4": ["site3"]},
    min_sites=3,
)

job3 = create_job(
    job_id="job3",
    resource_spec={},
    deploy_map={"app5": [ALL_SITES]},
    min_sites=3,
)

job4 = create_job(
    job_id="job4",
    resource_spec={"site1": create_resource(2, 4), "site2": create_resource(5, 4), "site3": create_resource(12, 4)},
    deploy_map={"app7": ["server", "site1", "site2"], "app8": ["site3", "site4", "site5"]},
    min_sites=3,
)

job5 = create_job(
    job_id="job5",
    resource_spec={},
    deploy_map={"app9": [ALL_SITES], "app10": []},
    min_sites=3,
)

TEST_CASES = [
    (
        [job1],
        [
            Site(name="site1", resources=create_resource(16, 8)),
            Site(name="site2", resources=create_resource(16, 8)),
            Site(name="site3", resources=create_resource(32, 1)),
            Site(name="site4", resources=create_resource(2, 1)),
        ],
        job1,
        {
            "server": DispatchInfo(app_name="app1", resource_requirements={}, token=None),
            "site1": DispatchInfo(app_name="app1", resource_requirements=create_resource(1, 4), token=None),
            "site2": DispatchInfo(app_name="app1", resource_requirements=create_resource(1, 4), token=None),
            "site3": DispatchInfo(app_name="app2", resource_requirements=create_resource(2, 1), token=None),
        },
    ),
    (
        [job2, job1],
        [
            Site(name="site1", resources=create_resource(16, 8)),
            Site(name="site2", resources=create_resource(16, 8)),
            Site(name="site3", resources=create_resource(32, 1)),
            Site(name="site4", resources=create_resource(2, 1)),
        ],
        job1,
        {
            "server": DispatchInfo(app_name="app1", resource_requirements={}, token=None),
            "site1": DispatchInfo(app_name="app1", resource_requirements=create_resource(1, 4), token=None),
            "site2": DispatchInfo(app_name="app1", resource_requirements=create_resource(1, 4), token=None),
            "site3": DispatchInfo(app_name="app2", resource_requirements=create_resource(2, 1), token=None),
        },
    ),
    (
        [job3],
        [Site(name=f"site{i}", resources=create_resource(16, 8)) for i in range(8)],
        job3,
        {
            "server": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
            "site0": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
            "site1": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
            "site2": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
            "site3": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
            "site4": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
            "site5": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
            "site6": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
            "site7": DispatchInfo(app_name="app5", resource_requirements={}, token=None),
        },
    ),
    (
        [job4, job1],
        [
            Site(name="site1", resources=create_resource(16, 8)),
            Site(name="site2", resources=create_resource(16, 8)),
            Site(name="site3", resources=create_resource(32, 1)),
            Site(name="site4", resources=create_resource(2, 1)),
        ],
        job4,
        {
            "server": DispatchInfo(app_name="app7", resource_requirements={}, token=None),
            "site1": DispatchInfo(app_name="app7", resource_requirements=create_resource(2, 4), token=None),
            "site2": DispatchInfo(app_name="app7", resource_requirements=create_resource(5, 4), token=None),
            "site4": DispatchInfo(app_name="app8", resource_requirements={}, token=None),
        },
    ),
    (
        [job5],
        [Site(name=f"site{i}", resources=create_resource(16, 8)) for i in range(8)],
        job5,
        {
            "server": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
            "site0": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
            "site1": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
            "site2": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
            "site3": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
            "site4": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
            "site5": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
            "site6": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
            "site7": DispatchInfo(app_name="app9", resource_requirements={}, token=None),
        },
    ),
]


@pytest.fixture(
    params=[{"num_sites": 3}],
)
def setup_and_teardown(request):
    num_sites = request.param["num_sites"]
    sites = [Site(name=f"site{i}", resources=create_resource(1, 1)) for i in range(num_sites)]
    servers = create_servers(server_num=1, sites=sites)
    scheduler = DefaultJobScheduler(max_jobs=1)
    job_manager = Mock(spec=JobDefManagerSpec)
    yield servers, scheduler, num_sites, job_manager


class TestDefaultJobScheduler:
    def test_scheduling_keeps_job_id_local_to_each_context(self):
        server = create_servers(1, [Site("site1", create_resource(2, 2))])[0]
        scheduler = DefaultJobScheduler(max_jobs=2, min_schedule_interval=0)
        scheduler.fire_event = Mock()
        manager = server.fl_ctx_mgr
        for job_id in ("job-A", "job-B"):
            job = create_job(job_id, {}, {"app": ["server", "site1"]}, min_sites=1)
            ctx = manager.new_context()
            scheduled, _dispatch = scheduler.schedule_job(Mock(spec=JobDefManagerSpec), [job], ctx)
            assert scheduled is job
        contexts = [
            call.args[1]
            for call in scheduler.fire_event.call_args_list
            if call.args[0] == EventType.BEFORE_CHECK_CLIENT_RESOURCES
        ]

        assert [ctx.get_prop(FLContextKey.CURRENT_JOB_ID) for ctx in contexts] == ["job-A", "job-B"]
        assert manager.new_context().get_prop(FLContextKey.CURRENT_JOB_ID) is None

    def test_lifecycle_event_uses_explicit_job_id_over_sticky_job_id(self):
        scheduler = DefaultJobScheduler(max_jobs=20)
        fl_ctx = FLContext()
        fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, "wrong-job")
        fl_ctx.set_prop(
            FLContextKey.EVENT_DATA,
            {JobMetaKey.JOB_ID.value: "right-job"},
            private=True,
            sticky=False,
        )

        scheduler.handle_event(EventType.JOB_STARTED, fl_ctx)
        assert scheduler.scheduled_jobs == ["right-job"]

        scheduler.handle_event(EventType.JOB_COMPLETED, fl_ctx)
        assert scheduler.scheduled_jobs == []

    def test_lifecycle_event_falls_back_to_sticky_job_id_without_event_data(self):
        scheduler = DefaultJobScheduler(max_jobs=20)
        fl_ctx = FLContext()
        fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, "sticky-job")

        scheduler.handle_event(EventType.JOB_STARTED, fl_ctx)
        assert scheduler.scheduled_jobs == ["sticky-job"]

        scheduler.handle_event(EventType.JOB_ABORTED, fl_ctx)
        assert scheduler.scheduled_jobs == []

    def test_weird_deploy_map(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        candidate = create_job(
            job_id="test_job",
            resource_spec={},
            deploy_map={"app5": []},
            min_sites=1,
        )
        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx
            )
        assert job is None

    def test_missing_deploy_map(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        candidate = create_job(
            job_id="test_job",
            resource_spec={},
            deploy_map=None,
            min_sites=1,
        )

        with servers[0].new_context() as fl_ctx:
            _, _ = scheduler.schedule_job(job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx)

            assert_ended_as_unschedulable(job_manager, candidate)
            job_manager.refresh_meta.assert_not_called()

    def test_less_active_than_min(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        candidate = create_job(
            job_id="job",
            resource_spec={},
            deploy_map={"app5": [ALL_SITES]},
            min_sites=num_sites + 1,
        )
        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx
            )
        assert job is None

    def test_require_sites_not_active(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        candidate = create_job(
            job_id="job",
            resource_spec={},
            deploy_map={"app5": [ALL_SITES]},
            min_sites=1,
            required_sites=[f"site{num_sites}"],
        )
        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx
            )
        assert job is None

    def test_require_sites_duplicate_entries_are_treated_as_one(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        candidate = create_job(
            job_id="job",
            resource_spec={},
            deploy_map={"app5": ["server", "site0"]},
            min_sites=1,
            required_sites=["site0", "site0"],
        )
        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx
            )
        assert job is candidate
        assert set(dispatch_info) == {"server", "site0"}

    @pytest.mark.parametrize(
        "required_sites",
        [
            pytest.param(1, id="invalid-container"),
            pytest.param([["site0"]], id="invalid-entry"),
        ],
    )
    def test_require_sites_invalid_metadata_does_not_interrupt_scheduling(
        self, monkeypatch, setup_and_teardown, required_sites
    ):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        monkeypatch.setattr(job_scheduler_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
        monkeypatch.setattr(
            _FakeStudyRegistryService,
            "registry",
            _FakeStudyRegistry(sites={"cancer-research": {"site0"}}),
            raising=False,
        )
        malformed_candidate = create_job(
            job_id="malformed_job",
            resource_spec={},
            deploy_map={"app5": [ALL_SITES]},
            min_sites=1,
            required_sites=required_sites,
        )
        valid_candidate = create_job(
            job_id="valid_job",
            resource_spec={},
            deploy_map={"app5": ["server", "site0"]},
            min_sites=1,
        )
        malformed_candidate.meta[JobMetaKey.STUDY.value] = "cancer-research"
        valid_candidate.meta[JobMetaKey.STUDY.value] = "cancer-research"
        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager,
                job_candidates=[malformed_candidate, valid_candidate],
                fl_ctx=fl_ctx,
            )
        assert job is valid_candidate
        assert set(dispatch_info) == {"server", "site0"}
        assert_ended_as_unschedulable(job_manager, malformed_candidate)

    def test_require_sites_not_enough_resource(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        candidate = create_job(
            job_id="job",
            resource_spec={"site2": create_resource(2, 2)},
            deploy_map={"app5": [ALL_SITES]},
            min_sites=1,
            required_sites=["site2"],
        )
        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx
            )
        assert job is None
        assert candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert (
            "required sites: ['site2'] don't have enough resources"
            in candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]
        )

    def test_not_enough_sites_has_enough_resource(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        candidate = create_job(
            job_id="job",
            resource_spec={f"site{i}": create_resource(2, 2) for i in range(num_sites)},
            deploy_map={"app5": [ALL_SITES]},
            min_sites=2,
            required_sites=[],
        )
        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx
            )
        assert job is None

    def test_resource_manager_error_is_recorded_in_schedule_history(self):
        resource_manager = Mock(spec=ResourceManagerSpec)
        resource_manager.check_resources.return_value = (False, "resource check failed: unsupported license")
        candidate = create_job(
            job_id="job",
            resource_spec={"site1": {"license": 2}},
            deploy_map={"app": [ALL_SITES]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)

        with create_servers(1, [Site("site1", {}, resource_manager)])[0].new_context() as fl_ctx:
            job, _ = scheduler.schedule_job(Mock(spec=JobDefManagerSpec), [candidate], fl_ctx)

        assert job is None
        assert (
            "site1: resource check failed: unsupported license" in candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]
        )

    def test_unexpected_admission_error_cancels_resources_and_continues(self, monkeypatch):
        resource_manager = Mock(spec=ResourceManagerSpec)
        resource_manager.check_resources.side_effect = [(True, "first-token"), (True, "second-token")]
        server = create_servers(1, [Site("site1", {}, resource_manager)])[0]
        failed_candidate = create_job(
            job_id="failed-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        valid_candidate = create_job(
            job_id="valid-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)

        def fail_first_candidate(event_type, fl_ctx):
            if (
                event_type == EventType.AFTER_CHECK_CLIENT_RESOURCES
                and fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID) == failed_candidate.job_id
            ):
                raise RuntimeError("unexpected admission failure")

        monkeypatch.setattr(server, "fire_event", fail_first_candidate)

        with server.new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager,
                job_candidates=[failed_candidate, valid_candidate],
                fl_ctx=fl_ctx,
            )

        assert job is valid_candidate
        assert dispatch_info["site1"].token == "second-token"
        resource_manager.cancel_resources.assert_called_once_with(
            resource_requirement={}, token="first-token", fl_ctx=ANY
        )
        assert failed_candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert JobMetaKey.LAST_SCHEDULE_TIME.value in failed_candidate.meta
        assert (
            "unexpected admission error: RuntimeError: unexpected admission failure"
            in failed_candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]
        )
        job_manager.refresh_meta.assert_called_once_with(failed_candidate, scheduler._get_update_meta_keys(), ANY)

    @pytest.mark.parametrize(
        "failure_mode, expected_history",
        [
            ("resource-check-error", "resource check failed"),
            ("cancellation-error", "unexpected admission failure"),
        ],
    )
    def test_admission_error_continues_candidate_scan(self, monkeypatch, failure_mode, expected_history):
        server = create_servers(1, [Site("site1", {})])[0]
        failed_candidate = create_job(
            job_id="failed-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        later_candidate = create_job(
            job_id="later-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)

        if failure_mode == "resource-check-error":
            check_client_resources = Mock(
                side_effect=[RuntimeError("resource check failed"), {"site1": (True, "later-token")}]
            )
        else:
            check_client_resources = Mock(
                side_effect=[{"site1": (True, "reservation-token")}, {"site1": (True, "later-token")}]
            )
            monkeypatch.setattr(
                server,
                "cancel_client_resources",
                Mock(side_effect=RuntimeError("resource cancellation failed")),
            )

            def fail_admission(event_type, fl_ctx):
                if (
                    event_type == EventType.AFTER_CHECK_CLIENT_RESOURCES
                    and fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID) == failed_candidate.job_id
                ):
                    raise RuntimeError("unexpected admission failure")

            monkeypatch.setattr(server, "fire_event", fail_admission)

        monkeypatch.setattr(server, "check_client_resources", check_client_resources)

        with server.new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager,
                job_candidates=[failed_candidate, later_candidate],
                fl_ctx=fl_ctx,
            )

        assert job is later_candidate
        assert dispatch_info["site1"].token == "later-token"
        assert check_client_resources.call_count == 2
        assert failed_candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert expected_history in failed_candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]
        job_manager.refresh_meta.assert_called_once_with(failed_candidate, scheduler._get_update_meta_keys(), ANY)

    def test_empty_resource_results_with_expected_replies_continue_candidate_scan(self, monkeypatch):
        server = create_servers(1, [Site("site1", {})])[0]
        failed_candidate = create_job(
            job_id="failed-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        later_candidate = create_job(
            job_id="later-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)
        check_client_resources = Mock(side_effect=[{}, {"site1": (True, "later-token")}])
        monkeypatch.setattr(server, "check_client_resources", check_client_resources)

        with server.new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager,
                job_candidates=[failed_candidate, later_candidate],
                fl_ctx=fl_ctx,
            )

        assert job is later_candidate
        assert dispatch_info["site1"].token == "later-token"
        assert check_client_resources.call_count == 2
        assert failed_candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert "error checking resources" in failed_candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]
        job_manager.refresh_meta.assert_called_once_with(failed_candidate, scheduler._get_update_meta_keys(), ANY)

    def test_partial_resource_results_cancel_known_reservations_and_continue_candidate_scan(self, monkeypatch):
        resource_manager = Mock(spec=ResourceManagerSpec)
        server = create_servers(
            1,
            [
                Site("site1", {}, resource_manager),
                Site("site2", {}),
            ],
        )[0]
        failed_candidate = create_job(
            job_id="failed-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1", "site2"]},
            min_sites=2,
        )
        later_candidate = create_job(
            job_id="later-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1", "site2"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)
        check_client_resources = Mock(
            side_effect=[
                {"site1": (True, "reservation-token")},
                {"site1": (True, "later-token"), "site2": (True, "site2-token")},
            ]
        )
        monkeypatch.setattr(server, "check_client_resources", check_client_resources)

        with server.new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager,
                job_candidates=[failed_candidate, later_candidate],
                fl_ctx=fl_ctx,
            )

        assert job is later_candidate
        assert dispatch_info["site1"].token == "later-token"
        assert check_client_resources.call_count == 2
        resource_manager.cancel_resources.assert_called_once_with(
            resource_requirement={}, token="reservation-token", fl_ctx=ANY
        )
        assert failed_candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert "not enough sites have enough resources" in failed_candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]
        job_manager.refresh_meta.assert_called_once_with(failed_candidate, scheduler._get_update_meta_keys(), ANY)

    def test_partial_resource_results_can_admit_job_when_min_sites_are_met(self, monkeypatch):
        server = create_servers(1, [Site("site1", {}), Site("site2", {})])[0]
        candidate = create_job(
            job_id="job",
            resource_spec={},
            deploy_map={"app": ["server", "site1", "site2"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)
        monkeypatch.setattr(server, "check_client_resources", Mock(return_value={"site1": (True, "reservation-token")}))

        with server.new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(job_manager, [candidate], fl_ctx)

        assert job is candidate
        assert set(dispatch_info) == {"server", "site1"}
        assert dispatch_info["site1"].token == "reservation-token"

    def test_empty_resource_results_without_expected_replies_continue_candidate_scan(self):
        server = create_servers(1, [Site("site1", {})])[0]
        server_only_candidate = create_job(
            job_id="server-only-job",
            resource_spec={},
            deploy_map={"app": ["server"]},
            min_sites=0,
        )
        later_candidate = create_job(
            job_id="later-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)

        with server.new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager,
                job_candidates=[server_only_candidate, later_candidate],
                fl_ctx=fl_ctx,
            )

        assert job is later_candidate
        assert set(dispatch_info) == {"server", "site1"}
        assert server_only_candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert "error checking resources" in server_only_candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]
        job_manager.refresh_meta.assert_called_once_with(server_only_candidate, scheduler._get_update_meta_keys(), ANY)

    def test_unexpected_admission_error_honors_max_schedule_count(self, monkeypatch):
        resource_manager = Mock(spec=ResourceManagerSpec)
        resource_manager.check_resources.return_value = (True, "reservation-token")
        server = create_servers(1, [Site("site1", {}, resource_manager)])[0]
        candidate = create_job(
            job_id="failed-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, max_schedule_count=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)

        def fail_admission(event_type, fl_ctx):
            if event_type == EventType.AFTER_CHECK_CLIENT_RESOURCES:
                raise RuntimeError("unexpected admission failure")

        monkeypatch.setattr(server, "fire_event", fail_admission)

        for _ in range(2):
            with server.new_context() as fl_ctx:
                job, dispatch_info = scheduler.schedule_job(job_manager, [candidate], fl_ctx)

        assert job is None
        assert dispatch_info is None
        assert resource_manager.check_resources.call_count == 1
        assert_ended_as_unschedulable(job_manager, candidate)

    def test_post_admission_bookkeeping_error_cancels_resources_and_continues(self, monkeypatch):
        resource_manager = Mock(spec=ResourceManagerSpec)
        resource_manager.check_resources.side_effect = [(True, "first-token"), (True, "second-token")]
        server = create_servers(1, [Site("site1", {}, resource_manager)])[0]
        failed_candidate = create_job(
            job_id="failed-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        later_candidate = create_job(
            job_id="later-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)
        update_schedule_history = scheduler._update_schedule_history
        update_calls = 0

        def fail_first_history_update(job, result, fl_ctx):
            nonlocal update_calls
            update_calls += 1
            if update_calls == 1:
                raise RuntimeError("history update failed")
            update_schedule_history(job, result, fl_ctx)

        monkeypatch.setattr(scheduler, "_update_schedule_history", fail_first_history_update)

        with server.new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager,
                job_candidates=[failed_candidate, later_candidate],
                fl_ctx=fl_ctx,
            )

        assert job is later_candidate
        assert dispatch_info["site1"].token == "second-token"
        resource_manager.cancel_resources.assert_called_once_with(
            resource_requirement={}, token="first-token", fl_ctx=ANY
        )
        assert failed_candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert (
            "unexpected admission error: RuntimeError: history update failed"
            in failed_candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]
        )
        job_manager.refresh_meta.assert_called_once_with(failed_candidate, scheduler._get_update_meta_keys(), ANY)

    def test_persistent_history_error_preserves_retry_backoff_and_continues(self, monkeypatch):
        resource_manager = Mock(spec=ResourceManagerSpec)
        resource_manager.check_resources.side_effect = [(True, "first-token"), (True, "second-token")]
        server = create_servers(1, [Site("site1", {}, resource_manager)])[0]
        failed_candidate = create_job(
            job_id="failed-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        later_candidate = create_job(
            job_id="later-job",
            resource_spec={},
            deploy_map={"app": ["server", "site1"]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)
        update_schedule_history = scheduler._update_schedule_history

        def fail_every_history_update_of_the_first_job(job, result, fl_ctx):
            if job is failed_candidate:
                raise RuntimeError("history update failed")
            update_schedule_history(job, result, fl_ctx)

        monkeypatch.setattr(scheduler, "_update_schedule_history", fail_every_history_update_of_the_first_job)

        with server.new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager,
                job_candidates=[failed_candidate, later_candidate],
                fl_ctx=fl_ctx,
            )

        assert job is later_candidate
        assert dispatch_info["site1"].token == "second-token"
        resource_manager.cancel_resources.assert_called_once_with(
            resource_requirement={}, token="first-token", fl_ctx=ANY
        )
        assert failed_candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert JobMetaKey.LAST_SCHEDULE_TIME.value in failed_candidate.meta
        job_manager.refresh_meta.assert_called_once_with(failed_candidate, scheduler._get_update_meta_keys(), ANY)

    @pytest.mark.parametrize("job_candidates,sites,expected_job,expected_dispatch_info", TEST_CASES)
    def test_normal_case(self, job_candidates, sites, expected_job, expected_dispatch_info):
        servers = create_servers(server_num=1, sites=sites)
        scheduler = DefaultJobScheduler(max_jobs=10, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)
        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=job_candidates, fl_ctx=fl_ctx
            )
        assert job == expected_job
        assert dispatch_info == expected_dispatch_info

    def test_portable_cpu_and_memory_bypass_gpu_resource_manager(self):
        sites = [
            Site(
                name="site1",
                resources={},
                resource_manager=GPUResourceManager(num_of_gpus=0, mem_per_gpu_in_GiB=0, ignore_host=True),
            ),
            Site(
                name="site2",
                resources={},
                resource_manager=GPUResourceManager(num_of_gpus=0, mem_per_gpu_in_GiB=0, ignore_host=True),
            ),
        ]
        candidate = create_job(
            job_id="portable",
            resource_spec={
                "@default": {"num_of_cpus": 2, "memory": "4Gi"},
                "site1": {"num_of_cpus": 4},
            },
            deploy_map={"app": [ALL_SITES]},
            min_sites=2,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)

        with create_servers(1, sites)[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(job_manager, [candidate], fl_ctx)

        assert job == candidate
        assert dispatch_info["site1"].resource_requirements == {}
        assert dispatch_info["site2"].resource_requirements == {}

    def test_zero_gpu_with_gpu_memory_bypasses_gpu_resource_manager(self):
        sites = [
            Site(
                name="site1",
                resources={},
                resource_manager=GPUResourceManager(num_of_gpus=0, mem_per_gpu_in_GiB=0, ignore_host=True),
            )
        ]
        candidate = create_job(
            job_id="cpu-only",
            resource_spec={"site1": {"num_of_gpus": 0, "mem_per_gpu_in_GiB": 8}},
            deploy_map={"app": [ALL_SITES]},
            min_sites=1,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)

        with create_servers(1, sites)[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(Mock(spec=JobDefManagerSpec), [candidate], fl_ctx)

        assert job == candidate
        assert dispatch_info["site1"].resource_requirements == {}

    def test_cancellation_uses_resource_manager_requirements(self):
        sites = [
            Site(name="site1", resources={"license": 8}),
            Site(name="site2", resources={"license": 1}),
        ]
        candidate = create_job(
            job_id="portable-cancel",
            resource_spec={
                "@default": {"num_of_cpus": 2},
                "site1": {"license": 4},
                "site2": {"license": 2},
            },
            deploy_map={"app": [ALL_SITES]},
            min_sites=2,
        )
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        scheduler._cancel_resources = Mock()

        with create_servers(1, sites)[0].new_context() as fl_ctx:
            job, _ = scheduler.schedule_job(Mock(spec=JobDefManagerSpec), [candidate], fl_ctx)

        assert job is None
        assert scheduler._cancel_resources.call_args.kwargs["resource_reqs"] == {
            "site1": {"license": 4},
            "site2": {"license": 2},
        }

    @pytest.mark.parametrize("add_first_job", [True, False])
    def test_a_list_of_jobs(self, add_first_job):
        num_sites = 8
        num_jobs = 5
        max_jobs_allow = 4
        resource_on_each_site = {"gpu": [0, 1]}

        sites: dict[str, Site] = {
            f"site{i}": Site(
                name=f"site{i}",
                resources=resource_on_each_site,
                resource_manager=ListResourceManager(resources=resource_on_each_site),
            )
            for i in range(num_sites)
        }
        first_job = create_jobs(
            num_jobs=1,
            prefix="weird_job",
            resource_spec={"site0": {"gpu": 1}},
            deploy_map={"app": ["server", "site0"]},
            min_sites=1,
            required_sites=["site0"],
            meta={},
        )
        jobs = create_jobs(
            num_jobs=num_jobs,
            resource_spec={f"site{i}": {"gpu": 1} for i in range(num_sites)},
            deploy_map={"app": ["server"] + [f"site{i}" for i in range(num_sites)]},
            min_sites=num_sites,
            required_sites=[f"site{i}" for i in range(num_sites)],
            meta={},
        )
        if add_first_job:
            jobs = first_job + jobs
        servers = create_servers(server_num=1, sites=list(sites.values()))
        scheduler = DefaultJobScheduler(max_jobs=max_jobs_allow, min_schedule_interval=0)
        job_manager = Mock(spec=JobDefManagerSpec)
        submitted_jobs = list(jobs)
        results = []
        for i in range(10):
            with servers[0].new_context() as fl_ctx:
                job, dispatch_infos = scheduler.schedule_job(
                    job_manager=job_manager, job_candidates=submitted_jobs, fl_ctx=fl_ctx
                )
                if job:
                    submitted_jobs.remove(job)
                    results.append(job)
                    for site_name, dispatch_info in dispatch_infos.items():
                        if site_name != "server":
                            sites[site_name].resource_manager.allocate_resources(
                                dispatch_info.resource_requirements, token=dispatch_info.token, fl_ctx=fl_ctx
                            )
        assert results == [jobs[0], jobs[1]]

    def test_failed_schedule_history(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        candidate = create_job(
            job_id="job",
            resource_spec={},
            deploy_map={"app5": [ALL_SITES]},
            min_sites=num_sites + 1,
        )
        with servers[0].new_context() as fl_ctx:
            _, _ = scheduler.schedule_job(job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx)
        assert candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 1
        assert "connected sites (3) < min_sites (4)" in candidate.meta[JobMetaKey.SCHEDULE_HISTORY.value][0]

    def test_job_cannot_scheduled(self, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        scheduler = DefaultJobScheduler(max_jobs=4, min_schedule_interval=0, max_schedule_count=2)
        candidate = create_job(
            job_id="job",
            resource_spec={},
            deploy_map={"app5": [ALL_SITES]},
            min_sites=num_sites + 1,
        )
        for i in range(3):
            with servers[0].new_context() as fl_ctx:
                _, _ = scheduler.schedule_job(job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx)
        assert candidate.meta[JobMetaKey.SCHEDULE_COUNT.value] == 3
        assert_ended_as_unschedulable(job_manager, candidate)

    def test_all_sites_are_narrowed_to_study_enrolled_sites(self, monkeypatch, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        monkeypatch.setattr(job_scheduler_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
        monkeypatch.setattr(
            _FakeStudyRegistryService,
            "registry",
            _FakeStudyRegistry(sites={"cancer-research": {"site0", "site2"}}),
            raising=False,
        )

        candidate = create_job(
            job_id="study_job",
            resource_spec={"@default": {"num_of_cpus": 2}},
            deploy_map={"app5": [ALL_SITES]},
            min_sites=2,
        )
        candidate.meta[JobMetaKey.STUDY.value] = "cancer-research"

        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx
            )

        assert job == candidate
        assert set(dispatch_info) == {"server", "site0", "site2"}
        assert dispatch_info["site0"].resource_requirements == {}
        assert dispatch_info["site2"].resource_requirements == {}

    def test_required_out_of_study_site_blocks_job(self, monkeypatch, setup_and_teardown):
        servers, scheduler, num_sites, job_manager = setup_and_teardown
        monkeypatch.setattr(job_scheduler_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
        monkeypatch.setattr(
            _FakeStudyRegistryService,
            "registry",
            _FakeStudyRegistry(sites={"cancer-research": {"site0"}}),
            raising=False,
        )

        candidate = create_job(
            job_id="blocked_job",
            resource_spec={"site0": create_resource(1, 1), "site2": create_resource(1, 1)},
            deploy_map={"app1": ["server", "site0", "site2"]},
            min_sites=1,
            required_sites=["site2"],
        )
        candidate.meta[JobMetaKey.STUDY.value] = "cancer-research"

        with servers[0].new_context() as fl_ctx:
            job, dispatch_info = scheduler.schedule_job(
                job_manager=job_manager, job_candidates=[candidate], fl_ctx=fl_ctx
            )

        assert job is None
        assert dispatch_info is None
        assert_ended_as_unschedulable(job_manager, candidate)

    @pytest.mark.parametrize(
        "schedule_meta_of_aborted_job, aborted_job_is_checked",
        [pytest.param({SCHEDULE_COUNT: 1}, False, id="cannot_schedule"), pytest.param({}, True, id="refresh")],
    )
    def test_scheduler_cannot_overwrite_an_aborted_job(
        self, stored_jobs, monkeypatch, schedule_meta_of_aborted_job, aborted_job_is_checked
    ):
        server = create_servers(1, [Site("site1", {})])[0]
        scheduler = DefaultJobScheduler(max_jobs=1, max_schedule_count=1, min_schedule_interval=0)
        aborts = []
        checked = []

        with server.new_context() as fl_ctx:
            aborted_job = submit_job(stored_jobs, fl_ctx, **schedule_meta_of_aborted_job)
            waiting_job = submit_job(stored_jobs, fl_ctx)

            def abort_during_the_first_resource_check(job, resource_reqs, check_ctx):
                if not checked:
                    aborts.append(
                        stored_jobs.transition_status(
                            aborted_job, RunStatus.SUBMITTED, RunStatus.FINISHED_ABORTED, check_ctx
                        )
                    )
                checked.append(job.job_id)
                return {"site1": (False, "")}

            monkeypatch.setattr(server, "check_client_resources", abort_during_the_first_resource_check)

            job, _ = scheduler.schedule_job(stored_jobs, stored_jobs.get_jobs_to_schedule(fl_ctx), fl_ctx)

            assert aborts == [True]
            assert checked == ([aborted_job] if aborted_job_is_checked else []) + [waiting_job]
            assert job is None
            assert stored_meta(stored_jobs, aborted_job, fl_ctx)[STATUS] == RunStatus.FINISHED_ABORTED.value
            assert stored_meta(stored_jobs, waiting_job, fl_ctx)[SCHEDULE_COUNT] == 1
            assert [waiting.job_id for waiting in stored_jobs.get_jobs_to_schedule(fl_ctx)] == [waiting_job]

    @pytest.mark.parametrize(
        "invalid_meta",
        [
            pytest.param({SCHEDULE_COUNT: "x"}, id="count_is_text"),
            pytest.param({SCHEDULE_COUNT: None}, id="count_is_null"),
            pytest.param({SCHEDULE_COUNT: 3, LAST_SCHEDULE_TIME: "x"}, id="time_is_text"),
            pytest.param({SCHEDULE_COUNT: "x", SCHEDULE_HISTORY: "x"}, id="count_and_history_are_text"),
            pytest.param({SCHEDULE_COUNT: -1}, id="count_is_negative"),
            pytest.param({SCHEDULE_COUNT: -(10**400)}, id="count_is_out_of_float_range"),
            pytest.param({SCHEDULE_COUNT: 3, LAST_SCHEDULE_TIME: 10**400}, id="time_is_out_of_float_range"),
            pytest.param({SCHEDULE_COUNT: 3, LAST_SCHEDULE_TIME: float("inf")}, id="time_is_infinite"),
            pytest.param({SCHEDULE_COUNT: 3, LAST_SCHEDULE_TIME: float("nan")}, id="time_is_not_a_number"),
            pytest.param({SCHEDULE_COUNT: 3, SCHEDULE_HISTORY: "x"}, id="history_is_text"),
        ],
    )
    def test_invalid_schedule_meta_blocks_only_that_job(self, stored_jobs, invalid_meta):
        server = create_servers(1, [Site("site1", {})])[0]
        scheduler = DefaultJobScheduler(max_jobs=1)

        with server.new_context() as fl_ctx:
            invalid_job = submit_job(stored_jobs, fl_ctx, **invalid_meta)
            later_job = submit_job(stored_jobs, fl_ctx)

            job, dispatch_info = scheduler.schedule_job(stored_jobs, stored_jobs.get_jobs_to_schedule(fl_ctx), fl_ctx)

            assert job is not None, "the job submitted after the invalid one was not scheduled"
            assert job.job_id == later_job
            assert set(dispatch_info) == {"server", "site1"}
            blocked = stored_meta(stored_jobs, invalid_job, fl_ctx)
            assert blocked[STATUS] == RunStatus.FINISHED_CANT_SCHEDULE.value
            assert blocked[SCHEDULE_COUNT] == 1
            assert isinstance(blocked[LAST_SCHEDULE_TIME], float)
            assert "invalid job metadata" in blocked[SCHEDULE_HISTORY][-1]
            assert stored_meta(stored_jobs, later_job, fl_ctx)[STATUS] == RunStatus.SUBMITTED.value

    def test_store_failure_for_one_job_does_not_skip_the_other_jobs(self):
        server = create_servers(1, [Site("site1", {})])[0]
        scheduler = DefaultJobScheduler(max_jobs=1, min_schedule_interval=0)
        waiting = [create_job(f"waiting-{i}", {}, {"app": ["server", "site2"]}, min_sites=1) for i in range(2)]
        unschedulable = [create_job(f"unschedulable-{i}", {}, None, min_sites=1) for i in range(2)]
        job_manager = Mock(spec=JobDefManagerSpec)
        job_manager.refresh_meta.side_effect = StorageException("store is down")
        job_manager.transition_status.side_effect = StorageException("store is down")

        with server.new_context() as fl_ctx:
            job, _ = scheduler.schedule_job(job_manager, waiting + unschedulable, fl_ctx)

        assert job is None
        assert [call.args[0] for call in job_manager.refresh_meta.call_args_list] == waiting
        assert [call.args[0] for call in job_manager.transition_status.call_args_list] == [
            candidate.job_id for candidate in unschedulable
        ]


JOB_STARTED, JOB_ABORTED, JOB_COMPLETED = EventType.JOB_STARTED, EventType.JOB_ABORTED, EventType.JOB_COMPLETED
ABORTED = RunStatus.FINISHED_ABORTED.value


@pytest.fixture
def make_rig(tmp_path, monkeypatch):
    """Makes servers that run jobs with their real job runner and a real ``DefaultJobScheduler``."""
    rigs = []

    def make(**settings):
        rigs.append(RunnerRig(tmp_path / f"rig-{len(rigs)}", monkeypatch, **settings))
        return rigs[-1]

    yield make
    for rig in rigs:
        rig.close()


def _job_events(rig, job_id):
    return [event for event in rig.events.of(job_id) if event != EventType.JOB_DEPLOYED]


def _end_the_stopped_job(rig, job_id):
    rig.sj_exit(job_id, JobReturnCode.ABORTED)
    rig.run_sj_threads()
    rig.run_close()


@RIG_WATCHDOG
def test_job_events_order_for_aborted_job(make_rig):
    rig = make_rig()
    job_id = rig.run_job()

    rig.stop(job_id)
    _end_the_stopped_job(rig, job_id)

    # Each event names its job; a component that counts running jobs sees the start before any end.
    assert _job_events(rig, job_id) == [JOB_STARTED, JOB_ABORTED, JOB_COMPLETED]
    kinds = rig.timeline.kinds(job_id=job_id)
    assert [kind for kind in kinds if kind.startswith("event:") or kind == f"store:{ABORTED}"][-4:] == [
        f"event:{JOB_STARTED}",
        f"store:{ABORTED}",
        f"event:{JOB_ABORTED}",
        f"event:{JOB_COMPLETED}",
    ]
    assert rig.scheduler.scheduled_jobs == []


@RIG_WATCHDOG
@pytest.mark.parametrize(
    "stopped, events",
    [("during_the_start", [JOB_ABORTED]), ("while_started_is_announced", [JOB_STARTED, JOB_ABORTED, JOB_COMPLETED])],
)
def test_scheduler_slot_freed_once_after_aborted_start(make_rig, monkeypatch, stopped, events):
    rig = make_rig(max_jobs=1)
    job_id = rig.submit()
    if stopped == "during_the_start":
        rig.during("start_clients", lambda: rig.stop(job_id))
    else:
        fire_job_event = rig.runner.fire_job_event

        def fire_and_stop_the_started_job(event_type, event_job_id, fl_ctx):
            fire_job_event(event_type, event_job_id, fl_ctx)
            if event_type == JOB_STARTED:
                rig.stop(job_id)

        monkeypatch.setattr(rig.runner, "fire_job_event", fire_and_stop_the_started_job)

    rig.admit()
    # Only a job that was announced as started holds a slot of the scheduler.
    assert rig.scheduler.scheduled_jobs == ([job_id] if JOB_STARTED in events else [])
    _end_the_stopped_job(rig, job_id)

    assert rig.status(job_id) == ABORTED
    assert _job_events(rig, job_id) == events
    assert rig.scheduler.scheduled_jobs == []
    assert rig.status(rig.run_job()) == RunStatus.RUNNING
