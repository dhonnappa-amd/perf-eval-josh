#!/usr/bin/env python3
"""Stdlib-only regression tests for generate_pipeline.py.

Run with ``python3 .buildkite/test_generate_pipeline.py`` (needs only pyyaml,
which the pipeline already installs). No pytest / GPU / network required.

Guards the HF-cache volume behaviour: the AMD k8s plugin must NOT emit a
root-disk hostPath by default (that leaked model caches onto node root disks),
and the volume source must be overridable per-cluster. Also guards the
per-platform image pins, which have to reach the platform they name and only
that one.
"""

import contextlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "generate_pipeline", os.path.join(HERE, "generate_pipeline.py")
)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


IMAGE_VARS = ("VLLM_IMAGE", "VLLM_IMAGE_CUDA", "VLLM_IMAGE_ROCM", "VLLM_COMMIT")

CUDA = {"queue": "H200"}
ROCM = {"queue": "mi355_perf_eval", "image_repo": "vllm/vllm-openai-rocm"}


@contextlib.contextmanager
def build_env(**pins):
    """Run a test with exactly `pins` set, so the host env can't leak in."""
    saved = {k: os.environ.pop(k, None) for k in IMAGE_VARS}
    os.environ.update(pins)
    try:
        yield
    finally:
        for k in IMAGE_VARS:
            os.environ.pop(k, None)
        os.environ.update({k: v for k, v in saved.items() if v is not None})


def _amd_volumes(profile, gpu="MI300X"):
    plugin = g.amd_k8s_plugin("img", 8, profile, gpu)
    patch = plugin["kubernetes"]["podSpecPatch"]
    vols = {v["name"]: v for v in patch["volumes"]}
    return patch, vols


def test_default_hf_cache_is_emptydir_not_hostpath():
    """Default (no override, no profile field) must be an emptyDir, never a
    hostPath — a hostPath on an unmounted node path is what filled root disks."""
    _, vols = _amd_volumes({})
    hf = vols["hf-cache"]
    assert "emptyDir" in hf, f"expected emptyDir default, got {hf}"
    assert "hostPath" not in hf, f"default must not be a hostPath: {hf}"


def test_hf_home_mount_matches_env():
    """Whatever the volume source, the mount path and HF_HOME must agree so vLLM
    finds its cache at the advertised location."""
    patch, vols = _amd_volumes({"hf_home": "/root/.cache/huggingface"})
    c = patch["containers"][0]
    mount = next(m for m in c["volumeMounts"] if m["name"] == "hf-cache")
    hf_home = next(e for e in c["env"] if e["name"] == "HF_HOME")
    assert mount["mountPath"] == hf_home["value"] == "/root/.cache/huggingface"


def test_profile_field_overrides_source():
    """A profile-level hf_cache_volume sets the source but keeps the volume name."""
    pvc = {"persistentVolumeClaim": {"claimName": "hf-cache-pvc"}}
    _, vols = _amd_volumes({"hf_cache_volume": pvc})
    assert vols["hf-cache"] == {"name": "hf-cache", **pvc}


def test_env_override_wins_over_profile_and_default():
    """{GPU}_HF_CACHE_VOLUME (per-cluster) overrides the profile and default."""
    key = "MI355X_HF_CACHE_VOLUME"
    prev = os.environ.get(key)
    os.environ[key] = '{"persistentVolumeClaim":{"claimName":"buildkite-hf-cache"}}'
    try:
        _, vols = _amd_volumes(
            {"hf_cache_volume": {"emptyDir": {}}}, gpu="MI355X"
        )
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev
    assert vols["hf-cache"] == {
        "name": "hf-cache",
        "persistentVolumeClaim": {"claimName": "buildkite-hf-cache"},
    }


def test_env_override_is_scoped_per_gpu():
    """An override for one GPU key must not leak into another GPU's volume."""
    key = "MI300X_HF_CACHE_VOLUME"
    prev = os.environ.get(key)
    os.environ[key] = '{"persistentVolumeClaim":{"claimName":"only-mi300"}}'
    try:
        _, vols = _amd_volumes({}, gpu="MI355X")
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev
    assert "emptyDir" in vols["hf-cache"], vols["hf-cache"]


def test_shipped_amd_profiles_have_no_rootdisk_hostpath():
    """The committed MI300X/MI355X profiles must not reintroduce an hf_home under
    /mnt/shared (the concrete path that leaked onto root disks)."""
    profiles = g.load_profiles()
    for gpu in ("MI300X", "MI355X"):
        hf_home = (profiles.get(gpu) or {}).get("hf_home") or ""
        assert not hf_home.startswith("/mnt/shared"), (
            f"{gpu} hf_home={hf_home!r} would land on the node root disk"
        )


def test_b200_cache_is_on_raid_not_root_disk():
    """The shipped B200 profile keeps the HF cache on /raid and mounts nothing
    under /mnt/shared, which is a plain directory on the B200 nodes' root disk."""
    profile = g.load_profiles()["B200"]
    spec = g.b200_k8s_plugin("img", 8, profile, "B200")["kubernetes"]["podSpec"]
    c = spec["containers"][0]
    hf_home = next(e["value"] for e in c["env"] if e["name"] == "HF_HOME")
    assert hf_home == profile["hf_home"] == "/raid/hf_cache", hf_home
    paths = [m["mountPath"] for m in c["volumeMounts"]]
    paths += [v["hostPath"]["path"] for v in spec["volumes"] if "hostPath" in v]
    assert not any(p.startswith("/mnt/shared") for p in paths), paths
    moved = g.b200_k8s_plugin("img", 8, {"hf_home": "/raid/other"}, "B200")
    env = moved["kubernetes"]["podSpec"]["containers"][0]["env"]
    assert {"name": "HF_HOME", "value": "/raid/other"} in env, env


def test_nvidia_plugin_profiles_set_hf_home():
    """b200_k8s_plugin reads hf_home from the profile with no default, so every
    shipped profile that uses it must set one."""
    for gpu, profile in g.load_profiles().items():
        if profile.get("k8s_plugin") == "nvidia":
            assert profile.get("hf_home"), f"{gpu} uses k8s_plugin nvidia but sets no hf_home"


def test_platform_pins_reach_their_own_platform():
    """The release-candidate case: two images that share nothing in their names,
    each reaching only the workloads of its platform."""
    with build_env(
        VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2",
        VLLM_IMAGE_ROCM="other.registry/amd-vllm:rc2-final",
        VLLM_COMMIT="abc1234def5678",
    ):
        assert g.resolved_image({}, CUDA) == "myrepo/vllm:v0.12.0rc2"
        assert g.resolved_image({}, ROCM) == "other.registry/amd-vllm:rc2-final"


def test_platform_pin_wins_over_other_selection():
    """A platform pin overrides VLLM_IMAGE, VLLM_COMMIT and the workload's own
    image — it is the one thing that knows what that platform should run."""
    with build_env(
        VLLM_IMAGE="vllm/vllm-openai:nightly-abc1234",
        VLLM_IMAGE_ROCM="myrepo/rocm:pin",
        VLLM_COMMIT="abc1234",
    ):
        data = {"vllm": {"image": "vllm/vllm-openai-rocm:some-pin"}}
        assert g.resolved_image(data, ROCM) == "myrepo/rocm:pin"


def test_platform_without_a_pin_is_skipped():
    """A build that pins one platform and not the other has nothing to run on
    the other: skip it rather than benchmark an image the build didn't name."""
    with build_env(VLLM_IMAGE_ROCM="myrepo/rocm:pin", VLLM_COMMIT="abc1234def5678"):
        assert g.resolved_image({}, CUDA) == ""
        step = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "H200"}, g.load_profiles()
        )
    assert step["skip"] == "no CUDA image: set VLLM_IMAGE_CUDA"
    assert len(step["skip"]) <= 70, "Buildkite caps skip reasons at 70 chars"
    assert "plugins" not in step, "a skipped step must not name an image to pull"


def test_generic_image_covers_the_platform_without_a_pin():
    """VLLM_IMAGE is the fallback that keeps the unpinned platform running — for
    AMD, via the ROCm nightly of the same commit, as it does without any pins."""
    with build_env(
        VLLM_IMAGE="vllm/vllm-openai:nightly-abc1234def5678",
        VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2",
        VLLM_COMMIT="abc1234def5678",
    ):
        assert g.resolved_image({}, ROCM) == (
            "vllm/vllm-openai-rocm:nightly-abc1234def5678"
        )


def test_no_pins_still_runs_every_platform():
    """The nightly build sets no per-platform pins, and nothing about it changes."""
    with build_env(
        VLLM_IMAGE="vllm/vllm-openai:nightly-abc1234def5678",
        VLLM_COMMIT="abc1234def5678",
    ):
        assert g.resolved_image({}, CUDA) == "vllm/vllm-openai:nightly-abc1234def5678"
        assert g.resolved_image({}, ROCM) == (
            "vllm/vllm-openai-rocm:nightly-abc1234def5678"
        )


def test_platform_pins_are_passed_to_the_step():
    """The job re-resolves the image, so it needs to see the pins the generator
    saw."""
    with build_env(VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2"):
        step = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "H200"}, g.load_profiles()
        )
    assert step["env"]["VLLM_IMAGE_CUDA"] == "myrepo/vllm:v0.12.0rc2"


def test_summary_names_the_image_of_every_platform():
    """The generate-steps log has to name both platforms, including the one that
    resolved to nothing — that is the case someone needs to notice."""
    profiles = {"H200": CUDA, "MI355X": ROCM}
    selected = [
        {"path": "workloads/a.yaml", "data": {"name": "a", "gpu": "H200"}},
        {"path": "workloads/b.yaml", "data": {"name": "b", "gpu": "MI355X"}},
        {"path": "workloads/c.yaml", "data": {"name": "c", "gpu": "MI355X"}},
    ]
    with build_env(VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2"):
        counts = g.images_by_platform(selected, profiles)
    assert counts == {("CUDA", "myrepo/vllm:v0.12.0rc2"): 1, ("ROCM", ""): 2}


def _pod_image(step):
    """The image the k8s plugin tells the pod to pull, either podSpec shape."""
    k8s = step["plugins"][0]["kubernetes"]
    spec = k8s.get("podSpec") or k8s["podSpecPatch"]
    return spec["containers"][0]["image"]


def test_amd_pod_pulls_public_ecr_directly():
    """AMD clusters hold no credentials for the pull-through cache, so their
    image must reach the pod as the public ECR ref, unrewritten."""
    ecr = "public.ecr.aws/q9t5s3a7/vllm-release-repo:abc1234def5678-rocm"
    with build_env(VLLM_IMAGE_ROCM=ecr):
        step = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "MI355X"}, g.load_profiles()
        )
    assert _pod_image(step) == ecr


def test_nvidia_pod_pulls_through_the_cache():
    """NVIDIA clusters renew credentials for the cache, and still use it."""
    ecr = "public.ecr.aws/q9t5s3a7/vllm-release-repo:abc1234def5678-x86_64"
    with build_env(VLLM_IMAGE_CUDA=ecr):
        step = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "B200"}, g.load_profiles()
        )
    assert _pod_image(step) == (
        g.ECR_PULL_THROUGH_CACHE + "q9t5s3a7/vllm-release-repo:abc1234def5678-x86_64"
    )


def test_non_ecr_images_are_never_rewritten():
    """A Docker Hub ref has no cache equivalent; both platforms take it as-is."""
    with build_env(
        VLLM_IMAGE_CUDA="vllm/vllm-openai:nightly-abc1234def5678",
        VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly-abc1234def5678",
    ):
        profiles = g.load_profiles()
        b200 = g.make_step("workloads/t.yaml", {"name": "t", "gpu": "B200"}, profiles)
        mi355x = g.make_step("workloads/t.yaml", {"name": "t", "gpu": "MI355X"}, profiles)
    assert _pod_image(b200) == "vllm/vllm-openai:nightly-abc1234def5678"
    assert _pod_image(mi355x) == "vllm/vllm-openai-rocm:nightly-abc1234def5678"


def test_pin_image_outranks_a_platform_pin():
    """`pin_image` means the model runs nowhere else, so it beats a platform pin
    and keeps its workload out of the skip path the pins would otherwise trigger.
    """
    data = {"name": "t", "gpu": "MI355X",
            "vllm": {"image": "myrepo/only-here:v1", "pin_image": True}}
    with build_env(VLLM_IMAGE_ROCM="other.registry/amd-vllm:rc2-final"):
        assert g.resolved_image(data, ROCM) == "myrepo/only-here:v1"
    with build_env(VLLM_IMAGE_CUDA="myrepo/vllm:v0.12.0rc2"):
        step = g.make_step("workloads/t.yaml", data, g.load_profiles())
    assert "skip" not in step, "a pinned workload needs no image from the build"
    assert _pod_image(step) == "myrepo/only-here:v1"


def test_run_command_fetches_ingest_token_before_workload():
    command = g.RUN_TEMPLATE.format(path="workloads/example.yaml")
    get_secret = "buildkite-agent secret get INGEST_BEARER_TOKEN"
    assert get_secret in command
    assert command.index(get_secret) < command.index("./lib/run.sh")


def test_shipped_amd_profiles_pull_public_ecr_directly():
    image = "public.ecr.aws/example/release:rocm"
    profiles = g.load_profiles()
    for gpu in ("MI300X", "MI355X"):
        assert g.route_ecr_image(image, profiles[gpu]) == image


def test_ecr_pull_through_remains_default():
    image = "public.ecr.aws/example/release:cuda"
    assert g.route_ecr_image(image, {}) == (
        f"{g.ECR_PULL_THROUGH_CACHE}example/release:cuda"
    )


def test_cuda_release_image_does_not_select_rocm_commit():
    """A CUDA release image embeds a commit, but AMD has no build of it: fall
    back to the ROCm nightly rather than a same-commit image that never existed.
    """
    with build_env(VLLM_IMAGE="public.ecr.aws/example/release:abc123def456-x86_64"):
        assert g.resolved_image({}, ROCM) == "vllm/vllm-openai-rocm:nightly"


def test_step_has_automatic_retry_by_default():
    """Every step gets automatic retry with limit 2 unless the workload overrides it."""
    step = g.make_step(
        "workloads/test.yaml", {"name": "t", "gpu": "H200"}, g.load_profiles()
    )
    assert step["retry"] == {"automatic": {"limit": 2}}


def test_step_retry_is_configurable_per_workload():
    """A workload can override the retry policy, e.g. to disable it or change the limit."""
    step = g.make_step(
        "workloads/test.yaml",
        {"name": "t", "gpu": "H200", "retry": {"automatic": {"limit": 3}}},
        g.load_profiles(),
    )
    assert step["retry"] == {"automatic": {"limit": 3}}


def _k8s(step):
    return step["plugins"][0]["kubernetes"]


def test_rootless_docker_is_unset_without_deepswe():
    """A Kubernetes step with no deepswe job must not grow a Docker daemon."""
    plugin = g.amd_k8s_plugin("img", 8, {}, "MI355X")
    assert "sidecars" not in plugin["kubernetes"]
    with build_env(VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly"):
        step = g.make_step(
            "workloads/test.yaml",
            {"name": "t", "gpu": "MI355X", "kvv": {"jobs": ["verify_parameters"]}},
            g.load_profiles(),
        )
    assert "sidecars" not in _k8s(step)


def test_rootless_docker_applies_only_to_the_deepswe_workload():
    """kimi_k3_1_pro-mi355x-kvv lists deepswe. Every other workload stays without it."""
    profiles = g.load_profiles()
    found = None
    with build_env(VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly"):
        for workload in g.load_workloads():
            step = g.make_step(workload["path"], workload["data"], profiles)
            sidecars = (step.get("plugins") or [{}])[0].get("kubernetes", {}).get("sidecars")
            if workload["data"].get("name") == "kimi_k3_1_pro-mi355x-kvv":
                found = sidecars
            else:
                assert not sidecars, workload["path"]
    assert found and found[0]["name"] == "rootless-docker"
    sidecar = found[0]
    assert sidecar["securityContext"].get("privileged") is not True
    resources = sidecar.get("resources") or {}
    for bucket in ("limits", "requests"):
        granted = resources.get(bucket) or {}
        assert "amd.com/gpu" not in granted
        assert "nvidia.com/gpu" not in granted
    assert sidecar["securityContext"]["runAsUser"] == 1000


def test_unmasked_procmount_always_comes_with_a_user_namespace():
    """Kubernetes rejects procMount: Unmasked unless hostUsers is false."""
    with build_env(VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly"):
        step = g.make_step(
            "workloads/test.yaml",
            {"name": "t", "gpu": "MI355X", "kvv": {"jobs": ["deepswe"]}},
            g.load_profiles(),
        )
        plain = g.make_step(
            "workloads/test.yaml", {"name": "t", "gpu": "MI355X"}, g.load_profiles()
        )
    k8s = _k8s(step)
    assert k8s["sidecars"][0]["securityContext"]["procMount"] == "Unmasked"
    assert k8s["podSpecPatch"]["hostUsers"] is False
    assert "hostUsers" not in _k8s(plain)["podSpecPatch"], "other steps keep the host user namespace"


def test_rootless_docker_leaves_gpus_on_the_job_container():
    with build_env(VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly"):
        step = g.make_step(
            "workloads/test.yaml",
            {"name": "t", "gpu": "MI355X", "num_gpus": 8,
             "kvv": {"jobs": ["verify_parameters", "deepswe"]}},
            g.load_profiles(),
        )
    spec = _k8s(step)["podSpecPatch"]
    job = spec["containers"][0]
    assert job["resources"]["limits"]["amd.com/gpu"] == 8
    names = {e["name"]: e.get("value") for e in job["env"]}
    assert names["DOCKER_HOST"] == "unix:///run/user/1000/docker.sock"
    assert names["DEEPSWE_DOCKER_HOST_IP"] == "10.0.2.2"
    mounts = {m["name"] for m in job["volumeMounts"]}
    assert {"docker-rootless-sock", "docker-cli"} <= mounts
    volumes = {v["name"]: v for v in spec["volumes"]}
    assert {"docker-rootless-sock", "docker-cli"} <= volumes.keys()
    for name in ("docker-rootless-sock", "docker-cli"):
        assert "emptyDir" in volumes[name], name
        assert "hostPath" not in volumes[name], name


def test_rootless_docker_rejects_a_jobs_string():
    """A string would match ``deepswe`` as a substring. That is a bad jobs list."""
    try:
        with build_env(VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly"):
            g.make_step(
                "workloads/test.yaml",
                {"name": "t", "gpu": "MI355X", "kvv": {"jobs": "deepswe"}},
                g.load_profiles(),
            )
    except SystemExit as e:
        assert "list" in str(e)
        return
    raise AssertionError("expected SystemExit")


def test_rootless_docker_rejected_off_kubernetes():
    try:
        with build_env():
            g.make_step(
                "workloads/test.yaml",
                {"name": "t", "gpu": "H200", "kvv": {"jobs": ["deepswe"]}},
                g.load_profiles(),
            )
    except SystemExit as e:
        assert "Kubernetes" in str(e)
        return
    raise AssertionError("expected SystemExit")


def test_rootless_docker_on_a_skipped_step_is_not_attached():
    with build_env(VLLM_IMAGE_CUDA="myrepo/vllm:pin"):
        step = g.make_step(
            "workloads/test.yaml",
            {"name": "t", "gpu": "MI355X", "kvv": {"jobs": ["deepswe"]}},
            g.load_profiles(),
        )
    assert step["skip"].startswith("no ROCM")
    assert "plugins" not in step


def test_bootstrap_runs_only_the_deepswe_docker_trial_on_amd_cpu():
    """The generate step must not land on the upstream CPU queue or upload nightlies."""
    with open(os.path.join(HERE, "pipeline.yaml"), encoding="utf-8") as f:
        pipeline = g.yaml.safe_load(f)
    step = pipeline["steps"][0]
    assert step["agents"]["queue"] == "amd-cpu"
    assert step["env"]["WORKLOADS"] == "workloads/kimi_k3_1_pro_mi355x_kvv.yaml"
    assert step["env"]["KVV_JOBS"] == "deepswe"


def test_kvv_jobs_override_is_limited_to_jobs_in_the_workload():
    os.environ["KVV_JOBS"] = "deepswe"
    try:
        with build_env(VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly"):
            step = g.make_step(
                "workloads/test.yaml",
                {"name": "t", "gpu": "MI355X", "kvv": {"jobs": ["verify_parameters", "deepswe"]}},
                g.load_profiles(),
            )
    finally:
        os.environ.pop("KVV_JOBS", None)
    assert step["env"]["KVV_JOBS"] == "deepswe"
    assert step["plugins"][0]["kubernetes"]["sidecars"][0]["name"] == "rootless-docker"


def test_kvv_jobs_override_ignores_a_workload_with_no_kvv_block():
    """The generate step exports KVV_JOBS. A non-KVV step must still be buildable."""
    os.environ["KVV_JOBS"] = "deepswe"
    try:
        with build_env(VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly"):
            step = g.make_step(
                "workloads/test.yaml", {"name": "t", "gpu": "MI355X"}, g.load_profiles()
            )
    finally:
        os.environ.pop("KVV_JOBS", None)
    assert step.get("env", {}).get("KVV_JOBS") is None
    assert "sidecars" not in step["plugins"][0]["kubernetes"]


def test_kvv_jobs_override_rejects_a_job_the_workload_does_not_list():
    os.environ["KVV_JOBS"] = "deepswe"
    try:
        with build_env(VLLM_IMAGE_ROCM="vllm/vllm-openai-rocm:nightly"):
            g.make_step(
                "workloads/test.yaml",
                {"name": "t", "gpu": "MI355X", "kvv": {"jobs": ["verify_parameters"]}},
                g.load_profiles(),
            )
    except SystemExit as e:
        assert "not in" in str(e)
        return
    finally:
        os.environ.pop("KVV_JOBS", None)
    raise AssertionError("expected SystemExit")


def test_step_retry_can_be_disabled():
    """A workload can disable retry entirely by setting it to None or False."""
    step = g.make_step(
        "workloads/test.yaml",
        {"name": "t", "gpu": "H200", "retry": None},
        g.load_profiles(),
    )
    assert step["retry"] is None


def main():
    # This file runs in the generate step, which exports KVV_JOBS for the
    # DeepSWE trial. Tests that don't set the pin themselves must not see it.
    os.environ.pop("KVV_JOBS", None)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (AssertionError, SystemExit) as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
