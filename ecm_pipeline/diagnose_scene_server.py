"""Run the evaluation server with read-only per-step scene pose diagnostics."""
import json
import os
import runpy

from robofinals.distributed.grpc_policy import GrpcPolicyServer

_original_handle = GrpcPolicyServer._handle
_step = 0


def _snapshot(server, step):
    import omni.usd
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache()
    row = {"step": step, "envs": []}
    raw = server._env.unwrapped
    for i in range(server._n):
        entry = {"env": i}
        for name, path in {
            "table": f"/World/envs/env_{i}/Scene/Table291/Table291",
            "sponge": f"/World/envs/env_{i}/Sponge/SpongeBody",
        }.items():
            prim = stage.GetPrimAtPath(path)
            if prim and prim.IsValid():
                matrix = cache.GetLocalToWorldTransform(prim)
                entry[name + "_usd_world_xyz"] = list(matrix.ExtractTranslation())
            else:
                entry[name + "_error"] = f"missing prim {path}"
        try:
            entry["rigid_objects"] = {key: obj.data.root_pos_w[i].detach().cpu().tolist() for key, obj in raw.scene.rigid_objects.items() if "table" in key.lower() or "sponge" in key.lower()}
        except Exception as exc:
            entry["rigid_objects_error"] = str(exc)
        try:
            obj = raw.scene["spongebody"]
            entry["sponge_physics_world_xyz"] = obj.data.root_pos_w[i].detach().cpu().tolist()
        except Exception as exc:
            entry["sponge_physics_error"] = str(exc)
        row["envs"].append(entry)
    with open(os.environ["ECM_DIAG_POSES"], "a", encoding="utf-8") as out:
        out.write(json.dumps(row) + "\n")


def _handle(self, item):
    global _step
    if item.method == "GetObservation" and _step == 0:
        _snapshot(self, 0)
    result = _original_handle(self, item)
    if item.method == "Step":
        _step += 1
        _snapshot(self, _step)
    return result


GrpcPolicyServer._handle = _handle
runpy.run_module("robofinals.applications.eval.entrypoints.env_server", run_name="__main__")
