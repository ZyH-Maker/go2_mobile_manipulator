"""MuJoCo state at one consistent time, matching Isaac's root-body velocity ABI."""
import mujoco
import numpy as np


def refresh_base_state(model, data, body_id):
    # mj_step integrates qpos/qvel after evaluating derived state. Re-evaluate
    # transforms, velocities and contacts at the integrated state before reading.
    mujoco.mj_forward(model, data)
    rotation = data.xmat[body_id].reshape(3, 3).copy()
    spatial_world = np.empty(6)
    # BODY velocity is measured at this rigid body's COM, not the freejoint
    # origin and not the COM of the entire articulated robot.
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY,
                            body_id, spatial_world, 0)
    return (rotation, rotation.T @ spatial_world[3:],
            rotation.T @ spatial_world[:3], data.xpos[body_id].copy())
