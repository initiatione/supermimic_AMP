"""Replay native Warp physics and a separate contact-sensor graph per substep.

Static state handling follows PartyMimic train.py (MIT). Step ordering adapted
from mjlab 1.2 ManagerBasedRlEnv (Apache-2.0). See supermimic/licenses.
"""
import torch


class PhysicsGraph:
    def __init__(self, env):
        from mjlab.envs.mdp.actions.actions import JointPositionAction
        from mjlab.actuator.builtin_actuator import BuiltinPositionActuator
        from mjlab.sensor.contact_sensor import ContactSensor
        from mjlab.sensor.sensor import Sensor

        if not env.sim.use_cuda_graph or env.sim.step_graph is None or env.sim.nan_guard.enabled:
            raise ValueError("Physics graph requires CUDA mjlab with the NaN guard disabled")
        if any(mode in env.event_manager.available_modes for mode in ('step', 'interval')):
            raise ValueError('Physics graph does not model step/interval events')
        if any(type(term) is not JointPositionAction for term in env.action_manager._terms.values()):
            raise ValueError("Physics graph supports builtin joint position actions only")
        if any(type(act) is not BuiltinPositionActuator for ent in env.scene.entities.values()
               for act in ent._actuators):
            raise ValueError("Physics graph does not support custom actuator state")
        for sensor in env.scene.sensors.values():
            if type(sensor).update not in (Sensor.update, ContactSensor.update):
                raise ValueError(f"Unsupported physics graph sensor: {type(sensor).__name__}")
        self.graph = None
        self.action = env.action_manager.action
        self.decimation = env.cfg.decimation
        self.step_graph = env.sim.step_graph
        self.calls = 0

    def _capture(self, env):
        graph = torch.cuda.CUDAGraph()
        histories = [(sensor._history_state, dict(sensor._history_state))
                     for sensor in env.scene.sensors.values()
                     if getattr(sensor, '_history_state', None)]
        torch.cuda.synchronize(self.action.device)
        try:
            with torch.cuda.graph(graph):
                env.scene.update(dt=env.physics_dt)
                # ContactSensor.roll rebinds buffers. Restore stable pointers so
                # replay observes the last substep's history and any reset writes.
                for current, original in histories:
                    for key, buf in original.items():
                        buf.copy_(current[key])
        finally:
            for current, original in histories:
                current.update(original)
        self.graph = graph

    def step(self, env, action):
        # Warm up with native mjlab steps. No extra physics steps during capture.
        self.calls += 1
        if self.calls <= 3:
            return env.native_step(action)
        self.advance(env, action)
        return self._finish_step(env)

    def advance(self, env, action):
        if self.step_graph is not env.sim.step_graph or self.decimation != env.cfg.decimation:
            raise RuntimeError('Simulator graph or decimation changed during collection')
        if action.shape != self.action.shape or action.dtype != self.action.dtype:
            raise ValueError('Collection action shape or dtype changed')
        if self.graph is None:
            self._capture(env)
        # These builtin position targets and encoder offsets are invariant
        # across substeps. MuJoCo still evaluates the servo at each step.
        env.action_manager.process_action(action)
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        for _ in range(self.decimation):
            env._sim_step_counter += 1
            env.sim.step()
            self.graph.replay()
        for sensor in env.scene.sensors.values():
            sensor._invalidate_cache()

    @staticmethod
    def _finish_step(env):
        # PhysicsCollector rejects interval/step events. Reset IDs and manager
        # bookkeeping remain host-visible, exactly at the native reset boundary.
        env.episode_length_buf += 1
        env.common_step_counter += 1
        env.reset_buf = env.termination_manager.compute()
        env.reset_terminated = env.termination_manager.terminated
        env.reset_time_outs = env.termination_manager.time_outs
        env.reward_buf = env.reward_manager.compute(dt=env.step_dt)
        env.metrics_manager.compute()
        ids = env.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(ids):
            env._reset_idx(ids)
            env.scene.write_data_to_sim()
        env.sim.forward()
        env.command_manager.compute(dt=env.step_dt)
        env.sim.sense()
        env.obs_buf = env.observation_manager.compute(update_history=True)
        return env.obs_buf, env.reward_buf, env.reset_terminated, env.reset_time_outs, env.extras
